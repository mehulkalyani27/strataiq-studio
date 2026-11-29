import math
from dataclasses import dataclass, field

import numpy as np
import trimesh
from shapely.geometry import Polygon
from trimesh.creation import extrude_polygon
from trimesh.ray.ray_triangle import RayMeshIntersector

from strataiq_studio.code_mode import catalog
from strataiq_studio.code_mode.catalog import PbrSpec
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.ingestion.spec_models import DrawingSpec, Point2, SpecOpening, SpecWall
from strataiq_studio.models import HitlOverridePatch

GLASS_THICKNESS_M = 0.02
MIN_PIECE_M = 0.02
SHADOW_BIAS_M = 0.02
AMBIENT = 0.68
SUN_GAIN = 0.5
FILL_GAIN = 0.16
PICK_PREFIX = "pick_"
GLASS_PREFIX = "glass_"
FURN_PREFIX = "furn_"
COLLIDER_DECIMALS = 3


@dataclass
class CompiledScene:
    glb: bytes
    mesh_names: list[str]
    triangle_count: int
    pick_shells: dict[str, str]
    wall_colliders: list[tuple[Point2, Point2]]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    bake_mode: str = "VERTEX_LIT"
    warnings: list[str] = field(default_factory=list)


def _hex_rgb(value: str) -> np.ndarray:
    return np.array([int(value[i : i + 2], 16) / 255.0 for i in (1, 3, 5)])


def _kelvin_tint(kelvin: int) -> np.ndarray:
    warm = float(np.clip((6500 - kelvin) / 3500, -1.0, 1.0))
    return np.array([1.0 + 0.08 * warm, 1.0, 1.0 - 0.12 * warm])


def sun_direction(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    elevation, azimuth = math.radians(elevation_deg), math.radians(azimuth_deg)
    return np.array(
        [math.cos(elevation) * math.sin(azimuth), math.sin(elevation), math.cos(elevation) * math.cos(azimuth)]
    )


@dataclass(frozen=True)
class _Lighting:
    sun: np.ndarray
    tint: np.ndarray
    exposure: float
    occluder: RayMeshIntersector | None


def _oriented_box(
    span: tuple[float, float, float, float], thickness: float, frame: tuple[np.ndarray, float]
) -> trimesh.Trimesh:
    (u0, u1, y0, y1), (origin, angle) = span, frame
    box: trimesh.Trimesh = trimesh.creation.box(extents=(u1 - u0, y1 - y0, thickness))
    box.apply_translation(((u0 + u1) / 2, (y0 + y1) / 2, 0.0))
    transform = trimesh.transformations.rotation_matrix(-angle, (0, 1, 0))
    transform[:3, 3] = (origin[0], 0.0, origin[1])
    box.apply_transform(transform)
    return box


def _wall_axes(wall: SpecWall) -> tuple[np.ndarray, float, float]:
    start = np.array(wall.start)
    delta = np.array(wall.end) - start
    return start, math.atan2(delta[1], delta[0]), float(np.hypot(*delta))


def _opening_span(opening: SpecOpening, wall: SpecWall, length: float) -> tuple[float, float]:
    start, angle, _ = _wall_axes(wall)
    along = (opening.position[0] - start[0]) * math.cos(angle) + (opening.position[1] - start[1]) * math.sin(angle)
    half = opening.width_m / 2
    return max(0.0, along - half), min(length, along + half)


def _wall_pieces(
    wall: SpecWall, openings: list[SpecOpening], plan: GeometryPlan
) -> tuple[list[trimesh.Trimesh], list[tuple[trimesh.Trimesh, str]]]:
    start, angle, length = _wall_axes(wall)
    height = plan.wall_height_m
    spans = sorted(
        ((*_opening_span(o, wall, length), o) for o in openings if o.host_wall_id == wall.id), key=lambda s: s[0]
    )
    solids: list[trimesh.Trimesh] = []
    glass: list[tuple[trimesh.Trimesh, str]] = []
    cursor = 0.0

    def box(u0: float, u1: float, y0: float, y1: float, thick: float = wall.thickness_m) -> trimesh.Trimesh:
        return _oriented_box((u0, u1, y0, y1), thick, (start, angle))

    for u0, u1, opening in spans:
        if u1 - u0 < MIN_PIECE_M or u0 < cursor:
            continue
        if u0 - cursor > MIN_PIECE_M:
            solids.append(box(cursor, u0, 0.0, height))
        if opening.kind == "DOOR":
            solids.append(box(u0, u1, plan.door_height_m, height))
        else:
            solids.append(box(u0, u1, 0.0, plan.window_sill_m))
            solids.append(box(u0, u1, plan.window_head_m, height))
            glass.append((box(u0, u1, plan.window_sill_m, plan.window_head_m, GLASS_THICKNESS_M), opening.id))
        cursor = u1
    if length - cursor > MIN_PIECE_M:
        solids.append(box(cursor, length, 0.0, height))
    return solids, glass


def _slab(polygon: list[Point2], y0: float, thickness: float) -> trimesh.Trimesh:
    slab = extrude_polygon(Polygon(polygon), thickness)
    slab.apply_transform(trimesh.transformations.euler_matrix(math.pi / 2, 0, 0))
    slab.apply_translation((0, y0 + thickness, 0))
    return slab


def _pick_volume(polygon: list[Point2], height: float) -> trimesh.Trimesh:
    return _slab(polygon, 0.0, height)


def _furniture_boxes(spec: DrawingSpec, patch: HitlOverridePatch) -> list[tuple[str, trimesh.Trimesh]]:
    boxes: list[tuple[str, trimesh.Trimesh]] = []
    for index, asset in enumerate(patch.staging_assets):
        info = catalog.get_staging_asset(asset.asset_id)
        if info is None:
            continue
        height = catalog.STAGING_HEIGHTS_M.get(asset.asset_id, 0.6)
        box = trimesh.creation.box(extents=(info.width_m, height, info.depth_m))
        box.apply_transform(trimesh.transformations.rotation_matrix(-math.radians(asset.rotation_deg), (0, 1, 0)))
        box.apply_translation((asset.position_xz[0], height / 2, asset.position_xz[1]))
        boxes.append((f"{FURN_PREFIX}{index}_{asset.asset_id}", box))
    return boxes


def _pbr_for(patch: HitlOverridePatch, target: str, surface_class: str, default: PbrSpec) -> PbrSpec:
    for binding in patch.material_bindings:
        if binding.anchor.semantic_path == target and binding.surface_class == surface_class:
            return catalog.PBR_BY_PRESET.get(binding.preset_id, default)
    return default


def _bake(mesh: trimesh.Trimesh, pbr: PbrSpec, lighting: _Lighting) -> None:
    sun, tint, occluder, exposure = lighting.sun, lighting.tint, lighting.occluder, lighting.exposure
    mesh.unmerge_vertices()
    normals = mesh.vertex_normals
    lambert = np.clip(normals @ sun, 0.0, 1.0)
    shadow = np.ones(len(mesh.vertices))
    if occluder is not None and np.any(lambert > 0):
        origins = mesh.vertices + normals * SHADOW_BIAS_M
        rays = np.tile(sun, (len(origins), 1))
        hit = occluder.intersects_any(origins, rays)
        shadow = np.where(hit, 0.0, 1.0)
    fill = np.clip(normals @ -np.array([sun[0], 0.0, sun[2]]), 0.0, 1.0)
    light = (AMBIENT + SUN_GAIN * lambert * shadow + FILL_GAIN * fill)[:, None] * tint[None, :] * exposure
    rgb = np.clip(_hex_rgb(pbr.base_color)[None, :] * light, 0.0, 1.0)
    alpha = np.full((len(rgb), 1), pbr.alpha)
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=(np.hstack([rgb, alpha]) * 255).astype(np.uint8))


def compile_scene(spec: DrawingSpec, plan: GeometryPlan, patch: HitlOverridePatch) -> CompiledScene:
    warnings: list[str] = []
    walls = {w.id: w for w in spec.walls}
    parts: list[tuple[str, trimesh.Trimesh, PbrSpec]] = []
    occluders: list[trimesh.Trimesh] = []
    facade = _pbr_for(patch, "facade", "IfcWall", catalog.DEFAULT_WALL_PBR)
    for wall in spec.walls:
        solids, glass = _wall_pieces(wall, spec.openings, plan)
        for index, piece in enumerate(solids):
            parts.append((f"wall_{wall.id}_{index}", piece, facade))
            occluders.append(piece.copy())
        for pane, opening_id in glass:
            parts.append((f"{GLASS_PREFIX}{opening_id}", pane, catalog.GLASS_PBR))
    floor_pbr = _pbr_for(patch, "floors", "IfcSlab", catalog.DEFAULT_FLOOR_PBR)
    ceiling_pbr = _pbr_for(patch, "ceilings", "IfcCovering", catalog.DEFAULT_CEILING_PBR)
    footprints = [(room.id, [(p[0], p[1]) for p in room.polygon]) for room in spec.rooms]
    if not footprints:
        warnings.append("no room polygons in the drawing; slabs use the overall bounds")
        (x0, y0), (x1, y1) = spec.frame.bounds_min, spec.frame.bounds_max
        footprints = [("bounds", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])]
    for room_id, polygon in footprints:
        floor = _slab(polygon, -plan.floor_thickness_m, plan.floor_thickness_m)
        parts.append((f"floor_{room_id}", floor, floor_pbr))
        occluders.append(floor.copy())
        if plan.ceiling_enabled:
            ceiling = _slab(polygon, plan.wall_height_m, plan.ceiling_thickness_m)
            parts.append((f"ceiling_{room_id}", ceiling, ceiling_pbr))
            occluders.append(ceiling.copy())
    for name, furniture in _furniture_boxes(spec, patch):
        parts.append((name, furniture, catalog.FURNITURE_PBR))
    pick_shells: dict[str, str] = {}
    for unit in spec.units_detected:
        shell_name = f"{PICK_PREFIX}{unit.id}"
        pick_shells[unit.id] = shell_name
        parts.append(
            (
                shell_name,
                _pick_volume([(p[0], p[1]) for p in unit.polygon], plan.wall_height_m),
                PbrSpec("#ffffff", 1.0, 0.0, 0.0),
            )
        )

    rig = patch.lighting_rig
    sun = sun_direction(rig.sun_elevation_deg if rig else 55.0, rig.sun_azimuth_deg if rig else 135.0)
    tint = _kelvin_tint(rig.room_light_kelvin if rig else 4000)
    exposure = rig.exposure if rig else 1.0
    occluder = trimesh.util.concatenate(occluders) if occluders else None
    occluder_index = RayMeshIntersector(occluder) if occluder is not None else None

    lighting = _Lighting(sun, tint, exposure, occluder_index)
    scene = trimesh.Scene()
    triangles = 0
    for name, mesh, pbr in parts:
        if name.startswith(PICK_PREFIX):
            mesh.unmerge_vertices()
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh, vertex_colors=np.tile([255, 255, 255, 0], (len(mesh.vertices), 1)).astype(np.uint8)
            )
        else:
            _bake(mesh, pbr, lighting)
        triangles += len(mesh.faces)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    glb = scene.export(file_type="glb")
    low, high = scene.bounds
    colliders = [
        (
            (round(w.start[0], COLLIDER_DECIMALS), round(w.start[1], COLLIDER_DECIMALS)),
            (round(w.end[0], COLLIDER_DECIMALS), round(w.end[1], COLLIDER_DECIMALS)),
        )
        for w in walls.values()
    ]
    return CompiledScene(
        glb=bytes(glb),
        mesh_names=[name for name, _, _ in parts],
        triangle_count=triangles,
        pick_shells=pick_shells,
        wall_colliders=colliders,
        bounds_min=(float(low[0]), float(low[1]), float(low[2])),
        bounds_max=(float(high[0]), float(high[1]), float(high[2])),
        warnings=warnings,
    )
