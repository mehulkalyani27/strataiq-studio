import math
from dataclasses import dataclass

import numpy as np
import trimesh
from shapely.geometry import Polygon
from trimesh.creation import extrude_polygon
from trimesh.visual.material import PBRMaterial

from strataiq_studio.code_mode import catalog
from strataiq_studio.code_mode.catalog import PbrSpec
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.ingestion.spec_models import DrawingSpec, Point2, SpecElement, SpecOpening, SpecStorey, SpecWall
from strataiq_studio.models import HitlOverridePatch

GLASS_THICKNESS_M = 0.02
MIN_PIECE_M = 0.02
STAIR_RISER_M = 0.18
PICK_PREFIX = "pick_"
GLASS_PREFIX = "glass_"
FURN_PREFIX = "furn_"
STOREY_NODE_PREFIX = "storey_node_"
WALKABLE_SLAB_TYPES = frozenset({"FLOOR", "BASESLAB", "LANDING", "NOTDEFINED", "USERDEFINED"})
PICK_PBR = PbrSpec("#ffffff", 1.0, 0.0, 0.0)
STRUCTURE_PBR = PbrSpec("#bdb6a8", 0.7)

Part = tuple[str, str, trimesh.Trimesh, PbrSpec]


@dataclass
class CompiledScene:
    """Geometry with PBR materials and per-face normals; lighting is resolved separately and applied by the viewers.

    Every walkable storey is one GLB node (`storey_nodes`) translated to its elevation, holding that storey's meshes.
    """

    glb: bytes
    mesh_names: list[str]
    triangle_count: int
    pick_shells: dict[str, str]
    storey_nodes: dict[str, str]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def storey_node_name(storey_id: str) -> str:
    return f"{STOREY_NODE_PREFIX}{storey_id}"


def _apply_material(mesh: trimesh.Trimesh, pbr: PbrSpec) -> None:
    channels = [int(pbr.base_color[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
    mesh.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(
            baseColorFactor=[*channels, pbr.alpha],
            metallicFactor=pbr.metallic,
            roughnessFactor=pbr.roughness,
            alphaMode="BLEND" if pbr.alpha < 1.0 else "OPAQUE",
        )
    )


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


def _opening_band(opening: SpecOpening, plan: GeometryPlan) -> tuple[float, float]:
    """Measured sill/head when the source has them (IFC), the design defaults otherwise (2D drawings)."""
    if opening.kind == "DOOR":
        return 0.0, opening.head_m if opening.head_m is not None else plan.door_height_m
    sill = opening.sill_m if opening.sill_m is not None else plan.window_sill_m
    return sill, opening.head_m if opening.head_m is not None else plan.window_head_m


def _wall_pieces(
    wall: SpecWall, openings: list[SpecOpening], plan: GeometryPlan
) -> tuple[list[trimesh.Trimesh], list[tuple[trimesh.Trimesh, str]]]:
    start, angle, length = _wall_axes(wall)
    base = wall.base_m or 0.0
    top = base + (wall.height_m if wall.height_m is not None else plan.wall_height_m)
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
            solids.append(box(cursor, u0, base, top))
        low, high = _opening_band(opening, plan)
        if low - base > MIN_PIECE_M:
            solids.append(box(u0, u1, base, low))
        if top - high > MIN_PIECE_M:
            solids.append(box(u0, u1, high, top))
        if opening.kind != "DOOR":
            glass.append((box(u0, u1, low, high, GLASS_THICKNESS_M), opening.id))
        cursor = u1
    if length - cursor > MIN_PIECE_M:
        solids.append(box(cursor, length, base, top))
    return solids, glass


def _slab(polygon: list[Point2], y0: float, thickness: float) -> trimesh.Trimesh:
    slab = extrude_polygon(Polygon(polygon), thickness)
    slab.apply_transform(trimesh.transformations.euler_matrix(math.pi / 2, 0, 0))
    slab.apply_translation((0, y0 + thickness, 0))
    return slab


def _stair_steps(element: SpecElement) -> list[trimesh.Trimesh]:
    """A straight flight rising along the footprint's long side; IFC stairs keep their footprint and rise."""
    c = [np.array(p) for p in element.footprint[:4]]
    if len(c) < 4:  # noqa: PLR2004
        return [_slab(element.footprint, element.base_m, element.height_m)]
    long_first = np.linalg.norm(c[1] - c[0]) >= np.linalg.norm(c[2] - c[1])
    origin, run, width = (c[0], c[1] - c[0], c[3] - c[0]) if long_first else (c[1], c[2] - c[1], c[0] - c[1])
    count = max(1, round(element.height_m / STAIR_RISER_M))
    steps = []
    for index in range(count):
        a, b = origin + run * index / count, origin + run * (index + 1) / count
        tread = [tuple(a), tuple(b), tuple(b + width), tuple(a + width)]
        rise = element.height_m * (index + 1) / count
        steps.append(_slab([(float(x), float(z)) for x, z in tread], element.base_m, rise))
    return steps


def _element_parts(element: SpecElement, facade: PbrSpec) -> list[tuple[str, trimesh.Trimesh, PbrSpec]]:
    if element.ifc_class == "IfcStair":
        return [(f"stair_{element.id}_{i}", step, STRUCTURE_PBR) for i, step in enumerate(_stair_steps(element))]
    mesh = _slab(element.footprint, element.base_m, element.height_m)
    if element.ifc_class == "IfcCurtainWall":
        return [(f"{GLASS_PREFIX}{element.id}", mesh, catalog.GLASS_PBR)]
    return [(f"wall_{element.id}", mesh, facade)]


def _furniture_boxes(patch: HitlOverridePatch) -> list[tuple[str, str, trimesh.Trimesh]]:
    boxes: list[tuple[str, str, trimesh.Trimesh]] = []
    for index, asset in enumerate(patch.staging_assets):
        info = catalog.get_staging_asset(asset.asset_id)
        if info is None:
            continue
        height = catalog.STAGING_HEIGHTS_M.get(asset.asset_id, 0.6)
        box = trimesh.creation.box(extents=(info.width_m, height, info.depth_m))
        box.apply_transform(trimesh.transformations.rotation_matrix(-math.radians(asset.rotation_deg), (0, 1, 0)))
        box.apply_translation((asset.position_xz[0], height / 2, asset.position_xz[1]))
        boxes.append((asset.room_id, f"{FURN_PREFIX}{index}_{asset.asset_id}", box))
    return boxes


def _pbr_for(patch: HitlOverridePatch, target: str, surface_class: str, default: PbrSpec) -> PbrSpec:
    for binding in patch.material_bindings:
        if binding.anchor.semantic_path == target and binding.surface_class == surface_class:
            return catalog.PBR_BY_PRESET.get(binding.preset_id, default)
    return default


def _host_storeys(spec: DrawingSpec) -> dict[str, tuple[str, float]]:
    """Each storey's walkable host and its height above that host; roofs and voids ride on the storey below."""
    walkable = spec.walkable_storeys()
    hosts: dict[str, tuple[str, float]] = {}
    for storey in spec.spatial.storeys:
        below = [s for s in walkable if s.elevation_m <= storey.elevation_m] or walkable[:1]
        host = max(below, key=lambda s: s.elevation_m)
        hosts[storey.id] = (host.id, storey.elevation_m - host.elevation_m)
    return hosts


def _room_height(spec: DrawingSpec, storey: SpecStorey, plan: GeometryPlan) -> float:
    measured = [r.height_m for r in spec.rooms if r.storey_id == storey.id and r.height_m is not None]
    return max(measured) if measured else plan.wall_height_m


def _structure_parts(spec: DrawingSpec, plan: GeometryPlan, patch: HitlOverridePatch) -> list[Part]:
    parts: list[Part] = []
    hosts = _host_storeys(spec)
    facade = _pbr_for(patch, "facade", "IfcWall", catalog.DEFAULT_WALL_PBR)
    floor_pbr = _pbr_for(patch, "floors", "IfcSlab", catalog.DEFAULT_FLOOR_PBR)
    ceiling_pbr = _pbr_for(patch, "ceilings", "IfcCovering", catalog.DEFAULT_CEILING_PBR)
    for wall in spec.walls:
        solids, glass = _wall_pieces(wall, spec.openings, plan)
        parts += [(wall.storey_id, f"wall_{wall.id}_{i}", piece, facade) for i, piece in enumerate(solids)]
        parts += [
            (wall.storey_id, f"{GLASS_PREFIX}{opening_id}", pane, catalog.GLASS_PBR) for pane, opening_id in glass
        ]
    slabbed: set[str] = set()
    for slab in spec.slabs:
        host, offset = hosts[slab.storey_id]
        walkable = slab.predefined_type in WALKABLE_SLAB_TYPES and offset == 0.0
        if walkable:
            slabbed.add(slab.storey_id)
        name = f"floor_{slab.id}" if walkable else f"wall_{slab.id}"
        mesh = _slab(slab.polygon, offset + slab.top_m - slab.thickness_m, slab.thickness_m)
        parts.append((host, name, mesh, floor_pbr if walkable else facade))
    for element in spec.elements:
        host, offset = hosts[element.storey_id]
        for name, mesh, pbr in _element_parts(element, facade):
            mesh.apply_translation((0.0, offset, 0.0))
            parts.append((host, name, mesh, pbr))
    for room in spec.rooms:
        height = room.height_m if room.height_m is not None else plan.wall_height_m
        if room.storey_id not in slabbed:
            parts.append(
                (
                    room.storey_id,
                    f"floor_{room.id}",
                    _slab(room.polygon, -plan.floor_thickness_m, plan.floor_thickness_m),
                    floor_pbr,
                )
            )
        if plan.ceiling_enabled:
            parts.append(
                (
                    room.storey_id,
                    f"ceiling_{room.id}",
                    _slab(room.polygon, height, plan.ceiling_thickness_m),
                    ceiling_pbr,
                )
            )
    return parts


def compile_scene(spec: DrawingSpec, plan: GeometryPlan, patch: HitlOverridePatch) -> CompiledScene:
    parts = _structure_parts(spec, plan, patch)
    room_storey = {room.id: room.storey_id for room in spec.rooms}
    parts += [
        (room_storey[room_id], name, box, catalog.FURNITURE_PBR) for room_id, name, box in _furniture_boxes(patch)
    ]
    pick_shells = {unit.id: f"{PICK_PREFIX}{unit.id}" for unit in spec.units_detected}
    for unit in spec.units_detected:
        height = _room_height(spec, spec.storey(unit.storey_id), plan)
        parts.append((unit.storey_id, pick_shells[unit.id], _slab(unit.polygon, 0.0, height), PICK_PBR))

    scene = trimesh.Scene()
    nodes = {storey.id: storey_node_name(storey.id) for storey in spec.walkable_storeys()}
    for storey in spec.walkable_storeys():
        lift = trimesh.transformations.translation_matrix((0.0, storey.elevation_m, 0.0))
        scene.graph.update(frame_from=scene.graph.base_frame, frame_to=nodes[storey.id], matrix=lift)
    for storey_id, name, mesh, pbr in parts:
        mesh.unmerge_vertices()
        _apply_material(mesh, pbr)
        scene.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name=nodes[storey_id])
    low, high = scene.bounds
    return CompiledScene(
        glb=bytes(scene.export(file_type="glb", include_normals=True)),
        mesh_names=[name for _, name, _, _ in parts],
        triangle_count=sum(len(mesh.faces) for _, _, mesh, _ in parts),
        pick_shells=pick_shells,
        storey_nodes=nodes,
        bounds_min=(float(low[0]), float(low[1]), float(low[2])),
        bounds_max=(float(high[0]), float(high[1]), float(high[2])),
    )
