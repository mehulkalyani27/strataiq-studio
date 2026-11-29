import math
from collections.abc import Sequence

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from strataiq_studio.constants import (
    CAMERA_EYE_HEIGHT_M,
    DOOR_CLEARANCE_MARGIN_M,
    SAFE_EXPOSURE,
    SAFE_ROOM_LIGHT_KELVIN,
    SAFE_SUN_AZIMUTH_DEG,
    SAFE_SUN_ELEVATION_DEG,
)
from strataiq_studio.errors import GuardrailViolationError
from strataiq_studio.mcp_server.catalog import (
    HDRI_PRESETS,
    RESTRICTED_FOR_STRUCTURAL_CATEGORIES,
    STRUCTURAL_SURFACE_CLASSES,
    get_material_preset,
    get_staging_asset,
)
from strataiq_studio.models import FloorPlan, Level, LightingRig, OpeningKind, Room, StagingAsset


def validate_material_assignment(surface_class: str, preset_id: str) -> None:
    preset = get_material_preset(preset_id)
    if preset is None:
        raise GuardrailViolationError(f"Unknown material preset '{preset_id}'. Call list_material_presets.")
    if surface_class in STRUCTURAL_SURFACE_CLASSES and preset.category in RESTRICTED_FOR_STRUCTURAL_CATEGORIES:
        raise GuardrailViolationError(
            f"'{preset.category}' material '{preset_id}' is not allowed on structural class "
            f"'{surface_class}'. Choose an opaque preset."
        )
    if surface_class not in preset.allowed_surface_classes:
        allowed = ", ".join(sorted(preset.allowed_surface_classes))
        raise GuardrailViolationError(
            f"Preset '{preset_id}' cannot be applied to '{surface_class}'. Allowed classes: {allowed}."
        )


def validate_lighting_rig(rig: LightingRig) -> None:
    if rig.hdri_preset not in HDRI_PRESETS:
        raise GuardrailViolationError(f"Unknown hdri_preset '{rig.hdri_preset}'. Allowed: {', '.join(HDRI_PRESETS)}.")
    _require_range("sun_elevation_deg", rig.sun_elevation_deg, SAFE_SUN_ELEVATION_DEG)
    _require_range("sun_azimuth_deg", rig.sun_azimuth_deg, SAFE_SUN_AZIMUTH_DEG)
    _require_range("room_light_kelvin", rig.room_light_kelvin, SAFE_ROOM_LIGHT_KELVIN)
    _require_range("exposure", rig.exposure, SAFE_EXPOSURE)


def _require_range(name: str, value: float, bounds: tuple[float, float] | tuple[int, int]) -> None:
    low, high = bounds
    if not (math.isfinite(value) and low <= value <= high):
        raise GuardrailViolationError(f"{name}={value} is outside the safe range [{low}, {high}].")


def find_room(floorplan: FloorPlan, room_id: str) -> tuple[Level, Room]:
    for level in floorplan.levels:
        for room in level.rooms:
            if room.id == room_id:
                return level, room
    raise GuardrailViolationError(f"Unknown room_id '{room_id}'. Call inspect_scene_summary.")


def _footprint(x: float, z: float, width_m: float, depth_m: float, rotation_deg: float) -> Polygon:
    half_w, half_d = width_m / 2, depth_m / 2
    angle = math.radians(rotation_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    corners = [(-half_w, -half_d), (half_w, -half_d), (half_w, half_d), (-half_w, half_d)]
    return Polygon([(x + cx * cos_a - cz * sin_a, z + cx * sin_a + cz * cos_a) for cx, cz in corners])


def _blocking_geometries(level: Level) -> list[tuple[str, BaseGeometry]]:
    blockers: list[tuple[str, BaseGeometry]] = [
        ("a wall", LineString([wall.start, wall.end]).buffer(wall.thickness / 2, cap_style="flat"))
        for wall in level.walls
    ]
    blockers.extend(
        (
            f"the clearance zone of door '{opening.id}'",
            Point(opening.position).buffer(opening.width + DOOR_CLEARANCE_MARGIN_M),
        )
        for opening in level.openings
        if opening.kind is OpeningKind.DOOR
    )
    return blockers


def validate_staging_placement(  # noqa: PLR0913, PLR0917
    floorplan: FloorPlan,
    room_id: str,
    asset_id: str,
    x: float,
    z: float,
    rotation_deg: float,
    existing: Sequence[StagingAsset] = (),
) -> None:
    spec = get_staging_asset(asset_id)
    if spec is None:
        raise GuardrailViolationError(f"Unknown asset_id '{asset_id}'.")
    level, room = find_room(floorplan, room_id)
    footprint = _footprint(x, z, spec.width_m, spec.depth_m, rotation_deg)
    if not Polygon(room.polygon).contains(footprint):
        raise GuardrailViolationError(f"Asset '{asset_id}' at ({x}, {z}) is not fully inside room '{room_id}'.")
    for label, blocker in _blocking_geometries(level):
        if footprint.intersects(blocker):
            raise GuardrailViolationError(f"Asset '{asset_id}' at ({x}, {z}) overlaps {label}. Move it.")
    for placed in existing:
        placed_spec = get_staging_asset(placed.asset_id)
        if placed_spec is None or placed.room_id != room_id:
            continue
        placed_x, placed_z = placed.position_xz
        placed_footprint = _footprint(placed_x, placed_z, placed_spec.width_m, placed_spec.depth_m, placed.rotation_deg)
        if footprint.intersects(placed_footprint):
            raise GuardrailViolationError(f"Asset '{asset_id}' at ({x}, {z}) overlaps staged '{placed.asset_id}'.")


def validate_camera_point(floorplan: FloorPlan, position_xyz: tuple[float, float, float]) -> None:
    x, y, z = position_xyz
    _require_range("camera height (y)", y, CAMERA_EYE_HEIGHT_M)
    point = Point(x, z)
    if not any(Polygon(room.polygon).contains(point) for level in floorplan.levels for room in level.rooms):
        raise GuardrailViolationError(f"Camera position ({x}, {z}) is outside the floor bounds.")
