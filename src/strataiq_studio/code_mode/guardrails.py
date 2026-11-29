import math
from collections.abc import Sequence

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from strataiq_studio.code_mode.catalog import (
    HDRI_PRESETS,
    RESTRICTED_FOR_STRUCTURAL_CATEGORIES,
    STRUCTURAL_SURFACE_CLASSES,
    get_material_preset,
    get_staging_asset,
)
from strataiq_studio.constants import (
    CAMERA_EYE_HEIGHT_M,
    MIN_DOOR_CLEAR_PATH_M,
    SAFE_EXPOSURE,
    SAFE_ROOM_LIGHT_KELVIN,
    SAFE_SUN_AZIMUTH_DEG,
    SAFE_SUN_ELEVATION_DEG,
)
from strataiq_studio.errors import GuardrailViolationError
from strataiq_studio.models import FloorPlan, Level, LightingRig, OpeningKind, Room, StagingAsset


def validate_material_assignment(surface_class: str, preset_id: str) -> None:
    preset = get_material_preset(preset_id)
    if preset is None:
        raise GuardrailViolationError("UNKNOWN_PRESET", f"Unknown material preset '{preset_id}'.")
    if surface_class in STRUCTURAL_SURFACE_CLASSES and preset.category in RESTRICTED_FOR_STRUCTURAL_CATEGORIES:
        raise GuardrailViolationError(
            "MATERIAL_ONTOLOGY",
            f"'{preset.category}' material '{preset_id}' is not allowed on structural class '{surface_class}'.",
        )
    if surface_class not in preset.allowed_surface_classes:
        allowed = ", ".join(sorted(preset.allowed_surface_classes))
        raise GuardrailViolationError(
            "SURFACE_MISMATCH", f"Preset '{preset_id}' cannot be applied to '{surface_class}'. Allowed: {allowed}."
        )


def _require_range(name: str, value: float, bounds: tuple[float, float] | tuple[int, int]) -> None:
    low, high = bounds
    if not (math.isfinite(value) and low <= value <= high):
        raise GuardrailViolationError("LIGHTING_RANGE", f"{name}={value} is outside the safe range [{low}, {high}].")


def validate_lighting_rig(rig: LightingRig) -> None:
    if rig.hdri_preset not in HDRI_PRESETS:
        raise GuardrailViolationError(
            "LIGHTING_RANGE", f"Unknown hdri_preset '{rig.hdri_preset}'. Allowed: {', '.join(HDRI_PRESETS)}."
        )
    _require_range("sun_elevation_deg", rig.sun_elevation_deg, SAFE_SUN_ELEVATION_DEG)
    _require_range("sun_azimuth_deg", rig.sun_azimuth_deg, SAFE_SUN_AZIMUTH_DEG)
    _require_range("room_light_kelvin", rig.room_light_kelvin, SAFE_ROOM_LIGHT_KELVIN)
    _require_range("exposure", rig.exposure, SAFE_EXPOSURE)


def find_room(floorplan: FloorPlan, room_id: str) -> tuple[Level, Room]:
    for level in floorplan.levels:
        for room in level.rooms:
            if room.id == room_id:
                return level, room
    raise GuardrailViolationError("UNKNOWN_ROOM", f"Unknown room_id '{room_id}'.")


def footprint_polygon(x: float, z: float, width_m: float, depth_m: float, rotation_deg: float) -> Polygon:
    half_w, half_d = width_m / 2, depth_m / 2
    angle = math.radians(rotation_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    corners = [(-half_w, -half_d), (half_w, -half_d), (half_w, half_d), (-half_w, half_d)]
    return Polygon([(x + cx * cos_a - cz * sin_a, z + cx * sin_a + cz * cos_a) for cx, cz in corners])


def _blockers(level: Level) -> list[tuple[str, str, BaseGeometry]]:
    blockers: list[tuple[str, str, BaseGeometry]] = [
        (
            "SPATIAL_WALL_COLLISION",
            "a wall",
            LineString([wall.start, wall.end]).buffer(wall.thickness / 2, cap_style="flat"),
        )
        for wall in level.walls
    ]
    blockers.extend(
        (
            "SPATIAL_DOOR_CLEARANCE",
            f"the {MIN_DOOR_CLEAR_PATH_M}m clear path of door '{opening.id}'",
            Point(opening.position).buffer(max(opening.width, MIN_DOOR_CLEAR_PATH_M)),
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
        raise GuardrailViolationError("UNKNOWN_ASSET", f"Unknown asset_id '{asset_id}'.")
    level, room = find_room(floorplan, room_id)
    footprint = footprint_polygon(x, z, spec.width_m, spec.depth_m, rotation_deg)
    if not Polygon(room.polygon).contains(footprint):
        raise GuardrailViolationError(
            "SPATIAL_OUT_OF_ROOM", f"Asset '{asset_id}' at ({x}, {z}) is not fully inside room '{room_id}'."
        )
    for reason, label, blocker in _blockers(level):
        if footprint.intersects(blocker):
            raise GuardrailViolationError(reason, f"Asset '{asset_id}' at ({x}, {z}) overlaps {label}.")
    for placed in existing:
        placed_spec = get_staging_asset(placed.asset_id)
        if placed_spec is None or placed.room_id != room_id:
            continue
        placed_x, placed_z = placed.position_xz
        placed_footprint = footprint_polygon(
            placed_x, placed_z, placed_spec.width_m, placed_spec.depth_m, placed.rotation_deg
        )
        if footprint.intersects(placed_footprint):
            raise GuardrailViolationError(
                "SPATIAL_ASSET_OVERLAP", f"Asset '{asset_id}' at ({x}, {z}) overlaps staged '{placed.asset_id}'."
            )


def validate_camera_point(floorplan: FloorPlan, position_xyz: tuple[float, float, float]) -> None:
    x, y, z = position_xyz
    if not (math.isfinite(y) and CAMERA_EYE_HEIGHT_M[0] <= y <= CAMERA_EYE_HEIGHT_M[1]):
        raise GuardrailViolationError(
            "CAMERA_OUT_OF_BOUNDS",
            f"camera height y={y} is outside [{CAMERA_EYE_HEIGHT_M[0]}, {CAMERA_EYE_HEIGHT_M[1]}].",
        )
    point = Point(x, z)
    if not any(Polygon(room.polygon).contains(point) for level in floorplan.levels for room in level.rooms):
        raise GuardrailViolationError(
            "CAMERA_OUT_OF_BOUNDS", f"camera position ({x}, {z}) is outside the floor bounds."
        )
