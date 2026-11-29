from pydantic import BaseModel, ConfigDict, Field

from strataiq_studio.constants import SLAB_THICKNESS_M


class ManifestUnit(BaseModel):
    unit_code: str
    local_unit_id: str
    pick_shell_id: str


class ManifestSlot(BaseModel):
    floor_number: int = Field(ge=1)
    label: str
    status: str
    template_id: str | None
    z_elevation_m: float
    floor_height_m: float
    ceiling_height_m: float
    alignment_offset_xy: tuple[float, float]
    alignment_source: str
    unit_prefix: str
    units: list[ManifestUnit]


class ManifestTemplate(BaseModel):
    id: str
    version: str
    label: str
    status: str
    bake_status: str
    error: str | None = None
    manifest_path: str | None
    floors: list[int]


class ManifestTower(BaseModel):
    id: str
    name: str
    total_floors: int
    default_floor_height_m: float
    unit_prefix: str


class BuildingManifest(BaseModel):
    """What the web client loads: the whole tower as slots (stable elevations) instancing shared templates."""

    model_config = ConfigDict(extra="forbid")

    version: str = "1"
    coordinate_system: str = "Y_UP_METERS"
    generated_at_utc: str
    tower: ManifestTower
    total_height_m: float
    templates: list[ManifestTemplate]
    slots: list[ManifestSlot]


def compute_elevations(
    total_floors: int, default_height_m: float, overrides: dict[int, float]
) -> list[tuple[float, float]]:
    """(z_elevation_m, floor_height_m) for floors 1..N; every floor counts whether or not it has been uploaded."""
    result: list[tuple[float, float]] = []
    z = 0.0
    for floor in range(1, total_floors + 1):
        height = overrides.get(floor, default_height_m)
        result.append((round(z, 6), height))
        z += height
    return result


def ceiling_height(floor_height_m: float) -> float:
    return round(floor_height_m - SLAB_THICKNESS_M, 6)


def unit_code(prefix: str, floor_number: int, unit_index: int) -> str:
    return f"{prefix}-{floor_number}{unit_index:02d}"
