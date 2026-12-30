from pydantic import BaseModel, ConfigDict, Field

from strataiq_studio.qto.models import QtoSummary

DEFAULT_UNIT_PREFIX = "A"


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
    qto: QtoSummary | None = None


class ManifestTower(BaseModel):
    id: str
    name: str
    total_floors: int
    default_floor_height_m: float
    unit_prefix: str


class BuildingManifest(BaseModel):
    """What the web client loads (written by the backend): the building's floors and the template they show."""

    model_config = ConfigDict(extra="forbid")

    version: str = "2"
    coordinate_system: str = "Y_UP_METERS"
    generated_at_utc: str
    tower: ManifestTower
    total_height_m: float
    templates: list[ManifestTemplate]
    slots: list[ManifestSlot]


def unit_code(prefix: str, floor_number: int, unit_index: int) -> str:
    return f"{prefix}-{floor_number}{unit_index:02d}"
