from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from strataiq_studio.geometry.lighting import LightingSpec
from strataiq_studio.models import Bounds, Opening, Room, Spawn, Wall, WallCollider
from strataiq_studio.qto.models import QtoSummary

BUILDING_INGEST_JOB_TYPE = "BUILDING_INGEST"


class ScaleMethod(StrEnum):
    HEADER = "HEADER"
    INFERRED = "INFERRED"
    ASSUMED = "ASSUMED"


class ScaleInfo(BaseModel):
    factor_to_m: float = Field(gt=0)
    method: ScaleMethod
    confidence: float = Field(ge=0.0, le=1.0)
    needs_confirmation: bool


class UnitShell(BaseModel):
    local_id: str
    name: str
    polygon: list[tuple[float, float]]
    centroid: tuple[float, float]
    area_sqm: float = Field(ge=0)
    room_ids: list[str] = Field(default_factory=list)


class TourStop(BaseModel):
    id: str
    label: str
    position_xyz: tuple[float, float, float]
    look_at_xyz: tuple[float, float, float]


class BakeState(BaseModel):
    status: str
    input_sha256: str


class TemplateLevel(BaseModel):
    """One walkable storey: its plan geometry in the shared local frame, with y=0 at this storey's floor."""

    model_config = ConfigDict(extra="forbid")

    storey_id: str
    name: str
    floor_number: int = Field(ge=1)
    elevation_m: float
    height_m: float = Field(gt=0)
    glb_node: str
    spawn: Spawn
    bounds: Bounds
    rooms: list[Room]
    walls: list[Wall]
    wall_colliders: list[WallCollider]
    openings: list[Opening]
    unit_shells: list[UnitShell]
    tour: list[TourStop]


class TemplateManifest(BaseModel):
    """Runtime manifest of one ingested building in a datum-centred local frame (metres, x/z plane, y up)."""

    model_config = ConfigDict(extra="forbid")

    version: str = "2"
    template_id: str
    coordinate_system: str = "Y_UP_METERS"
    units: str = "meters"
    source_format: str
    schema_version: str
    building_name: str
    datum_source: str
    source_origin_xy: tuple[float, float]
    datum_elevation_m: float
    core_centroid_xy: tuple[float, float] | None
    scale: ScaleInfo
    levels: list[TemplateLevel] = Field(min_length=1)
    bake: BakeState
    lighting: LightingSpec
    assets: dict[str, str | None]
    qto: QtoSummary | None = None


class BuildingIngestJob(BaseModel):
    """Backend -> studio: one uploaded source file; everything else is derived from the file itself."""

    job_type: str = BUILDING_INGEST_JOB_TYPE
    job_id: str
    tenant_id: str
    tower_id: str
    template_id: str
    upload_filename: str


class DerivedStorey(BaseModel):
    floor_number: int = Field(ge=1)
    label: str
    elevation_m: float
    height_m: float = Field(gt=0)


class DerivedBuilding(BaseModel):
    """Building, storey and unit metadata read from the source file, which the backend applies to the tower."""

    name: str | None
    source_format: str
    schema_version: str
    storeys: list[DerivedStorey] = Field(min_length=1)


class UnitShellSummary(BaseModel):
    local_id: str
    name: str
    centroid: tuple[float, float]
    area_sqm: float
    floor_number: int = Field(ge=1)


class TemplateCompletion(BaseModel):
    status: str
    error: str | None = None
    manifest_path: str | None = None
    scale: ScaleInfo | None = None
    unit_shells: list[UnitShellSummary] = Field(default_factory=list)
    bake_input_sha256: str | None = None
    bake_status: str | None = None
    building: DerivedBuilding | None = None
