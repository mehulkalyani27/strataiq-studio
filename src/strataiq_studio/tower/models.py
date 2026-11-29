from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from strataiq_studio.models import Bounds, Opening, Room, Spawn, Wall, WallCollider


class FloorScope(StrEnum):
    SINGLE_FLOOR = "SINGLE_FLOOR"
    TYPICAL_FLOOR_RANGE = "TYPICAL_FLOOR_RANGE"
    FULL_BUILDING_3D = "FULL_BUILDING_3D"


class AlignmentMethod(StrEnum):
    REFERENCE = "REFERENCE"
    CORE_CENTROID = "CORE_CENTROID"
    WALL_GRID_VOTE = "WALL_GRID_VOTE"
    BBOX_CENTER = "BBOX_CENTER"
    MANUAL = "MANUAL"


class ScaleMethod(StrEnum):
    HEADER = "HEADER"
    INFERRED = "INFERRED"
    USER_LENGTH = "USER_LENGTH"
    ASSUMED = "ASSUMED"


class AlignmentResult(BaseModel):
    offset_xy: tuple[float, float]
    method: AlignmentMethod
    confidence: float = Field(ge=0.0, le=1.0)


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
    synthetic: bool
    room_ids: list[str] = Field(default_factory=list)


class TourStop(BaseModel):
    id: str
    label: str
    position_xyz: tuple[float, float, float]
    look_at_xyz: tuple[float, float, float]


class BakeState(BaseModel):
    status: str
    input_sha256: str
    ceiling_height_m: float


class TemplateManifest(BaseModel):
    """Per-template runtime manifest in a datum-centred local frame (meters, x/z plane, y up, y=0 is the floor)."""

    model_config = ConfigDict(extra="forbid")

    version: str = "1"
    template_id: str
    coordinate_system: str = "Y_UP_METERS"
    units: str = "meters"
    datum_source: str
    source_origin_xy: tuple[float, float]
    bbox_center_xy: tuple[float, float]
    core_centroid_xy: tuple[float, float] | None
    spawn: Spawn
    bounds: Bounds
    rooms: list[Room]
    walls: list[Wall]
    wall_colliders: list[WallCollider]
    openings: list[Opening]
    unit_shells: list[UnitShell]
    tour: list[TourStop]
    scale: ScaleInfo
    alignment: AlignmentResult
    playable_fallbacks: list[str]
    design_vibe: str | None
    bake: BakeState
    assets: dict[str, str | None]


class FloorIngestJob(BaseModel):
    job_type: str = "FLOOR_TEMPLATE_INGEST"
    job_id: str
    tenant_id: str
    tower_id: str
    template_id: str
    upload_filename: str
    scope: FloorScope
    floor_start: int = Field(ge=1)
    floor_end: int = Field(ge=1)
    label: str | None = None
    design_vibe: str | None = None
    overall_length_m: float | None = Field(default=None, gt=0)
    default_floor_height_m: float = Field(default=3.0, gt=0)
    unit_prefix: str = "A"
    reference_template_id: str | None = None


class TemplateCompletion(BaseModel):
    status: str
    error: str | None = None
    manifest_path: str | None = None
    alignment: AlignmentResult | None = None
    scale: ScaleInfo | None = None
    unit_shells: list[dict[str, Any]] = Field(default_factory=list)
    playable_fallbacks: list[str] = Field(default_factory=list)
    bake_input_sha256: str | None = None
    bake_status: str | None = None
