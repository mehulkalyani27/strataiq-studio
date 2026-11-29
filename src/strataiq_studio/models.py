from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class PipelineStage(StrEnum):
    QUEUED = "QUEUED"
    PARSING = "PARSING"
    RECONSTRUCTING = "RECONSTRUCTING"
    BAKING = "BAKING"
    COMPRESSING = "COMPRESSING"
    READY = "READY"
    FAILED = "FAILED"


class ProjectLifecycle(StrEnum):
    DRAFT = "DRAFT"
    STAGING = "STAGING"
    PUBLISHED = "PUBLISHED"
    ARCHIVED = "ARCHIVED"


class UnitStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    RESERVED = "RESERVED"
    SOLD = "SOLD"
    UNAVAILABLE = "UNAVAILABLE"
    SUPERSEDED = "SUPERSEDED"


class InventoryAuthorityMode(StrEnum):
    EXTERNAL_AUTHORITATIVE = "EXTERNAL_AUTHORITATIVE"
    STRATAIQ_LEASE_MASTER = "STRATAIQ_LEASE_MASTER"


class RetentionMode(StrEnum):
    RETENTION_ENABLED = "RETENTION_ENABLED"
    EPHEMERAL_AUTO_PURGE = "EPHEMERAL_AUTO_PURGE"


class AgentProvider(StrEnum):
    DISABLED = "DISABLED"
    GEMINI_CLI = "GEMINI_CLI"
    API_GEMINI = "API_GEMINI"
    API_LITELLM = "API_LITELLM"
    LOCAL_VLLM = "LOCAL_VLLM"


class CoordinateSystem(StrEnum):
    Y_UP_METERS = "Y_UP_METERS"


class Vec3(BaseModel):
    x: float
    y: float
    z: float


class Spawn(BaseModel):
    position: Vec3
    yaw_degrees: float


class Bounds(BaseModel):
    min: Vec3
    max: Vec3


class Room(BaseModel):
    id: str
    name: str
    polygon: list[tuple[float, float]]


class WallCollider(BaseModel):
    start: tuple[float, float]
    end: tuple[float, float]


class PickShell(BaseModel):
    id: str
    unit_id: str | None = None
    mesh_name: str


class BundleAssets(BaseModel):
    lod0_glb: str
    lod1_glb: str
    lightmap_ktx2: str
    lightmap_png: str


class BundleManifest(BaseModel):
    version: str
    coordinate_system: CoordinateSystem
    spawn: Spawn
    bounds: Bounds
    rooms: list[Room]
    wall_colliders: list[WallCollider]
    pick_shells: list[PickShell]
    assets: BundleAssets


class Wall(BaseModel):
    start: tuple[float, float]
    end: tuple[float, float]
    thickness: float
    height: float


class OpeningKind(StrEnum):
    DOOR = "DOOR"
    WINDOW = "WINDOW"


class Opening(BaseModel):
    id: str
    kind: OpeningKind
    position: tuple[float, float]
    width: float


class Level(BaseModel):
    id: str
    elevation: float
    walls: list[Wall]
    rooms: list[Room]
    openings: list[Opening] = Field(default_factory=list)


class FloorPlan(BaseModel):
    units: str = "meters"
    origin_rebased: bool
    levels: list[Level]


class MultiAnchorKey(BaseModel):
    global_id: str | None = None
    semantic_path: str | None = None
    centroid: tuple[float, float, float] | None = None


class MaterialBinding(BaseModel):
    anchor: MultiAnchorKey
    surface_class: str
    preset_id: str
    persona_id: str | None = None
    lineage_step_id: str | None = None


class LightingRig(BaseModel):
    hdri_preset: str
    sun_elevation_deg: float
    sun_azimuth_deg: float
    room_light_kelvin: int
    exposure: float
    persona_id: str | None = None
    lineage_step_id: str | None = None


class StagingAsset(BaseModel):
    room_id: str
    asset_id: str
    position_xz: tuple[float, float]
    rotation_deg: float
    persona_id: str | None = None
    lineage_step_id: str | None = None


class CameraWaypoint(BaseModel):
    id: str
    label: str
    position_xyz: tuple[float, float, float]
    look_at_xyz: tuple[float, float, float]
    persona_id: str | None = None
    lineage_step_id: str | None = None


class PersonaAuditSummary(BaseModel):
    persona_id: str
    sdk_calls_count: int = Field(ge=0)
    guardrail_rejections_count: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    summary: str


class AiDesignAudit(BaseModel):
    provider: AgentProvider
    model_id: str
    generated_at_utc: datetime
    guardrail_rejections_count: int = Field(ge=0)
    human_approved: bool
    code_mode_enabled: bool = True
    lineage_id: str | None = None
    lineage_sha256: str | None = None
    mlflow_run_id: str | None = None
    mlflow_experiment_id: str | None = None
    critic_score: float | None = Field(default=None, ge=0.0, le=1.0)
    persona_summaries: list[PersonaAuditSummary] = Field(default_factory=list)


class HitlOverridePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    material_bindings: list[MaterialBinding] = Field(default_factory=list)
    lighting_rig: LightingRig | None = None
    staging_assets: list[StagingAsset] = Field(default_factory=list)
    camera_waypoints: list[CameraWaypoint] = Field(default_factory=list)
    ai_design_audit: AiDesignAudit | None = None
