from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from strataiq_studio.models import HitlOverridePatch


class ArchitecturalSignature(BaseModel):
    room_count: int = Field(ge=0)
    total_area_sqm: float = Field(ge=0)
    ceiling_height_m: float = Field(ge=0)
    room_types: list[str]
    window_count: int = Field(ge=0)
    aspect_ratio: float = Field(ge=0)


class MaterialSwap(BaseModel):
    target: str
    surface_class: str
    from_preset: str
    to_preset: str


class HumanFeedback(BaseModel):
    approved: bool
    human_diff_summary: list[str] = Field(default_factory=list)
    material_swaps: list[MaterialSwap] = Field(default_factory=list)
    lighting_adjustments: dict[str, float | str] = Field(default_factory=dict)
    asset_repositions: list[dict[str, Any]] = Field(default_factory=list)
    final_lighting: dict[str, Any] | None = None
    operator_id: str | None = None
    decisions: int = 0
    decisions_kept: int = 0
    acceptance_rate: float = 1.0
    diff_sha256: str = ""


class EpisodeRecord(BaseModel):
    episode_id: str
    tenant_id: str
    project_id: str
    job_id: str
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    architectural_signature: ArchitecturalSignature
    ai_patch_snapshot: HitlOverridePatch
    critic_score: float | None = None
    guardrail_rejections: list[dict[str, Any]] = Field(default_factory=list)
    human_feedback: HumanFeedback | None = None
    tower_id: str | None = None
    lineage_id: str | None = None
    mlflow_run_id: str | None = None
    recalled_episode_ids: list[str] = Field(default_factory=list)
    applied_procedural_rule_ids: list[str] = Field(default_factory=list)


class ProceduralRule(BaseModel):
    rule_id: str
    tenant_id: str
    target_persona: str
    condition_tags: list[str] = Field(default_factory=list)
    directive: str
    reference_code_snippet: str | None = None
    confidence_score: float = Field(ge=0.0, le=1.0)
    evidence_episode_ids: list[str] = Field(default_factory=list)
    version: int = 1
    active: bool = False
    pattern_key: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    reversal_penalty: float = 0.0
    enriched: bool = False
