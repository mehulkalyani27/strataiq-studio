from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from strataiq_studio.code_mode.results import GuardrailRejection
from strataiq_studio.models import AgentProvider, HitlOverridePatch


class AiDesignStatus(StrEnum):
    COMPLETED = "COMPLETED"
    FALLBACK_DEFAULTS = "FALLBACK_DEFAULTS"
    SKIPPED = "SKIPPED"


class DesignJobContext(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    job_id: str
    tenant_id: str
    project_id: str
    job_dir: Path
    brief: str
    source_drawing_sha256: str = ""
    policy_snapshot: dict[str, Any] = Field(default_factory=dict)
    tower_id: str | None = None
    tower_style: dict[str, Any] | None = None
    seed_camera: dict[str, Any] | None = None


class AgentStepRecord(BaseModel):
    persona_id: str
    lineage_step_id: str
    kind: str
    provider: str
    model_id: str
    code_script_sha256: str
    code_script_text: str
    sdk_calls_count: int
    mutations_applied: int
    guardrail_rejections: list[GuardrailRejection]
    ast_valid: bool
    success: bool
    error: str | None = None
    scene_plan: dict[str, Any] | None = None
    duration_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    recalled_episode_ids: list[str] = Field(default_factory=list)
    procedural_rule_ids: list[str] = Field(default_factory=list)


class CriticReport(BaseModel):
    overall: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float]
    notes: dict[str, str]
    approved: bool
    lowest_persona: str


class DesignRunResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: AiDesignStatus
    provider: AgentProvider
    patch: HitlOverridePatch | None = None
    steps: list[AgentStepRecord] = Field(default_factory=list)
    critic: CriticReport | None = None
    lineage_id: str | None = None
    lineage_sha256: str | None = None
    mlflow_run_id: str | None = None
    error: str | None = None
