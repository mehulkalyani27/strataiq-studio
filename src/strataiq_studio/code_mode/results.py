from pydantic import BaseModel, ConfigDict, Field


class GuardrailRejection(BaseModel):
    model_config = ConfigDict(frozen=True)

    reason: str
    message: str
    persona_id: str
    lineage_step_id: str
    method: str


class CodeExecutionResult(BaseModel):
    success: bool
    ast_valid: bool
    stdout_logs: list[str] = Field(default_factory=list)
    mutations_applied: int = 0
    sdk_calls_count: int = 0
    guardrail_rejections: list[GuardrailRejection] = Field(default_factory=list)
    script_sha256: str
    error: str | None = None
    duration_ms: int = 0
