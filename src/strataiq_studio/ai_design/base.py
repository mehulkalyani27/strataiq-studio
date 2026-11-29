from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from strataiq_studio.models import AgentProvider


class AiDesignStatus(StrEnum):
    COMPLETED = "COMPLETED"
    FALLBACK_DEFAULTS = "FALLBACK_DEFAULTS"
    SKIPPED = "SKIPPED"


class AiDesignResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: AiDesignStatus
    provider: AgentProvider
    model_id: str = "unknown"
    tool_call_count: int = 0
    guardrail_rejections_count: int = 0
    error: str | None = None


class DesignAgentAdapter(Protocol):
    provider: AgentProvider

    async def run_design_pass(self, job_dir: Path, brief: str) -> AiDesignResult: ...
