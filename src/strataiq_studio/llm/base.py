import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from strataiq_studio.models import AgentProvider

_PYTHON_FENCE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class LlmCodeResponse:
    code: str
    model_id: str
    latency_ms: int
    raw_text: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LlmRuntimeProvider(Protocol):
    provider: AgentProvider

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse: ...


def extract_python_block(text: str) -> str:
    """Return the first fenced python block; fall back to the whole text only if it has no fences at all."""
    match = _PYTHON_FENCE.search(text)
    if match:
        return match.group(1).strip()
    return "" if "```" in text else text.strip()
