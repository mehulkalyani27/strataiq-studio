from typing import Any

from strataiq_studio.constants import LOCAL_VLLM_COLD_START_TTL_SECS
from strataiq_studio.llm.base import LlmCodeResponse
from strataiq_studio.models import AgentProvider


class LocalVllmProvider:
    """Tier 3 sovereign-VPC adapter for an OpenAI-compatible vLLM/Ollama endpoint; no external egress."""

    provider = AgentProvider.LOCAL_VLLM

    def __init__(
        self, base_url: str, max_tokens: int, cold_start_ttl_sec: int = LOCAL_VLLM_COLD_START_TTL_SECS
    ) -> None:
        self._base_url = base_url
        self._max_tokens = max_tokens
        self._cold_start_ttl_sec = min(cold_start_ttl_sec, LOCAL_VLLM_COLD_START_TTL_SECS)

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        raise NotImplementedError("LOCAL_VLLM provider is not implemented yet")
