from typing import Any

from strataiq_studio.constants import API_INFERENCE_TIMEOUT_SECS
from strataiq_studio.llm.base import LlmCodeResponse
from strataiq_studio.models import AgentProvider


class ApiProvider:
    """Cloud ZDR adapter (Gemini GenAI or LiteLLM). Same Code Mode contract as every other provider."""

    def __init__(
        self,
        provider: AgentProvider,
        api_key: str,
        max_tokens: int,
        inference_timeout_sec: int = API_INFERENCE_TIMEOUT_SECS,
    ) -> None:
        if provider not in {AgentProvider.API_GEMINI, AgentProvider.API_LITELLM}:
            raise ValueError(f"ApiProvider does not support {provider}")
        self.provider: AgentProvider = provider
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._inference_timeout_sec = min(inference_timeout_sec, API_INFERENCE_TIMEOUT_SECS)

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        raise NotImplementedError(f"{self.provider} provider is not implemented yet")
