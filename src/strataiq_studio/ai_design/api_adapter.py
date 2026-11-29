from pathlib import Path

from strataiq_studio.ai_design.base import AiDesignResult
from strataiq_studio.constants import API_INFERENCE_TIMEOUT_SECS
from strataiq_studio.models import AgentProvider


class ApiDesignAdapter:
    """Cloud ZDR adapter (Gemini GenAI SDK or LiteLLM) calling the same MCP tools with hard caps."""

    def __init__(
        self,
        provider: AgentProvider,
        api_key: str,
        max_tokens: int,
        max_turns: int,
        inference_timeout_sec: int = API_INFERENCE_TIMEOUT_SECS,
    ) -> None:
        if provider not in {AgentProvider.API_GEMINI, AgentProvider.API_LITELLM}:
            raise ValueError(f"ApiDesignAdapter does not support {provider}")
        self.provider: AgentProvider = provider
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._max_turns = max_turns
        self._inference_timeout_sec = min(inference_timeout_sec, API_INFERENCE_TIMEOUT_SECS)

    async def run_design_pass(self, job_dir: Path, brief: str) -> AiDesignResult:
        raise NotImplementedError(f"{self.provider} adapter is not implemented yet ({job_dir}, {len(brief)})")
