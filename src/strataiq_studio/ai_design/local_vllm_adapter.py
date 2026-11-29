from pathlib import Path

from strataiq_studio.ai_design.base import AiDesignResult
from strataiq_studio.constants import LOCAL_VLLM_COLD_START_TTL_SECS
from strataiq_studio.models import AgentProvider


class LocalVllmAdapter:
    """Tier 3 sovereign-VPC adapter for an OpenAI-compatible vLLM/Ollama endpoint; no external egress."""

    provider = AgentProvider.LOCAL_VLLM

    def __init__(
        self,
        base_url: str,
        max_tokens: int,
        max_turns: int,
        cold_start_ttl_sec: int = LOCAL_VLLM_COLD_START_TTL_SECS,
    ) -> None:
        self._base_url = base_url
        self._max_tokens = max_tokens
        self._max_turns = max_turns
        self._cold_start_ttl_sec = min(cold_start_ttl_sec, LOCAL_VLLM_COLD_START_TTL_SECS)

    async def run_design_pass(self, job_dir: Path, brief: str) -> AiDesignResult:
        raise NotImplementedError(f"LOCAL_VLLM adapter is not implemented yet ({job_dir}, {len(brief)})")
