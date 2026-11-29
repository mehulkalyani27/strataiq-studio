from pathlib import Path

from strataiq_studio.config import Settings
from strataiq_studio.errors import AiDesignError
from strataiq_studio.llm.base import LlmRuntimeProvider
from strataiq_studio.llm.claude_cli_provider import ClaudeCliProvider
from strataiq_studio.llm.local_vllm_provider import LocalVllmProvider
from strataiq_studio.models import AgentProvider


def get_llm_provider(settings: Settings, working_dir: Path | None = None) -> LlmRuntimeProvider | None:
    match settings.agent_provider:
        case AgentProvider.DISABLED:
            return None
        case AgentProvider.CLAUDE_CLI:
            return ClaudeCliProvider(
                settings.claude_cli_bin, settings.ai_design_timeout_sec, settings.claude_model, working_dir
            )
        case AgentProvider.LOCAL_VLLM:
            if not settings.local_vllm_base_url:
                raise AiDesignError("LOCAL_VLLM_BASE_URL is required when AGENT_PROVIDER=LOCAL_VLLM")
            return LocalVllmProvider(settings.local_vllm_base_url, settings.ai_design_max_tokens)
