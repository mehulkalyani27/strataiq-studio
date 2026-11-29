from pathlib import Path

from strataiq_studio.ai_design.api_adapter import ApiDesignAdapter
from strataiq_studio.ai_design.base import DesignAgentAdapter
from strataiq_studio.ai_design.gemini_cli_adapter import GeminiCliAdapter
from strataiq_studio.ai_design.local_vllm_adapter import LocalVllmAdapter
from strataiq_studio.config import Settings
from strataiq_studio.errors import AiDesignError
from strataiq_studio.models import AgentProvider


def get_design_agent(settings: Settings, gemini_working_dir: Path | None = None) -> DesignAgentAdapter | None:
    match settings.agent_provider:
        case AgentProvider.DISABLED:
            return None
        case AgentProvider.GEMINI_CLI:
            return GeminiCliAdapter(settings.gemini_cli_bin, settings.ai_design_timeout_sec, gemini_working_dir)
        case AgentProvider.API_GEMINI | AgentProvider.API_LITELLM as provider:
            return ApiDesignAdapter(
                provider,
                settings.gemini_api_key.get_secret_value(),
                settings.ai_design_max_tokens,
                settings.ai_design_max_turns,
            )
        case AgentProvider.LOCAL_VLLM:
            if not settings.local_vllm_base_url:
                raise AiDesignError("LOCAL_VLLM_BASE_URL is required when AGENT_PROVIDER=LOCAL_VLLM")
            return LocalVllmAdapter(
                settings.local_vllm_base_url, settings.ai_design_max_tokens, settings.ai_design_max_turns
            )
