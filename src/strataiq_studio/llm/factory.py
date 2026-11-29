from pathlib import Path

from strataiq_studio.config import Settings
from strataiq_studio.errors import AiDesignError
from strataiq_studio.llm.api_provider import ApiProvider
from strataiq_studio.llm.base import LlmRuntimeProvider
from strataiq_studio.llm.gemini_cli_provider import GeminiCliProvider
from strataiq_studio.llm.local_vllm_provider import LocalVllmProvider
from strataiq_studio.models import AgentProvider


def get_llm_provider(settings: Settings, working_dir: Path | None = None) -> LlmRuntimeProvider | None:
    match settings.agent_provider:
        case AgentProvider.DISABLED:
            return None
        case AgentProvider.GEMINI_CLI:
            return GeminiCliProvider(settings.gemini_cli_bin, settings.ai_design_timeout_sec, working_dir)
        case AgentProvider.API_GEMINI | AgentProvider.API_LITELLM as provider:
            return ApiProvider(provider, settings.gemini_api_key.get_secret_value(), settings.ai_design_max_tokens)
        case AgentProvider.LOCAL_VLLM:
            if not settings.local_vllm_base_url:
                raise AiDesignError("LOCAL_VLLM_BASE_URL is required when AGENT_PROVIDER=LOCAL_VLLM")
            return LocalVllmProvider(settings.local_vllm_base_url, settings.ai_design_max_tokens)
