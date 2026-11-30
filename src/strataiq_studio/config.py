from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from strataiq_studio.models import AgentProvider


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True, populate_by_name=True)

    redis_url: str = "redis://localhost:6379"
    queue_name: str = Field(default="strataiq:studio:jobs", validation_alias="STRATAIQ_STUDIO_QUEUE")
    local_storage_root: Path = Field(default=Path("/tmp/strataiq-storage"), validation_alias="LOCAL_STORAGE_ROOT")  # noqa: S108
    agent_provider: AgentProvider = AgentProvider.DISABLED
    claude_cli_bin: str = "claude"
    claude_model: str | None = None
    local_vllm_base_url: str = ""
    ai_design_timeout_sec: int = Field(default=120, gt=0)
    ai_design_max_turns: int = Field(default=12, gt=0)
    ai_design_max_tokens: int = Field(default=8192, gt=0)
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "strataiq-studio-art-director"
    mlflow_artifact_root: str | None = None
    self_learning_enabled: bool = True
    memory_llm_enrichment: bool = False
    backend_api_url: str = "http://localhost:8080"
    internal_api_token: SecretStr = SecretStr("change-me")
