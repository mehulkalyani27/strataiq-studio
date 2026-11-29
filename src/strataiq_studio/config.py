from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from strataiq_studio.models import AgentProvider, RetentionMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True, populate_by_name=True)

    redis_url: str = "redis://localhost:6379"
    queue_name: str = Field(default="strataiq:studio:jobs", validation_alias="STRATAIQ_STUDIO_QUEUE")
    work_dir: Path = Field(default=Path(".work"), validation_alias="STRATAIQ_STUDIO_WORK_DIR")
    s3_endpoint: str = "http://localhost:9000"
    s3_bucket: str = Field(default="strataiq", min_length=1)
    s3_access_key: str = ""
    s3_secret_key: str = ""
    backend_callback_url: str = "http://localhost:8080/api/v1/jobs"
    sandbox_memory_mb: int = Field(default=4096, gt=0)
    sandbox_timeout_secs: int = Field(default=600, gt=0)
    source_retention_mode: RetentionMode = RetentionMode.EPHEMERAL_AUTO_PURGE
    agent_provider: AgentProvider = AgentProvider.DISABLED
    gemini_cli_bin: str = "gemini"
    gemini_api_key: SecretStr = SecretStr("")
    local_vllm_base_url: str = ""
    ai_design_timeout_sec: int = Field(default=120, gt=0)
    ai_design_max_turns: int = Field(default=12, gt=0)
    ai_design_max_tokens: int = Field(default=8192, gt=0)
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "strataiq-studio-art-director"
    self_learning_enabled: bool = True
    preference_store_dir: Path = Field(default=Path(".work/preferences"))
