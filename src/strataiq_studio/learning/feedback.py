from pathlib import Path

from pydantic import BaseModel

from strataiq_studio.config import Settings
from strataiq_studio.learning.preference_store import FeedbackSummary, PreferenceStore
from strataiq_studio.lineage.tracker import record_human_signoff
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.observability.mlflow_tracker import MlflowRunTracker


class HitlFeedbackMessage(BaseModel):
    tenant_id: str
    ai_generated_patch: HitlOverridePatch
    human_approved_patch: HitlOverridePatch
    operator_id: str | None = None
    job_dir: Path | None = None


def process_feedback(message: HitlFeedbackMessage, settings: Settings) -> FeedbackSummary | None:
    if not settings.self_learning_enabled:
        return None
    summary = PreferenceStore(settings.preference_store_dir).record_hitl_feedback(
        message.tenant_id, message.ai_generated_patch, message.human_approved_patch
    )
    if summary.mlflow_run_id:
        MlflowRunTracker(
            settings.mlflow_tracking_uri, settings.mlflow_experiment_name, settings.preference_store_dir
        ).log_human_acceptance(summary.mlflow_run_id, summary.acceptance_rate)
    if message.job_dir and message.operator_id and (message.job_dir / "lineage.json").exists():
        record_human_signoff(message.job_dir, message.operator_id, summary.diff_sha256)
    return summary
