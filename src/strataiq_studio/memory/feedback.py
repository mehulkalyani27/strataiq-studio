import logging
from pathlib import Path

from pydantic import BaseModel

from strataiq_studio.config import Settings
from strataiq_studio.lineage.tracker import record_human_signoff
from strataiq_studio.memory.engine import FeedbackOutcome, MemoryEngine
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.observability.mlflow_tracker import MlflowRunTracker
from strataiq_studio.storage.local_store import LocalArtifactStore

logger = logging.getLogger(__name__)
LINEAGE_FILENAME = "lineage.json"


class HitlFeedbackMessage(BaseModel):
    tenant_id: str
    ai_generated_patch: HitlOverridePatch
    human_approved_patch: HitlOverridePatch
    project_id: str | None = None
    job_id: str | None = None
    bundle_version: str | None = None
    approved: bool = True
    operator_id: str | None = None
    job_dir: Path | None = None


def memory_engine_for(settings: Settings) -> MemoryEngine:
    return MemoryEngine(LocalArtifactStore(settings.local_storage_root).root / "memory")


def process_feedback(message: HitlFeedbackMessage, settings: Settings) -> FeedbackOutcome | None:
    """Human edits update episodic and procedural memory, MLflow metrics and the lineage sign-off."""
    if not settings.self_learning_enabled:
        return None
    outcome = memory_engine_for(settings).record_hitl_feedback(
        message.tenant_id,
        message.ai_generated_patch,
        message.human_approved_patch,
        approved=message.approved,
        operator_id=message.operator_id,
        project_id=message.project_id,
        job_id=message.job_id,
    )
    if outcome.mlflow_run_id:
        MlflowRunTracker(
            settings.mlflow_tracking_uri, settings.mlflow_experiment_name, settings.mlflow_artifact_root
        ).log_human_feedback(
            outcome.mlflow_run_id,
            {"human_acceptance_rate": outcome.acceptance_rate, "human_override_rate": outcome.override_rate},
        )
    lineage_dir = _lineage_dir(message, settings)
    if lineage_dir and message.operator_id and message.approved and (lineage_dir / LINEAGE_FILENAME).exists():
        record_human_signoff(lineage_dir, message.operator_id, outcome.feedback.diff_sha256)
    return outcome


def _lineage_dir(message: HitlFeedbackMessage, settings: Settings) -> Path | None:
    if message.project_id and message.bundle_version:
        store = LocalArtifactStore(settings.local_storage_root)
        return store.bundle_dir(message.tenant_id, message.project_id, message.bundle_version)
    return message.job_dir
