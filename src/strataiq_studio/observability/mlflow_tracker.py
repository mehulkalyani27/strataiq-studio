import logging
import os
from pathlib import Path
from typing import Any, Protocol

import httpx

from strataiq_studio.agents.models import AgentStepRecord
from strataiq_studio.errors import PipelineExecutionError

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

logger = logging.getLogger(__name__)
HEALTH_TIMEOUT_SECS = 2.0
ARTIFACT_PATH = "strataiq"
STAGE = "mlflow"


class RunTracker(Protocol):
    def start_run(self, tags: dict[str, str]) -> tuple[str, str]: ...

    def log_persona(self, parent_run_id: str, step: AgentStepRecord, critic_score: float | None) -> None: ...

    def finish_run(self, run_id: str, metrics: dict[str, float], artifacts: list[Path]) -> None: ...

    def log_human_feedback(self, run_id: str, metrics: dict[str, float]) -> None: ...


class MlflowRunTracker:
    """Tracking is part of the audit trail, so every MLflow problem is raised with the tracking URI attached."""

    def __init__(self, tracking_uri: str, experiment_name: str, artifact_root: str | None = None) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._artifact_root = artifact_root
        self._client: Any = None
        self._experiment_id: str | None = None

    def _fail(self, message: str, cause: Exception | None = None) -> PipelineExecutionError:
        error = PipelineExecutionError(STAGE, f"{message} (MLFLOW_TRACKING_URI={self._tracking_uri})")
        if cause is not None:
            error.__cause__ = cause
        return error

    def _check_server(self) -> None:
        if not self._tracking_uri.startswith(("http://", "https://")):
            return
        try:
            response = httpx.get(f"{self._tracking_uri.rstrip('/')}/health", timeout=HEALTH_TIMEOUT_SECS)
        except httpx.HTTPError as error:
            raise self._fail(f"MLflow is unreachable: {error}", error) from error
        if response.status_code != httpx.codes.OK:
            raise self._fail(f"MLflow health check returned HTTP {response.status_code}")

    def _connect(self) -> tuple[Any, str]:
        if self._client is not None and self._experiment_id is not None:
            return self._client, self._experiment_id
        self._check_server()
        try:
            from mlflow.tracking import MlflowClient  # noqa: PLC0415

            client = MlflowClient(tracking_uri=self._tracking_uri)
            experiment = client.get_experiment_by_name(self._experiment_name)
            experiment_id = (
                experiment.experiment_id
                if experiment
                else client.create_experiment(self._experiment_name, artifact_location=self._artifact_root)
            )
        except Exception as error:
            raise self._fail(f"MLflow client setup failed: {error}", error) from error
        self._client, self._experiment_id = client, str(experiment_id)
        return self._client, self._experiment_id

    def _call(self, event: str, action: Any) -> Any:  # noqa: ANN401
        client, experiment_id = self._connect()
        try:
            return action(client, experiment_id)
        except Exception as error:
            raise self._fail(f"MLflow call '{event}' failed: {error}", error) from error

    def start_run(self, tags: dict[str, str]) -> tuple[str, str]:
        def action(client: Any, experiment_id: str) -> tuple[str, str]:  # noqa: ANN401
            run = client.create_run(experiment_id, tags={"mlflow.runName": "art-director", **tags})
            return str(run.info.run_id), experiment_id

        result: tuple[str, str] = self._call("start_run", action)
        return result

    def log_persona(self, parent_run_id: str, step: AgentStepRecord, critic_score: float | None) -> None:
        def action(client: Any, experiment_id: str) -> None:  # noqa: ANN401
            child = client.create_run(
                experiment_id,
                tags={
                    "mlflow.parentRunId": parent_run_id,
                    "mlflow.runName": step.lineage_step_id,
                    "persona_id": step.persona_id,
                },
            ).info.run_id
            client.log_param(child, "provider", step.provider)
            client.log_param(child, "model_id", step.model_id)
            client.log_metric(child, "duration_ms", step.duration_ms)
            client.log_metric(child, "ast_valid", float(step.ast_valid))
            client.log_metric(child, "guardrail_rejections", len(step.guardrail_rejections))
            if critic_score is not None:
                client.log_metric(child, "critic_score", critic_score)
            client.set_terminated(child, "FINISHED" if step.success else "FAILED")

        self._call("log_persona", action)

    def finish_run(self, run_id: str, metrics: dict[str, float], artifacts: list[Path]) -> None:
        def action(client: Any, _experiment_id: str) -> None:  # noqa: ANN401
            for name, value in metrics.items():
                client.log_metric(run_id, name, value)
            for artifact in artifacts:
                if artifact.is_dir():
                    client.log_artifacts(run_id, str(artifact), f"{ARTIFACT_PATH}/{artifact.name}")
                elif artifact.exists():
                    client.log_artifact(run_id, str(artifact), ARTIFACT_PATH)
            client.set_terminated(run_id, "FINISHED")

        self._call("finish_run", action)

    def log_human_feedback(self, run_id: str, metrics: dict[str, float]) -> None:
        def action(client: Any, _experiment_id: str) -> None:  # noqa: ANN401
            for name, value in metrics.items():
                client.log_metric(run_id, name, value)

        self._call("human_feedback", action)
