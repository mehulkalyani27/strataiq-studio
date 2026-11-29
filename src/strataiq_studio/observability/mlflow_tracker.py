import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from strataiq_studio.agents.models import AgentStepRecord
from strataiq_studio.constants import MLFLOW_FALLBACK_FILENAME

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

logger = logging.getLogger(__name__)
HEALTH_TIMEOUT_SECS = 2.0
ARTIFACT_PATH = "strataiq"


class RunTracker(Protocol):
    def start_run(self, tags: dict[str, str]) -> tuple[str | None, str | None]: ...

    def log_persona(self, parent_run_id: str | None, step: AgentStepRecord, critic_score: float | None) -> None: ...

    def finish_run(self, run_id: str | None, metrics: dict[str, float], artifacts: list[Path]) -> None: ...

    def log_human_feedback(self, run_id: str, metrics: dict[str, float]) -> None: ...


class MlflowRunTracker:
    """Telemetry must never fail baking: any MLflow problem degrades to a local JSONL log."""

    def __init__(self, tracking_uri: str, experiment_name: str, fallback_dir: Path) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._fallback_path = fallback_dir / MLFLOW_FALLBACK_FILENAME
        self._client: Any = None
        self._available: bool | None = None
        self._experiment_id: str | None = None

    def _log_fallback(self, event: str, payload: dict[str, Any]) -> None:
        try:
            self._fallback_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"ts": datetime.now(UTC).isoformat(), "event": event, **payload}
            with self._fallback_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        except OSError:
            logger.warning("could not write the MLflow fallback log")

    def _server_reachable(self) -> bool:
        if not self._tracking_uri.startswith(("http://", "https://")):
            return True
        try:
            return httpx.get(f"{self._tracking_uri.rstrip('/')}/health", timeout=HEALTH_TIMEOUT_SECS).status_code == 200  # noqa: PLR2004
        except httpx.HTTPError:
            return False

    def _get_client(self) -> Any:  # noqa: ANN401
        if self._available is False:
            return None
        if self._client is not None:
            return self._client
        if not self._server_reachable():
            logger.warning("MLflow at %s is unreachable; logging locally", self._tracking_uri)
            self._available = False
            return None
        try:
            from mlflow.tracking import MlflowClient  # noqa: PLC0415

            client = MlflowClient(tracking_uri=self._tracking_uri)
            experiment = client.get_experiment_by_name(self._experiment_name)
            self._experiment_id = (
                experiment.experiment_id if experiment else client.create_experiment(self._experiment_name)
            )
        except Exception as error:  # noqa: BLE001
            logger.warning("MLflow client setup failed (%s); logging locally", error)
            self._available = False
            return None
        self._client, self._available = client, True
        return client

    def _guarded(self, event: str, payload: dict[str, Any], action: Any) -> Any:  # noqa: ANN401
        client = self._get_client()
        if client is None:
            self._log_fallback(event, payload)
            return None
        try:
            return action(client)
        except Exception as error:  # noqa: BLE001
            logger.warning("MLflow call %s failed (%s); logging locally", event, error)
            self._available = False
            self._log_fallback(event, payload)
            return None

    def start_run(self, tags: dict[str, str]) -> tuple[str | None, str | None]:
        def action(client: Any) -> tuple[str, str | None]:  # noqa: ANN401
            run = client.create_run(self._experiment_id, tags={"mlflow.runName": "art-director", **tags})
            return run.info.run_id, self._experiment_id

        result = self._guarded("start_run", {"tags": tags}, action)
        return result if result else (None, None)

    def log_persona(self, parent_run_id: str | None, step: AgentStepRecord, critic_score: float | None) -> None:
        payload = {"step": step.lineage_step_id, "persona": step.persona_id, "parent": parent_run_id}

        def action(client: Any) -> None:  # noqa: ANN401
            if parent_run_id is None:
                raise RuntimeError("no parent run")
            child = client.create_run(
                self._experiment_id,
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

        self._guarded("log_persona", {**payload, "duration_ms": step.duration_ms}, action)

    def finish_run(self, run_id: str | None, metrics: dict[str, float], artifacts: list[Path]) -> None:
        def action(client: Any) -> None:  # noqa: ANN401
            if run_id is None:
                raise RuntimeError("no run to finish")
            for name, value in metrics.items():
                client.log_metric(run_id, name, value)
            for artifact in artifacts:
                if artifact.is_dir():
                    client.log_artifacts(run_id, str(artifact), f"{ARTIFACT_PATH}/{artifact.name}")
                elif artifact.exists():
                    client.log_artifact(run_id, str(artifact), ARTIFACT_PATH)
            client.set_terminated(run_id, "FINISHED")

        self._guarded("finish_run", {"run_id": run_id, "metrics": metrics}, action)

    def log_human_feedback(self, run_id: str, metrics: dict[str, float]) -> None:
        def action(client: Any) -> None:  # noqa: ANN401
            for name, value in metrics.items():
                client.log_metric(run_id, name, value)

        self._guarded("human_feedback", {"run_id": run_id, "metrics": metrics}, action)
