import hashlib
import json
from pathlib import Path
from typing import Any

from strataiq_studio.agents.models import AgentStepRecord
from strataiq_studio.constants import LINEAGE_FILENAME, LINEAGE_VERSION
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.storage.atomic import atomic_write_text

VOLATILE_STEP_FIELDS = frozenset({"duration_ms", "prompt_tokens", "completion_tokens"})
LINEAGE_ID_LENGTH = 16


def canonical_json(value: Any) -> str:  # noqa: ANN401
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:  # noqa: ANN401
    return sha256_text(canonical_json(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patch_design_sha256(patch: HitlOverridePatch) -> str:
    """Hash of the design content only; the audit block (which embeds lineage ids) is excluded."""
    return sha256_json(patch.model_copy(update={"ai_design_audit": None}).model_dump(mode="json"))


class LineageGraphBuilder:
    def __init__(self, job_id: str, tenant_id: str, project_id: str) -> None:
        self._job_id = job_id
        self._tenant_id = tenant_id
        self._project_id = project_id
        self._inputs: dict[str, str] = {}
        self._steps: list[dict[str, Any]] = []
        self._recalled_episode_ids: list[str] = []
        self._applied_rule_ids: list[str] = []

    def set_inputs(
        self, source_drawing_sha256: str, canonical_floorplan_sha256: str, policy_snapshot_sha256: str
    ) -> None:
        self._inputs = {
            "source_drawing_sha256": source_drawing_sha256,
            "canonical_floorplan_sha256": canonical_floorplan_sha256,
            "policy_snapshot_sha256": policy_snapshot_sha256,
        }

    def set_quantity_takeoff(self, rule_table_id: str, version: str, sha256: str) -> None:
        self._inputs |= {
            "qto_rule_table_id": rule_table_id,
            "qto_rule_table_version": version,
            "qto_rule_table_sha256": sha256,
        }

    def set_memory(self, recalled_episode_ids: list[str], applied_procedural_rule_ids: list[str]) -> None:
        self._recalled_episode_ids = sorted(recalled_episode_ids)
        self._applied_rule_ids = sorted(applied_procedural_rule_ids)

    def add_step(self, record: AgentStepRecord) -> None:
        self._steps.append(
            {
                "persona_id": record.persona_id,
                "lineage_step_id": record.lineage_step_id,
                "kind": record.kind,
                "provider": record.provider,
                "model_id": record.model_id,
                "code_script_sha256": record.code_script_sha256,
                "code_script_text": record.code_script_text,
                "sdk_calls_count": record.sdk_calls_count,
                "guardrail_rejections": [item.model_dump(mode="json") for item in record.guardrail_rejections],
                "procedural_rule_ids": record.procedural_rule_ids,
                "duration_ms": record.duration_ms,
            }
        )

    def build(self, hitl_override_patch_sha256: str, compiled_glb_sha256: str | None = None) -> dict[str, Any]:
        stable_steps = [{k: v for k, v in step.items() if k not in VOLATILE_STEP_FIELDS} for step in self._steps]
        base = {
            "lineage_version": LINEAGE_VERSION,
            "job_id": self._job_id,
            "tenant_id": self._tenant_id,
            "project_id": self._project_id,
            "inputs": self._inputs,
            "recalled_episode_ids": self._recalled_episode_ids,
            "applied_procedural_rule_ids": self._applied_rule_ids,
            "agent_steps": stable_steps,
            "outputs": {"hitl_override_patch_sha256": hitl_override_patch_sha256},
        }
        lineage_id = (
            "lin_"
            + sha256_json(
                {
                    "job_id": self._job_id,
                    "inputs": self._inputs,
                    "scripts": [step["code_script_sha256"] for step in self._steps],
                }
            )[:LINEAGE_ID_LENGTH]
        )
        return {
            "lineage_id": lineage_id,
            "lineage_sha256": sha256_json(base),
            **{k: v for k, v in base.items() if k != "outputs"},
            "agent_steps": self._steps,
            "outputs": {
                "hitl_override_patch_sha256": hitl_override_patch_sha256,
                "compiled_glb_sha256": compiled_glb_sha256,
            },
            "human_signoff": {"approved": False, "operator_id": None, "human_override_diff_sha256": None},
        }


def write_lineage(job_dir: Path, document: dict[str, Any]) -> Path:
    path = job_dir / LINEAGE_FILENAME
    atomic_write_text(path, json.dumps(document, indent=2, sort_keys=True))
    return path


def read_lineage(job_dir: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((job_dir / LINEAGE_FILENAME).read_text(encoding="utf-8"))
    return loaded


def record_compiled_glb(job_dir: Path, compiled_glb_sha256: str) -> None:
    document = read_lineage(job_dir)
    document["outputs"]["compiled_glb_sha256"] = compiled_glb_sha256
    write_lineage(job_dir, document)


def record_human_signoff(job_dir: Path, operator_id: str, human_override_diff_sha256: str | None) -> None:
    document = read_lineage(job_dir)
    document["human_signoff"] = {
        "approved": True,
        "operator_id": operator_id,
        "human_override_diff_sha256": human_override_diff_sha256,
    }
    write_lineage(job_dir, document)
