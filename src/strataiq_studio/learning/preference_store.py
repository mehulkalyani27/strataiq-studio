import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from strataiq_studio.constants import PREFERENCE_EMA_ALPHA, TOP_PREFERENCES_LIMIT
from strataiq_studio.errors import PipelineError
from strataiq_studio.lineage.tracker import sha256_json
from strataiq_studio.models import HitlOverridePatch

TENANT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
PREFERENCES_FILENAME = "preferences.json"
EXPOSURE_TOLERANCE = 0.05
KELVIN_TOLERANCE = 100
ELEVATION_TOLERANCE = 2.0
NUMERIC_LIGHTING_FIELDS = ("exposure", "room_light_kelvin", "sun_elevation_deg")


class InvalidTenantError(PipelineError):
    code = "INVALID_TENANT"


class MaterialSwap(BaseModel):
    target: str
    from_preset: str
    to_preset: str


class FeedbackSummary(BaseModel):
    tenant_id: str
    material_swaps: list[MaterialSwap] = Field(default_factory=list)
    hdri_changed: bool = False
    exposure_delta: float = 0.0
    kelvin_delta: int = 0
    sun_elevation_delta: float = 0.0
    decisions: int = 0
    decisions_kept: int = 0
    acceptance_rate: float = 1.0
    diff_sha256: str = ""
    mlflow_run_id: str | None = None


def _empty_state() -> dict[str, Any]:
    return {"version": 1, "feedback_count": 0, "categorical": {}, "numeric": {}}


def _bump_categorical(state: dict[str, Any], key: str, chosen: str) -> None:
    weights: dict[str, float] = state["categorical"].setdefault(key, {})
    for choice in list(weights):
        weights[choice] = (1 - PREFERENCE_EMA_ALPHA) * weights[choice]
    weights[chosen] = weights.get(chosen, 0.0) + PREFERENCE_EMA_ALPHA


def _bump_numeric(state: dict[str, Any], key: str, value: float) -> None:
    previous = state["numeric"].get(key)
    state["numeric"][key] = (
        value if previous is None else (1 - PREFERENCE_EMA_ALPHA) * previous + PREFERENCE_EMA_ALPHA * value
    )


class PreferenceStore:
    """Tenant-partitioned preference priors. One directory per tenant; no API ever spans tenants."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def _path(self, tenant_id: str) -> Path:
        if not TENANT_ID_PATTERN.fullmatch(tenant_id):
            raise InvalidTenantError(f"invalid tenant id: {tenant_id!r}")
        return self._root / tenant_id / PREFERENCES_FILENAME

    def _load(self, tenant_id: str) -> dict[str, Any]:
        path = self._path(tenant_id)
        if not path.exists():
            return _empty_state()
        loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return loaded

    def _save(self, tenant_id: str, state: dict[str, Any]) -> None:
        path = self._path(tenant_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
        Path(tmp_name).replace(path)

    def get_tenant_priors(self, tenant_id: str) -> dict[str, Any]:
        state = self._load(tenant_id)
        materials: dict[str, list[dict[str, Any]]] = {}
        lighting: dict[str, Any] = {}
        for key, weights in state["categorical"].items():
            ranked = sorted(weights.items(), key=lambda item: item[1], reverse=True)[:TOP_PREFERENCES_LIMIT]
            entries = [{"preset_id": choice, "weight": round(weight, 3)} for choice, weight in ranked]
            kind, _, name = key.partition(":")
            if kind == "material":
                materials[name] = entries
            else:
                lighting[name] = [{"value": item["preset_id"], "weight": item["weight"]} for item in entries]
        for key, value in state["numeric"].items():
            lighting[key.partition(":")[2]] = round(value, 2)
        return {"feedback_count": state["feedback_count"], "materials": materials, "lighting": lighting}

    def record_hitl_feedback(
        self, tenant_id: str, ai_generated_patch: HitlOverridePatch, human_approved_patch: HitlOverridePatch
    ) -> FeedbackSummary:
        state = self._load(tenant_id)
        summary = FeedbackSummary(tenant_id=tenant_id)
        audit = ai_generated_patch.ai_design_audit
        summary.mlflow_run_id = audit.mlflow_run_id if audit else None

        human_by_target = {b.anchor.semantic_path: b for b in human_approved_patch.material_bindings}
        for binding in ai_generated_patch.material_bindings:
            target = binding.anchor.semantic_path or ""
            chosen = human_by_target.get(binding.anchor.semantic_path)
            final_preset = chosen.preset_id if chosen else binding.preset_id
            summary.decisions += 1
            if final_preset == binding.preset_id:
                summary.decisions_kept += 1
            else:
                summary.material_swaps.append(
                    MaterialSwap(target=target, from_preset=binding.preset_id, to_preset=final_preset)
                )
            _bump_categorical(state, f"material:{target}", final_preset)

        ai_rig, human_rig = ai_generated_patch.lighting_rig, human_approved_patch.lighting_rig
        if ai_rig and human_rig:
            summary.hdri_changed = ai_rig.hdri_preset != human_rig.hdri_preset
            summary.exposure_delta = round(human_rig.exposure - ai_rig.exposure, 4)
            summary.kelvin_delta = human_rig.room_light_kelvin - ai_rig.room_light_kelvin
            summary.sun_elevation_delta = round(human_rig.sun_elevation_deg - ai_rig.sun_elevation_deg, 4)
            summary.decisions += 4
            summary.decisions_kept += (
                int(not summary.hdri_changed)
                + int(abs(summary.exposure_delta) <= EXPOSURE_TOLERANCE)
                + int(abs(summary.kelvin_delta) <= KELVIN_TOLERANCE)
                + int(abs(summary.sun_elevation_delta) <= ELEVATION_TOLERANCE)
            )
            _bump_categorical(state, "lighting:hdri_preset", human_rig.hdri_preset)
            for field in NUMERIC_LIGHTING_FIELDS:
                _bump_numeric(state, f"lighting:{field}", float(getattr(human_rig, field)))

        if summary.decisions:
            summary.acceptance_rate = round(summary.decisions_kept / summary.decisions, 4)
        summary.diff_sha256 = sha256_json(summary.model_dump(mode="json", exclude={"diff_sha256", "mlflow_run_id"}))
        state["feedback_count"] += 1
        self._save(tenant_id, state)
        return summary
