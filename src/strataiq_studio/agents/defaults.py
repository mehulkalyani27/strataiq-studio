import json
from pathlib import Path

from strataiq_studio.constants import HITL_PATCH_FILENAME
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.models import HitlOverridePatch, LightingRig

DEFAULT_LIGHTING_RIG = LightingRig(
    hdri_preset="studio_soft",
    sun_elevation_deg=45.0,
    sun_azimuth_deg=180.0,
    room_light_kelvin=3500,
    exposure=1.0,
)


def write_patch(job_dir: Path, patch: HitlOverridePatch) -> Path:
    payload = patch.model_dump(mode="json")
    validate_against_contract("hitl_override_patch", payload)
    path = job_dir / HITL_PATCH_FILENAME
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def ensure_default_patch(job_dir: Path, patch: HitlOverridePatch | None = None) -> HitlOverridePatch:
    current = patch or HitlOverridePatch()
    if current.lighting_rig is None:
        current = current.model_copy(update={"lighting_rig": DEFAULT_LIGHTING_RIG})
    write_patch(job_dir, current)
    return current
