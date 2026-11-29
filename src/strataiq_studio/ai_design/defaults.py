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


def ensure_default_patch(job_dir: Path) -> HitlOverridePatch:
    patch_path = job_dir / HITL_PATCH_FILENAME
    patch = (
        HitlOverridePatch.model_validate_json(patch_path.read_text(encoding="utf-8"))
        if patch_path.exists()
        else HitlOverridePatch()
    )
    if patch.lighting_rig is None:
        patch = patch.model_copy(update={"lighting_rig": DEFAULT_LIGHTING_RIG})
    payload = patch.model_dump(mode="json")
    validate_against_contract("hitl_override_patch", payload)
    patch_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return patch
