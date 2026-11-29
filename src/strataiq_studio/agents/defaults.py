import json
from pathlib import Path

from strataiq_studio.constants import HITL_PATCH_FILENAME
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.storage.atomic import atomic_write_text


def write_patch(job_dir: Path, patch: HitlOverridePatch) -> Path:
    payload = patch.model_dump(mode="json")
    validate_against_contract("hitl_override_patch", payload)
    path = job_dir / HITL_PATCH_FILENAME
    atomic_write_text(path, json.dumps(payload, indent=2))
    return path
