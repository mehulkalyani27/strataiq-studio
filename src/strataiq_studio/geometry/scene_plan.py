import json
from pathlib import Path
from typing import Any

from strataiq_studio.code_mode import catalog
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.geometry.viewer_config import AmbientMood, ViewerExperienceConfig
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.storage.atomic import atomic_write_text

SCENE_PLAN_FILENAME = "scene_plan.json"


def build_scene_plan(
    geometry: GeometryPlan, patch: HitlOverridePatch, viewer: ViewerExperienceConfig, mood: AmbientMood | None
) -> dict[str, Any]:
    config = viewer.model_copy(update={"ambient_mood": mood}) if mood is not None else viewer
    materials = {
        binding.anchor.semantic_path: {
            "surface_class": binding.surface_class,
            "preset_id": binding.preset_id,
            "pbr": catalog.PBR_BY_PRESET[binding.preset_id].__dict__
            if binding.preset_id in catalog.PBR_BY_PRESET
            else None,
        }
        for binding in patch.material_bindings
    }
    return {
        "geometry": geometry.model_dump(mode="json"),
        "materials": materials,
        "viewer_experience_config": config.model_dump(mode="json"),
    }


def write_scene_plan(job_dir: Path, plan: dict[str, Any]) -> Path:
    path = job_dir / SCENE_PLAN_FILENAME
    atomic_write_text(path, json.dumps(plan, indent=2))
    return path


def read_scene_plan(job_dir: Path) -> dict[str, Any]:
    return json.loads((job_dir / SCENE_PLAN_FILENAME).read_text(encoding="utf-8"))  # type: ignore[no-any-return]
