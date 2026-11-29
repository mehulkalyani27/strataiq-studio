import json
from pathlib import Path
from typing import Any

from strataiq_studio.code_mode import catalog
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.geometry.viewer_config import (
    AmbientMood,
    TourStopConfig,
    UnitHotspot,
    ViewerExperienceConfig,
    Welcome,
    plain_text,
)
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.models import HitlOverridePatch

SCENE_PLAN_FILENAME = "scene_plan.json"
MAX_FALLBACK_STOPS = 6
HOTSPOT_ACCENT = "#9c7a3a"
KELVIN_WARM_MAX = 3600
KELVIN_COOL_MIN = 5600
GOLDEN_SUN_MAX_DEG = 20.0


def mood_for_patch(patch: HitlOverridePatch) -> AmbientMood:
    rig = patch.lighting_rig
    if rig is None:
        return AmbientMood.NEUTRAL
    if rig.sun_elevation_deg <= GOLDEN_SUN_MAX_DEG or rig.hdri_preset == "golden_hour":
        return AmbientMood.GOLDEN_HOUR
    if rig.room_light_kelvin <= KELVIN_WARM_MAX:
        return AmbientMood.WARM
    if rig.room_light_kelvin >= KELVIN_COOL_MIN:
        return AmbientMood.COOL
    return AmbientMood.NEUTRAL


def default_viewer_config(spec: DrawingSpec, mood: AmbientMood) -> ViewerExperienceConfig:
    named = [room for room in spec.rooms if catalog.room_type_of(room.name) in catalog.FURNISHABLE_ROOM_TYPES]
    stops = [
        TourStopConfig(
            id=f"stop-{room.id}",
            label=plain_text(room.name.title(), 60),
            narration=f"{room.area_sqm:.1f} m²",
            room_id=room.id,
        )
        for room in (named or spec.rooms)[:MAX_FALLBACK_STOPS]
    ]
    hotspots = [
        UnitHotspot(
            local_id=unit.id,
            title=plain_text(unit.name.title(), 60),
            blurb=f"{unit.area_sqm:.1f} m² carpet area",
            accent_hex=HOTSPOT_ACCENT,
        )
        for unit in spec.units_detected
    ]
    return ViewerExperienceConfig(
        welcome=Welcome(title="Welcome", subtitle="Walk the space", body="Click the floor to walk, or use the tour."),
        ambient_mood=mood,
        tour_stops=stops,
        unit_hotspots=hotspots,
        room_labels={room.id: plain_text(room.name.title(), 40) for room in spec.rooms},
    )


def build_scene_plan(
    spec: DrawingSpec,
    geometry: GeometryPlan,
    patch: HitlOverridePatch,
    viewer: ViewerExperienceConfig | None,
    mood: AmbientMood | None,
) -> dict[str, Any]:
    resolved_mood = mood or mood_for_patch(patch)
    config = viewer or default_viewer_config(spec, resolved_mood)
    config = config.model_copy(update={"ambient_mood": resolved_mood})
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
        "viewer_config_source": "ai" if viewer is not None else "deterministic_fallback",
    }


def write_scene_plan(job_dir: Path, plan: dict[str, Any]) -> Path:
    path = job_dir / SCENE_PLAN_FILENAME
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return path


def read_scene_plan(job_dir: Path) -> dict[str, Any] | None:
    path = job_dir / SCENE_PLAN_FILENAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
