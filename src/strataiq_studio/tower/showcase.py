from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strataiq_studio.constants import DRAWING_SPEC_FILENAME
from strataiq_studio.geometry.blender_bake import bake_with_blender
from strataiq_studio.geometry.compiler import compile_scene
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.geometry.scene_plan import build_scene_plan, read_scene_plan, write_scene_plan
from strataiq_studio.geometry.viewer_config import ViewerExperienceConfig
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.tower.building_manifest import unit_code
from strataiq_studio.tower.models import FloorIngestJob
from strataiq_studio.webview.exporter import (
    SCENE_GLB_FILENAME,
    WALKABLE_HTML_FILENAME,
    FloorEntry,
    export_walkable_showcase,
    floors_for_range,
)

MIN_WALL_HEIGHT_M = 2.2
MAX_WALL_HEIGHT_M = 5.0


@dataclass(frozen=True)
class ShowcaseResult:
    assets: dict[str, str]
    bake_status: str
    viewer_config_source: str
    files: list[Path]
    triangle_count: int
    warnings: list[str]


def _unit_codes(spec: DrawingSpec, job: FloorIngestJob, floors: list[FloorEntry]) -> dict[str, dict[str, str]]:
    numbers = {f.id: job.floor_start + index for index, f in enumerate(floors)}
    return {
        unit.id: {f.id: unit_code(job.unit_prefix, numbers[f.id], index) for f in floors}
        for index, unit in enumerate(spec.units_detected, start=1)
    }


def build_showcase(
    job: FloorIngestJob, spec: DrawingSpec, patch: HitlOverridePatch, job_dir: Path, ceiling_height_m: float
) -> ShowcaseResult:
    """Stage 2 geometry + bake and Stage 3 export from the drawing spec and the approved design patch."""
    scene_plan = read_scene_plan(job_dir)
    if scene_plan is None:
        geometry = GeometryPlan(wall_height_m=min(MAX_WALL_HEIGHT_M, max(MIN_WALL_HEIGHT_M, ceiling_height_m)))
        scene_plan = build_scene_plan(spec, geometry, patch, None, None)
        write_scene_plan(job_dir, scene_plan)
    geometry = GeometryPlan.model_validate(scene_plan["geometry"])
    config = ViewerExperienceConfig.model_validate(scene_plan["viewer_experience_config"])
    scene = compile_scene(spec, geometry, patch)
    bake_status = scene.bake_mode
    baked = bake_with_blender(scene.glb)
    if baked is not None:
        scene.glb, bake_status = baked, "CYCLES"
    floors = floors_for_range(job.floor_start, job.floor_end, job.default_floor_height_m)
    out_dir = job_dir / "showcase"
    paths = export_walkable_showcase(out_dir, spec, scene, config, patch, floors, _unit_codes(spec, job, floors))
    assets: dict[str, Any] = {
        "scene_glb": SCENE_GLB_FILENAME,
        "walkable_html": WALKABLE_HTML_FILENAME,
        "drawing_spec_md": DRAWING_SPEC_FILENAME,
    }
    return ShowcaseResult(
        assets=assets,
        bake_status=bake_status,
        viewer_config_source=str(scene_plan.get("viewer_config_source", "")),
        files=[paths["scene_glb"], paths["walkable_html"]],
        triangle_count=scene.triangle_count,
        warnings=scene.warnings,
    )
