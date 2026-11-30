from dataclasses import dataclass
from pathlib import Path

from strataiq_studio.constants import DRAWING_SPEC_FILENAME
from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.geometry.compiler import CompiledScene, compile_scene
from strataiq_studio.geometry.lighting import LightingSpec, resolve_lighting
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.geometry.scene_plan import read_scene_plan
from strataiq_studio.geometry.viewer_config import ViewerExperienceConfig
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.tower.building_manifest import DEFAULT_UNIT_PREFIX, unit_code
from strataiq_studio.webview.exporter import SCENE_GLB_FILENAME, WALKABLE_HTML_FILENAME, export_walkable_showcase

BAKE_STATUS = "REALTIME"


@dataclass(frozen=True)
class ShowcaseResult:
    assets: dict[str, str | None]
    bake_status: str
    lighting: LightingSpec
    scene: CompiledScene
    files: list[Path]


def unit_codes(spec: DrawingSpec) -> dict[str, dict[str, str]]:
    """`{unit id: {storey id: code}}`, numbered per floor exactly like the backend's inventory rows."""
    codes: dict[str, dict[str, str]] = {}
    for storey in spec.walkable_storeys():
        on_floor = [u for u in spec.units_detected if u.storey_id == storey.id]
        for index, unit in enumerate(on_floor, start=1):
            codes[unit.id] = {storey.id: unit_code(DEFAULT_UNIT_PREFIX, storey.floor_number or 1, index)}
    return codes


def build_showcase(spec: DrawingSpec, patch: HitlOverridePatch, job_dir: Path) -> ShowcaseResult:
    """Stage 2 geometry and resolved lighting, then the Stage 3 export, from the drawing spec and the design patch."""
    scene_plan = read_scene_plan(job_dir)
    geometry = GeometryPlan.model_validate(scene_plan["geometry"])
    config = ViewerExperienceConfig.model_validate(scene_plan["viewer_experience_config"])
    scene = compile_scene(spec, geometry, patch)
    if patch.lighting_rig is None:
        raise PipelineExecutionError("lighting", "the design patch has no lighting rig")
    lighting = resolve_lighting(
        patch.lighting_rig, config.ambient_mood, spec, (scene.bounds_min, scene.bounds_max), geometry.wall_height_m
    )
    paths = export_walkable_showcase(job_dir / "showcase", spec, scene, config, patch, lighting, unit_codes(spec))
    return ShowcaseResult(
        assets={
            "scene_glb": SCENE_GLB_FILENAME,
            "walkable_html": WALKABLE_HTML_FILENAME,
            "drawing_spec_md": DRAWING_SPEC_FILENAME,
        },
        bake_status=BAKE_STATUS,
        lighting=lighting,
        scene=scene,
        files=[paths["scene_glb"], paths["walkable_html"]],
    )
