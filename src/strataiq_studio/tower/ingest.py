from pathlib import Path
from typing import Any

from strataiq_studio.agents.models import DesignJobContext
from strataiq_studio.agents.orchestrator import DesignOrchestrator
from strataiq_studio.config import Settings
from strataiq_studio.constants import (
    DRAWING_SPEC_FILENAME,
    FLOORPLAN_FILENAME,
    HITL_PATCH_FILENAME,
    LINEAGE_FILENAME,
    QTO_FILENAME,
)
from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.geometry.scene_plan import SCENE_PLAN_FILENAME
from strataiq_studio.ingestion.datum import split_walls_at_doors
from strataiq_studio.ingestion.extract import SpecArtifacts, extract_drawing_spec
from strataiq_studio.ingestion.spec_models import DrawingSpec, SpecStorey
from strataiq_studio.lineage.tracker import sha256_json
from strataiq_studio.llm.base import LlmRuntimeProvider
from strataiq_studio.llm.factory import get_llm_provider
from strataiq_studio.memory.feedback import memory_engine_for
from strataiq_studio.models import Bounds, HitlOverridePatch, Level, Spawn, Vec3, WallCollider
from strataiq_studio.observability.mlflow_tracker import MlflowRunTracker
from strataiq_studio.storage.local_store import LocalArtifactStore
from strataiq_studio.tower.models import (
    BakeState,
    BuildingIngestJob,
    DerivedBuilding,
    DerivedStorey,
    TemplateCompletion,
    TemplateLevel,
    TemplateManifest,
    UnitShellSummary,
)
from strataiq_studio.tower.playable import build_playable
from strataiq_studio.tower.showcase import ShowcaseResult, build_showcase

MANIFEST_FILENAME = "template_manifest.json"
DESIGN_BRIEF = "Warm, modern, family-friendly residence"
PROVENANCE_FIELDS = frozenset({"persona_id", "lineage_step_id"})
BUNDLE_FILES = (
    FLOORPLAN_FILENAME,
    HITL_PATCH_FILENAME,
    LINEAGE_FILENAME,
    SCENE_PLAN_FILENAME,
    DRAWING_SPEC_FILENAME,
    QTO_FILENAME,
)


def _strip_provenance(value: Any) -> Any:  # noqa: ANN401
    if isinstance(value, dict):
        return {k: _strip_provenance(v) for k, v in value.items() if k not in PROVENANCE_FIELDS}
    if isinstance(value, list):
        return [_strip_provenance(item) for item in value]
    return value


def render_patch_payload(patch: HitlOverridePatch) -> Any:  # noqa: ANN401
    """The visual content of a patch: no audit block and no provenance, so only real look changes trigger a re-bake."""
    return _strip_provenance(patch.model_copy(update={"ai_design_audit": None}).model_dump(mode="json"))


def template_version(template_id: str) -> str:
    return f"tpl_{template_id}"


def _brief(spec: DrawingSpec) -> str:
    storeys = len(spec.walkable_storeys())
    return (
        f"{DESIGN_BRIEF}. Building: {spec.spatial.building.name}, {storeys} walkable storey(s), {spec.source.format}."
    )


async def _design(
    job: BuildingIngestJob, settings: Settings, artifacts: SpecArtifacts, job_dir: Path, llm: LlmRuntimeProvider | None
) -> HitlOverridePatch:
    provider = llm if llm is not None else get_llm_provider(settings)
    if provider is None:
        raise PipelineExecutionError(
            "design", "AGENT_PROVIDER is DISABLED; the design stage needs CLAUDE_CLI (or LOCAL_VLLM once implemented)"
        )
    spec = artifacts.spec
    ctx = DesignJobContext(
        job_id=job.job_id,
        tenant_id=job.tenant_id,
        project_id=job.tower_id,
        job_dir=job_dir,
        brief=_brief(spec),
        source_drawing_sha256=spec.source.sha256,
        policy_snapshot={
            "agent_provider": provider.provider.value,
            "template_id": job.template_id,
            "source_format": spec.source.format,
            "schema_version": spec.source.schema_version,
        },
    )
    orchestrator = DesignOrchestrator(
        provider,
        tracker=MlflowRunTracker(
            settings.mlflow_tracking_uri, settings.mlflow_experiment_name, settings.mlflow_artifact_root
        ),
        memory=memory_engine_for(settings),
        self_learning_enabled=settings.self_learning_enabled,
    )
    await orchestrator.run(ctx)
    return HitlOverridePatch.model_validate_json((job_dir / HITL_PATCH_FILENAME).read_text(encoding="utf-8"))


def _bounds(level: Level, height: float) -> Bounds:
    xs = [p[0] for w in level.walls for p in (w.start, w.end)] + [p[0] for r in level.rooms for p in r.polygon]
    zs = [p[1] for w in level.walls for p in (w.start, w.end)] + [p[1] for r in level.rooms for p in r.polygon]
    return Bounds(min=Vec3(x=min(xs), y=0.0, z=min(zs)), max=Vec3(x=max(xs), y=height, z=max(zs)))


def _template_level(level: Level, storey: SpecStorey, spec: DrawingSpec, showcase: ShowcaseResult) -> TemplateLevel:
    walls = split_walls_at_doors(level.walls, level.openings)
    play = build_playable(level, spec)
    return TemplateLevel(
        storey_id=storey.id,
        name=storey.name,
        floor_number=storey.floor_number or 1,
        elevation_m=storey.elevation_m,
        height_m=storey.height_m,
        glb_node=showcase.scene.storey_nodes[storey.id],
        spawn=Spawn(
            position=Vec3(x=play.spawn_position[0], y=0.0, z=play.spawn_position[2]), yaw_degrees=play.spawn_yaw_deg
        ),
        bounds=_bounds(level, storey.height_m),
        rooms=level.rooms,
        walls=walls,
        wall_colliders=[WallCollider(start=w.start, end=w.end) for w in walls],
        openings=level.openings,
        unit_shells=play.unit_shells,
        tour=play.tour,
    )


def _derived_building(spec: DrawingSpec) -> DerivedBuilding:
    return DerivedBuilding(
        name=None if spec.spatial.derived else spec.spatial.building.name,
        source_format=spec.source.format,
        schema_version=spec.source.schema_version,
        storeys=[
            DerivedStorey(
                floor_number=s.floor_number or 1, label=s.name, elevation_m=s.elevation_m, height_m=s.height_m
            )
            for s in spec.walkable_storeys()
        ],
    )


async def run_building_ingest(
    job: BuildingIngestJob, settings: Settings, *, llm: LlmRuntimeProvider | None = None
) -> TemplateCompletion:
    """One source file -> spec, AI design, GLB and walkable page; building, storeys and units come from the file."""
    store = LocalArtifactStore(settings.local_storage_root)
    upload = store.read_upload(job.tenant_id, job.tower_id, job.upload_filename)
    job_dir = store.workspace_dir(job.tenant_id, job.job_id)
    artifacts = extract_drawing_spec(upload, job_dir)
    spec = artifacts.spec
    patch = await _design(job, settings, artifacts, job_dir, llm)
    showcase = build_showcase(spec, patch, job_dir)
    levels_by_id = {level.id: level for level in artifacts.rebased.plan.levels}
    levels = [_template_level(levels_by_id[s.id], s, spec, showcase) for s in spec.walkable_storeys()]
    bake_input = sha256_json(
        {"floorplan": sha256_json(artifacts.rebased.plan.model_dump(mode="json")), "patch": render_patch_payload(patch)}
    )
    manifest = TemplateManifest(
        template_id=job.template_id,
        source_format=spec.source.format,
        schema_version=spec.source.schema_version,
        building_name=spec.spatial.building.name,
        datum_source=artifacts.rebased.datum_source,
        source_origin_xy=artifacts.rebased.datum_xy,
        datum_elevation_m=artifacts.rebased.datum_elevation_m,
        core_centroid_xy=artifacts.rebased.core_local,
        scale=artifacts.parsed.scale,
        levels=levels,
        bake=BakeState(status=showcase.bake_status, input_sha256=bake_input),
        lighting=showcase.lighting,
        assets=showcase.assets,
        qto=spec.qto.summary() if spec.qto else None,
    )
    version = template_version(job.template_id)
    store.write_bundle_file(
        job.tenant_id, job.tower_id, version, MANIFEST_FILENAME, manifest.model_dump_json(indent=2).encode()
    )
    for path in [*(job_dir / name for name in BUNDLE_FILES), *showcase.files]:
        store.copy_into_bundle(job.tenant_id, job.tower_id, version, path)
    return TemplateCompletion(
        status="READY",
        manifest_path=f"tenants/{job.tenant_id}/projects/{job.tower_id}/bundles/{version}/{MANIFEST_FILENAME}",
        scale=artifacts.parsed.scale,
        unit_shells=[
            UnitShellSummary(
                local_id=shell.local_id,
                name=shell.name,
                centroid=shell.centroid,
                area_sqm=shell.area_sqm,
                floor_number=level.floor_number,
            )
            for level in levels
            for shell in level.unit_shells
        ],
        bake_input_sha256=bake_input,
        bake_status=showcase.bake_status,
        building=_derived_building(spec),
    )
