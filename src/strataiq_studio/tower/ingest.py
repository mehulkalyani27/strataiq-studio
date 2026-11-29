import json
import logging
from pathlib import Path
from typing import Any

from strataiq_studio.agents.defaults import ensure_default_patch
from strataiq_studio.agents.models import DesignJobContext
from strataiq_studio.agents.orchestrator import DesignOrchestrator
from strataiq_studio.config import Settings
from strataiq_studio.constants import (
    DRAWING_SPEC_FILENAME,
    FLOORPLAN_FILENAME,
    HITL_PATCH_FILENAME,
    LINEAGE_FILENAME,
    SLAB_THICKNESS_M,
)
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.errors import UnsupportedSourceFormatError
from strataiq_studio.geometry.scene_plan import SCENE_PLAN_FILENAME
from strataiq_studio.ingestion.drawing_spec import build_drawing_spec, render_markdown
from strataiq_studio.ingestion.dwg_dxf_to_markdown import spec_twin_sha256
from strataiq_studio.ingestion.dxf_parser import parse_dxf
from strataiq_studio.ingestion.source_format import SourceFormat, detect_source_format
from strataiq_studio.lineage.tracker import sha256_file, sha256_json
from strataiq_studio.llm.base import LlmRuntimeProvider
from strataiq_studio.llm.factory import get_llm_provider
from strataiq_studio.memory.feedback import memory_engine_for
from strataiq_studio.models import Bounds, FloorPlan, HitlOverridePatch, Spawn, Vec3, WallCollider
from strataiq_studio.observability.mlflow_tracker import MlflowRunTracker
from strataiq_studio.storage.local_store import LocalArtifactStore
from strataiq_studio.tower.alignment import compute_alignment
from strataiq_studio.tower.geometry import bbox_center, rebase_to_datum, split_walls_at_doors
from strataiq_studio.tower.models import (
    BakeState,
    FloorIngestJob,
    FloorScope,
    TemplateCompletion,
    TemplateManifest,
)
from strataiq_studio.tower.playable import PlayableGeometry, build_playable
from strataiq_studio.tower.showcase import build_showcase
from strataiq_studio.tower.style import TowerStyleCanon, TowerStyleStore

logger = logging.getLogger(__name__)
MANIFEST_FILENAME = "template_manifest.json"
DEFAULT_VIBE = "Warm, modern, family-friendly residence"


PROVENANCE_FIELDS = frozenset({"persona_id", "lineage_step_id"})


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


def load_template_manifest(
    store: LocalArtifactStore, tenant_id: str, tower_id: str, template_id: str
) -> TemplateManifest | None:
    path = store.bundle_dir(tenant_id, tower_id, template_version(template_id)) / MANIFEST_FILENAME
    return TemplateManifest.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None


def _manifest_bounds(plan: FloorPlan, ceiling_height_m: float) -> Bounds:
    level = plan.levels[0]
    xs = [p[0] for w in level.walls for p in (w.start, w.end)] + [p[0] for r in level.rooms for p in r.polygon]
    zs = [p[1] for w in level.walls for p in (w.start, w.end)] + [p[1] for r in level.rooms for p in r.polygon]
    return Bounds(min=Vec3(x=min(xs), y=0.0, z=min(zs)), max=Vec3(x=max(xs), y=ceiling_height_m, z=max(zs)))


def _seed_camera(play: PlayableGeometry) -> dict[str, Any]:
    return {
        "spawn_xyz": list(play.spawn_position),
        "waypoints": [
            {"id": s.id, "label": s.label, "position_xyz": list(s.position_xyz), "look_at_xyz": list(s.look_at_xyz)}
            for s in play.tour
        ],
    }


async def _design(  # noqa: PLR0913, PLR0917
    job: FloorIngestJob, settings: Settings, job_dir: Path, source_sha: str, canon: TowerStyleCanon | None,
    play: PlayableGeometry, llm: LlmRuntimeProvider | None,
) -> HitlOverridePatch:  # fmt: skip
    provider = llm if llm is not None else get_llm_provider(settings)
    camera = _seed_camera(play)
    if provider is None:
        from strataiq_studio.code_mode.sdk import StrataSceneSDK  # noqa: PLC0415
        from strataiq_studio.tower.style import enforce_tower_lighting, seed_tower_style  # noqa: PLC0415

        floorplan = FloorPlan.model_validate_json((job_dir / FLOORPLAN_FILENAME).read_text(encoding="utf-8"))
        sdk = StrataSceneSDK(floorplan)
        seed_tower_style(sdk, canon.model_dump(mode="json") if canon else None, camera)
        return ensure_default_patch(
            job_dir, enforce_tower_lighting(sdk.patch, canon.model_dump(mode="json") if canon else None)
        )
    brief = f"{job.design_vibe or DEFAULT_VIBE}. Template: {job.label or f'floors {job.floor_start}-{job.floor_end}'}."
    ctx = DesignJobContext(
        job_id=job.job_id, tenant_id=job.tenant_id, project_id=job.tower_id, job_dir=job_dir, brief=brief,
        source_drawing_sha256=source_sha, tower_id=job.tower_id,
        policy_snapshot={
            "agent_provider": provider.provider.value,
            "template_id": job.template_id,
            "tower_style_sha256": sha256_json(canon.model_dump(mode="json")) if canon else None,
        },
        tower_style=canon.model_dump(mode="json") if canon else None,
        seed_camera=camera,
    )  # fmt: skip
    orchestrator = DesignOrchestrator(
        provider,
        tracker=MlflowRunTracker(settings.mlflow_tracking_uri, settings.mlflow_experiment_name, job_dir),
        memory=memory_engine_for(settings),
        self_learning_enabled=settings.self_learning_enabled,
    )
    await orchestrator.run(ctx)
    return HitlOverridePatch.model_validate_json((job_dir / HITL_PATCH_FILENAME).read_text(encoding="utf-8"))


async def run_floor_ingest(
    job: FloorIngestJob, settings: Settings, *, llm: LlmRuntimeProvider | None = None
) -> TemplateCompletion:
    """Drawing -> datum-centred template with alignment, playable fallbacks, design patch and a runtime manifest."""
    store = LocalArtifactStore(settings.local_storage_root)
    if (
        job.scope is FloorScope.FULL_BUILDING_3D
        or detect_source_format(Path(job.upload_filename)) is not SourceFormat.DXF
    ):
        raise UnsupportedSourceFormatError(
            "Only 2D DXF floor plans are supported so far; "
            "IFC/FBX storey slicing (FULL_BUILDING_3D) is not implemented yet"
        )
    upload = store.read_upload(job.tenant_id, job.tower_id, job.upload_filename)
    ceiling = round(job.default_floor_height_m - SLAB_THICKNESS_M, 3)
    drawing = parse_dxf(upload, ceiling_height_m=ceiling, overall_length_m=job.overall_length_m)
    rebased = rebase_to_datum(drawing)
    play = build_playable(rebased.plan, rebased.unit_polygons)
    base_level = rebased.plan.levels[0]
    level = base_level.model_copy(
        update={"rooms": play.rooms, "walls": split_walls_at_doors(base_level.walls, base_level.openings)}
    )
    plan = FloorPlan(units="meters", origin_rebased=True, levels=[level])

    reference = (
        load_template_manifest(store, job.tenant_id, job.tower_id, job.reference_template_id)
        if job.reference_template_id
        else None
    )
    walls = [(w.start, w.end) for w in level.walls]
    centre = bbox_center(plan)
    alignment = compute_alignment(walls, rebased.core_local, centre, reference)

    job_dir = store.workspace_dir(job.tenant_id, job.job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    plan_payload = plan.model_dump(mode="json")
    validate_against_contract("floorplan", plan_payload)
    source_sha = sha256_file(upload)
    spec = build_drawing_spec(drawing, rebased, filename=job.upload_filename, sha256=source_sha, file_format="DXF")
    twin_payload = {**plan_payload, "drawing_spec": spec.as_dict()}
    validate_against_contract("floorplan", twin_payload)
    (job_dir / FLOORPLAN_FILENAME).write_text(json.dumps(twin_payload, indent=2), encoding="utf-8")
    (job_dir / DRAWING_SPEC_FILENAME).write_text(render_markdown(spec, spec_twin_sha256(spec)), encoding="utf-8")

    style_store = TowerStyleStore(store)
    canon = style_store.load(job.tenant_id, job.tower_id)
    patch = await _design(job, settings, job_dir, source_sha, canon, play, llm)
    style_store.adopt_if_absent(job.tenant_id, job.tower_id, job.template_id, patch)

    bake_input = sha256_json(
        {"floorplan": sha256_json(plan_payload), "patch": render_patch_payload(patch), "ceiling_height_m": ceiling}
    )
    showcase = build_showcase(job, spec, patch, job_dir, ceiling)
    manifest = TemplateManifest(
        template_id=job.template_id,
        datum_source=rebased.datum_source,
        source_origin_xy=rebased.datum_xy,
        bbox_center_xy=centre,
        core_centroid_xy=rebased.core_local,
        spawn=Spawn(
            position=Vec3(x=play.spawn_position[0], y=0.0, z=play.spawn_position[2]), yaw_degrees=play.spawn_yaw_deg
        ),
        bounds=_manifest_bounds(plan, ceiling),
        rooms=play.rooms,
        walls=level.walls,
        wall_colliders=[WallCollider(start=w.start, end=w.end) for w in level.walls],
        openings=level.openings,
        unit_shells=play.unit_shells,
        tour=play.tour,
        scale=drawing.scale,
        alignment=alignment,
        playable_fallbacks=sorted({*play.fallbacks, *drawing.notes}),
        design_vibe=job.design_vibe,
        bake=BakeState(status=showcase.bake_status, input_sha256=bake_input, ceiling_height_m=ceiling),
        assets={"lod0_glb": None, "lod1_glb": None, "lightmap_ktx2": None, "lightmap_png": None, **showcase.assets},
    )
    version = template_version(job.template_id)
    store.write_bundle_file(
        job.tenant_id, job.tower_id, version, MANIFEST_FILENAME, manifest.model_dump_json(indent=2).encode()
    )
    store.write_bundle_file(
        job.tenant_id, job.tower_id, version, FLOORPLAN_FILENAME, (job_dir / FLOORPLAN_FILENAME).read_bytes()
    )
    for name in (HITL_PATCH_FILENAME, LINEAGE_FILENAME, SCENE_PLAN_FILENAME, DRAWING_SPEC_FILENAME):
        if (job_dir / name).is_file():
            store.copy_into_bundle(job.tenant_id, job.tower_id, version, job_dir / name)
    for generated in showcase.files:
        store.copy_into_bundle(job.tenant_id, job.tower_id, version, generated)
    relative = f"tenants/{job.tenant_id}/projects/{job.tower_id}/bundles/{version}/{MANIFEST_FILENAME}"
    return TemplateCompletion(
        status="READY",
        manifest_path=relative,
        alignment=alignment,
        scale=drawing.scale,
        unit_shells=[
            {
                "local_id": u.local_id,
                "name": u.name,
                "centroid": list(u.centroid),
                "area_sqm": u.area_sqm,
                "synthetic": u.synthetic,
            }
            for u in play.unit_shells
        ],
        playable_fallbacks=manifest.playable_fallbacks,
        bake_input_sha256=bake_input,
        bake_status=showcase.bake_status,
    )
