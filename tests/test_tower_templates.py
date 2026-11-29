import asyncio
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ezdxf
import httpx
import jsonschema
import pytest

from strataiq_studio import worker
from strataiq_studio.config import Settings
from strataiq_studio.constants import CONTRACTS_DIR
from strataiq_studio.errors import (
    DrawingParseError,
    PreflightFailedError,
    UnsupportedSourceFormatError,
)
from strataiq_studio.ingestion.dxf_parser import parse_dxf
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.memory.engine import MemoryEngine
from strataiq_studio.memory.episodic import EpisodicMemoryStore
from strataiq_studio.memory.models import ArchitecturalSignature, EpisodeRecord
from strataiq_studio.memory.signature import signature_tags
from strataiq_studio.models import FloorPlan, HitlOverridePatch, Level, Opening, Room, Wall
from strataiq_studio.storage.local_store import LocalArtifactStore
from strataiq_studio.tower.alignment import compute_alignment
from strataiq_studio.tower.building_manifest import BuildingManifest, ceiling_height, compute_elevations, unit_code
from strataiq_studio.tower.callback import post_completion
from strataiq_studio.tower.geometry import rebase_to_datum
from strataiq_studio.tower.ingest import load_template_manifest, run_floor_ingest
from strataiq_studio.tower.models import (
    AlignmentMethod,
    FloorIngestJob,
    FloorScope,
    ScaleMethod,
    TemplateCompletion,
    TemplateManifest,
)
from strataiq_studio.tower.playable import build_playable
from support import DRAWING_SCRIPTS, DRAWING_SPATIAL, NOOP, ScriptedLlm

TENANT, TOWER = "tenant-a", "tower-1"


def settings_for(tmp_path: Path, **kwargs: Any) -> Settings:  # noqa: ANN401
    kwargs.setdefault("agent_provider", "CLAUDE_CLI")
    return Settings(
        _env_file=None,
        local_storage_root=tmp_path / "storage",
        mlflow_tracking_uri=os.environ["TEST_MLFLOW_URI"],
        **kwargs,
    )


def upload(settings: Settings, name: str, **dxf: Any) -> str:  # noqa: ANN401
    store = LocalArtifactStore(settings.local_storage_root)
    directory = store.upload_dir(TENANT, TOWER)
    directory.mkdir(parents=True, exist_ok=True)
    build_sample_floor_dxf(directory / name, **dxf)
    return name


def job(template_id: str, filename: str, **kwargs: Any) -> FloorIngestJob:  # noqa: ANN401
    return FloorIngestJob(
        job_id=f"job-{template_id}", tenant_id=TENANT, tower_id=TOWER, template_id=template_id, upload_filename=filename,
        scope=kwargs.pop("scope", FloorScope.SINGLE_FLOOR), floor_start=kwargs.pop("floor_start", 5),
        floor_end=kwargs.pop("floor_end", 5), **kwargs,
    )  # fmt: skip


@pytest.fixture(autouse=True)
def _pipeline(pipeline_env: None) -> None:
    return None


def ingest(settings: Settings, j: FloorIngestJob, llm: Any = None) -> TemplateCompletion:  # noqa: ANN401
    return asyncio.run(run_floor_ingest(j, settings, llm=llm or ScriptedLlm(DRAWING_SCRIPTS)))


def manifest_of(settings: Settings, template_id: str) -> TemplateManifest:
    manifest = load_template_manifest(LocalArtifactStore(settings.local_storage_root), TENANT, TOWER, template_id)
    assert manifest is not None
    return manifest


def test_parser_reads_walls_rooms_units_and_openings(tmp_path: Path) -> None:
    drawing = parse_dxf(build_sample_floor_dxf(tmp_path / "t.dxf"))
    level = drawing.plan.levels[0]
    assert (len(level.rooms), len(level.openings), len(drawing.unit_polygons)) == (25, 39, 4)
    assert len(level.walls) > 50
    assert [u.name for u in drawing.unit_polygons] == ["Flat 1", "Flat 2", "Flat 3", "Flat 4"]
    assert {r.name for r in level.rooms} == {
        "Living", "Kitchen", "Bath 1", "Bath 2", "Bedroom 2", "Master Bedroom", "Lift & Stair Core"
    }  # fmt: skip


@pytest.mark.parametrize(
    ("kwargs", "method", "factor", "confirm"),
    [
        ({"drawing_units": "mm"}, ScaleMethod.HEADER, 0.001, False),
        ({"drawing_units": "mm", "insunits": False}, ScaleMethod.INFERRED, 0.001, False),
        ({"drawing_units": "m", "insunits": False}, ScaleMethod.INFERRED, 1.0, False),
    ],
)
def test_scale_is_read_inferred_or_flagged(
    tmp_path: Path, kwargs: dict[str, Any], method: ScaleMethod, factor: float, confirm: bool
) -> None:
    scale = parse_dxf(build_sample_floor_dxf(tmp_path / "s.dxf", **kwargs)).scale
    assert (scale.method, scale.factor_to_m, scale.needs_confirmation) == (method, factor, confirm)


def test_one_typed_length_resolves_an_ambiguous_scale(tmp_path: Path) -> None:
    path = build_sample_floor_dxf(tmp_path / "s.dxf", variant="2bhk", drawing_units="m", insunits=False)
    scale = parse_dxf(path, overall_length_m=8.43).scale
    assert (scale.method, scale.needs_confirmation) == (ScaleMethod.USER_LENGTH, False)
    assert scale.factor_to_m == pytest.approx(1.0, abs=0.05)
    assert parse_dxf(path, overall_length_m=4.215).scale.factor_to_m == pytest.approx(0.5, abs=0.03)


def test_parser_rejects_dwg_and_empty_drawings(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedSourceFormatError, match="DXF"):
        parse_dxf(tmp_path / "plan.dwg")
    import ezdxf  # noqa: PLC0415

    empty = tmp_path / "empty.dxf"
    ezdxf.new("R2010").saveas(str(empty))
    with pytest.raises(DrawingParseError):
        parse_dxf(empty)


def test_drawing_origin_shift_does_not_change_the_local_frame(tmp_path: Path) -> None:
    near = rebase_to_datum(parse_dxf(build_sample_floor_dxf(tmp_path / "a.dxf")))
    far = rebase_to_datum(
        parse_dxf(build_sample_floor_dxf(tmp_path / "b.dxf", drawing_units="mm", origin=(1000.0, 2500.0)))
    )
    assert (near.datum_source, far.datum_source) == ("CORE", "CORE")
    assert near.datum_xy == pytest.approx((17.9, 3.8), abs=0.05)
    assert far.datum_xy == pytest.approx((1017.9, 2503.8), abs=0.05)

    def rounded(drawing: Any) -> list[tuple[float, ...]]:  # noqa: ANN401
        return sorted(tuple(round(c, 2) for c in (*w.start, *w.end)) for w in drawing.plan.levels[0].walls)

    assert len(rounded(far)) == len(rounded(near))
    assert [c for w in rounded(far) for c in w] == pytest.approx([c for w in rounded(near) for c in w], abs=0.011)


def test_stacked_floors_with_different_cad_origins_align_through_the_core(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    ingest(settings, job("t-typical", upload(settings, "typical.dxf", variant="typical")))
    result = ingest(
        settings,
        job("t-pent", upload(settings, "pent.dxf", variant="penthouse", drawing_units="mm", origin=(1000.0, 2500.0)), floor_start=17, floor_end=17,
            reference_template_id="t-typical"),
    )  # fmt: skip
    assert result.alignment is not None
    assert result.alignment.method is AlignmentMethod.CORE_CENTROID
    assert result.alignment.offset_xy == pytest.approx((0.0, 0.0), abs=0.01)
    assert result.scale is not None and result.scale.factor_to_m == 0.001
    assert manifest_of(settings, "t-typical").alignment.method is AlignmentMethod.REFERENCE


def _walls(
    manifest: TemplateManifest, shift: tuple[float, float]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    def moved(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] - shift[0], p[1] - shift[1])

    return [(moved(w.start), moved(w.end)) for w in manifest.walls]


def test_wall_grid_vote_recovers_a_known_shift_without_cores(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    ingest(settings, job("t-ref", upload(settings, "ref.dxf")))
    reference = manifest_of(settings, "t-ref")
    shift = (3.2, -1.7)
    alignment = compute_alignment(_walls(reference, shift), None, (0.0, 0.0), reference)
    assert alignment.method is AlignmentMethod.WALL_GRID_VOTE
    assert alignment.offset_xy == pytest.approx(shift, abs=0.05)
    assert alignment.confidence > 0.5
    subset = _walls(reference, shift)[:8]
    assert compute_alignment(subset, None, (0.0, 0.0), reference).offset_xy == pytest.approx(shift, abs=0.05)


def test_bbox_centre_is_the_last_resort(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    ingest(settings, job("t-ref", upload(settings, "ref.dxf")))
    reference = manifest_of(settings, "t-ref")
    unrelated = [((0.0, 0.0), (0.37, 0.0)), ((0.37, 0.0), (0.37, 0.91))]
    alignment = compute_alignment(unrelated, None, (0.2, 0.4), reference)
    assert alignment.method is AlignmentMethod.BBOX_CENTER
    assert alignment.offset_xy == pytest.approx((reference.bbox_center_xy[0] - 0.2, reference.bbox_center_xy[1] - 0.4))
    assert compute_alignment([], None, (0.0, 0.0), None).method is AlignmentMethod.REFERENCE


def plan_of(
    walls: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    rooms: list[Room],
    openings: list[Opening] | None = None,
) -> FloorPlan:
    return FloorPlan(
        units="meters", origin_rebased=True,
        levels=[Level(id="L0", elevation=0.0, walls=[Wall(start=a, end=b, thickness=0.2, height=2.7) for a, b in walls], rooms=rooms, openings=openings or [])],
    )  # fmt: skip


def test_spawn_and_tour_stops_are_inside_rooms_and_eye_height(tmp_path: Path) -> None:
    rebased = rebase_to_datum(parse_dxf(build_sample_floor_dxf(tmp_path / "t.dxf")))
    play = build_playable(rebased.plan, rebased.unit_polygons)
    from shapely.geometry import Point, Polygon  # noqa: PLC0415

    rooms = [Polygon(r.polygon) for r in play.rooms]
    assert any(r.contains(Point(play.spawn_position[0], play.spawn_position[2])) for r in rooms)
    assert 1 <= len(play.tour) <= 6
    assert all(
        any(r.contains(Point(s.position_xyz[0], s.position_xyz[2])) for r in rooms) and s.position_xyz[1] == 1.6
        for s in play.tour
    )
    assert [u.local_id for u in play.unit_shells] == ["U01", "U02", "U03", "U04"]


def test_incomplete_drawings_are_rejected_with_the_exact_missing_pieces(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    store = LocalArtifactStore(settings.local_storage_root)
    directory = store.upload_dir(TENANT, TOWER)
    directory.mkdir(parents=True, exist_ok=True)
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 6
    document.modelspace().add_line((0, 0), (8, 0))
    document.modelspace().add_line((0, 0.2), (8, 0.2))
    document.saveas(str(directory / "bare.dxf"))
    with pytest.raises(PreflightFailedError) as raised:
        ingest(settings, job("t-bare", "bare.dxf"))
    message = str(raised.value)
    assert "enclosed rooms" in message and "dwelling outline" in message and "at least one door" in message
    assert "Entities per layer:" in message and "1 walls, 0 rooms found" in message


def test_a_single_floor_upload_is_immediately_playable(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    result = ingest(
        settings,
        job("t-only", upload(settings, "only.dxf"), floor_start=5, floor_end=5),
    )
    assert result.status == "READY"
    manifest = manifest_of(settings, "t-only")
    jsonschema.validate(
        json.loads(manifest.model_dump_json()),
        json.loads((CONTRACTS_DIR / "template_manifest.schema.json").read_text()),
    )
    assert manifest.tour and manifest.unit_shells and manifest.walls and manifest.wall_colliders
    assert manifest.bake.status == "REALTIME" and "lod0_glb" not in manifest.assets
    assert manifest.lighting.sun.intensity > 0 and manifest.lighting.interior_lights
    assert result.bake_status == manifest.bake.status
    assert manifest.assets["scene_glb"] == "scene.glb" and manifest.assets["walkable_html"] == "walkable_showcase.html"
    bundle = LocalArtifactStore(settings.local_storage_root).bundle_dir(TENANT, TOWER, "tpl_t-only")
    assert {p.name for p in bundle.iterdir()} >= {
        "template_manifest.json",
        "floorplan.json",
        "hitl_override_patch.json",
        "scene.glb",
        "walkable_showcase.html",
        "drawing_spec.md",
        "scene_plan.json",
    }
    assert result.manifest_path == f"tenants/{TENANT}/projects/{TOWER}/bundles/tpl_t-only/template_manifest.json"


def test_bake_key_ignores_slots_and_alignment_but_tracks_content(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    name = upload(settings, "a.dxf")
    first = ingest(settings, job("t-1", name, floor_start=2, floor_end=16, scope=FloorScope.TYPICAL_FLOOR_RANGE))
    again = ingest(settings, job("t-2", name, floor_start=9, floor_end=9, reference_template_id="t-1"))
    assert first.bake_input_sha256 == again.bake_input_sha256
    other = ingest(settings, job("t-3", upload(settings, "b.dxf", variant="penthouse")))
    assert other.bake_input_sha256 != first.bake_input_sha256
    taller = ingest(settings, job("t-4", name, default_floor_height_m=3.8))
    assert taller.bake_input_sha256 != first.bake_input_sha256


def test_later_templates_inherit_the_tower_style_and_share_one_sun(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, agent_provider="CLAUDE_CLI")
    first_scripts = {
        "spatial_architect": [DRAWING_SPATIAL],
        "material_specifier": ["for t, c, p in [('floors','IfcSlab','oak_engineered'),('facade','IfcWall','warm_grey_plaster'),('ceilings','IfcCovering','matte_white_paint')]:\n    sdk.assign_material(t, c, p)"],
        "lighting_director": ["sdk.set_lighting('golden_hour', 32, 235, 3200, 1.1)"],
        "staging_specialist": [NOOP],
    }  # fmt: skip
    ingest(
        settings, job("t-first", upload(settings, "typ.dxf"), floor_start=2, floor_end=16), ScriptedLlm(first_scripts)
    )
    canon = json.loads(
        (LocalArtifactStore(settings.local_storage_root).project_dir(TENANT, TOWER) / "style_profile.json").read_text()
    )
    assert canon["source_template_id"] == "t-first" and len(canon["material_bindings"]) == 3

    second_scripts = {
        **first_scripts,
        "material_specifier": [NOOP],
        "lighting_director": ["sdk.set_lighting('clear_noon', 70, 100, 5000, 0.9)"],
    }
    llm = ScriptedLlm(second_scripts)
    ingest(
        settings,
        job(
            "t-pent",
            upload(settings, "pent.dxf", variant="penthouse"),
            floor_start=17,
            floor_end=17,
            reference_template_id="t-first",
        ),
        llm,
    )
    patch = HitlOverridePatch.model_validate_json(
        (
            LocalArtifactStore(settings.local_storage_root).bundle_dir(TENANT, TOWER, "tpl_t-pent")
            / "hitl_override_patch.json"
        ).read_text()
    )
    assert {b.persona_id for b in patch.material_bindings} == {"tower_style_inheritance"}
    assert {b.preset_id for b in patch.material_bindings} == {
        "oak_engineered",
        "warm_grey_plaster",
        "matte_white_paint",
    }
    rig = patch.lighting_rig
    assert rig is not None
    assert (rig.hdri_preset, rig.sun_elevation_deg, rig.sun_azimuth_deg) == ("golden_hour", 32, 235)
    assert (rig.room_light_kelvin, rig.exposure) == (5000, 0.9)
    assert patch.camera_waypoints[0].id == "spawn" and patch.camera_waypoints[0].persona_id == "spatial_architect"
    assert all(ctx["TOWER_STYLE_CANON"]["source_template_id"] == "t-first" for _, ctx in llm.contexts)


def test_only_the_defining_template_can_restyle_the_tower(tmp_path: Path) -> None:
    from strataiq_studio.tower.style import TowerStyleStore  # noqa: PLC0415

    settings = settings_for(tmp_path)
    ingest(settings, job("t-first", upload(settings, "a.dxf")))
    store = TowerStyleStore(LocalArtifactStore(settings.local_storage_root))
    patch = HitlOverridePatch.model_validate_json(
        (
            LocalArtifactStore(settings.local_storage_root).bundle_dir(TENANT, TOWER, "tpl_t-first")
            / "hitl_override_patch.json"
        ).read_text()
    )
    assert store.load(TENANT, TOWER) is not None
    assert store.refresh_from_human_patch(TENANT, TOWER, "someone-else", patch) is False
    assert store.refresh_from_human_patch(TENANT, TOWER, "t-first", patch) is True
    loaded = store.load(TENANT, TOWER)
    assert loaded is not None and loaded.version == 2


def test_unsupported_scopes_and_formats_fail_clearly(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    name = upload(settings, "a.dxf")
    with pytest.raises(UnsupportedSourceFormatError, match="not implemented"):
        ingest(settings, job("t-3d", name, scope=FloorScope.FULL_BUILDING_3D))
    with pytest.raises(UnsupportedSourceFormatError):
        ingest(settings, job("t-ifc", "tower.ifc"))


def test_completion_callback_targets_the_backend_with_credentials(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    settings = settings_for(tmp_path, backend_api_url="http://backend:8080/")
    completion = TemplateCompletion(status="READY", manifest_path="x")
    assert asyncio.run(post_completion(settings, job("t-1", "a.dxf"), completion, httpx.MockTransport(handler))) is True
    assert seen[0].url.path == f"/api/v1/towers/{TOWER}/templates/t-1/complete"
    assert seen[0].headers["x-tenant-id"] == TENANT and seen[0].headers["x-internal-token"] == "change-me"
    assert json.loads(seen[0].content)["status"] == "READY"
    failing = httpx.MockTransport(lambda r: httpx.Response(500))
    assert asyncio.run(post_completion(settings, job("t-1", "a.dxf"), completion, failing)) is False


def test_worker_turns_job_messages_into_callbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = settings_for(tmp_path)
    captured: list[TemplateCompletion] = []

    async def fake_post(_settings: Settings, _job: FloorIngestJob, completion: TemplateCompletion, **_: Any) -> bool:  # noqa: ANN401
        captured.append(completion)
        return True

    monkeypatch.setattr(worker, "post_completion", fake_post)
    monkeypatch.setattr("strataiq_studio.tower.ingest.get_llm_provider", lambda _settings: ScriptedLlm(DRAWING_SCRIPTS))
    good = job("t-ok", upload(settings, "ok.dxf"))
    asyncio.run(worker.handle_job_message(good.model_dump_json(), settings))
    asyncio.run(worker.handle_job_message(job("t-missing", "missing.dxf").model_dump_json(), settings))
    asyncio.run(worker.handle_job_message("{not json", settings))
    asyncio.run(worker.handle_job_message('{"job_type": "SOMETHING_ELSE"}', settings))
    assert [c.status for c in captured] == ["READY", "FAILED"]
    assert captured[1].error and "missing.dxf" in captured[1].error


def test_a_missing_claude_binary_fails_the_job_with_the_exact_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = settings_for(tmp_path, claude_cli_bin="/nonexistent/claude")
    captured: list[TemplateCompletion] = []

    async def fake_post(_settings: Settings, _job: FloorIngestJob, completion: TemplateCompletion, **_: Any) -> bool:  # noqa: ANN401
        captured.append(completion)
        return True

    monkeypatch.setattr(worker, "post_completion", fake_post)
    asyncio.run(worker.handle_job_message(job("t-x", upload(settings, "x.dxf")).model_dump_json(), settings))
    assert captured[0].status == "FAILED"
    assert captured[0].error and "spatial_architect" in captured[0].error and "/nonexistent/claude" in captured[0].error


def test_tower_scope_boosts_same_tower_episodes_and_tags_rules(tmp_path: Path) -> None:
    sig = ArchitecturalSignature(
        room_count=3, total_area_sqm=80.0, ceiling_height_m=2.7, room_types=["living"], window_count=1, aspect_ratio=1.2
    )
    store = EpisodicMemoryStore(tmp_path)
    for episode_id, tower in (("other", "tower-2"), ("same", "tower-1")):
        store.append(
            EpisodeRecord(
                episode_id=episode_id,
                tenant_id=TENANT,
                project_id="p",
                job_id="j",
                tower_id=tower,
                architectural_signature=sig,
                ai_patch_snapshot=HitlOverridePatch(),
            )
        )
    ranked = [e.episode_id for e, _ in store.retrieve_similar_scored(TENANT, sig, tower_id="tower-1")]
    assert ranked == ["same", "other"]
    assert "tower:tower-1" in signature_tags(sig, "tower-1") and "tower:tower-1" not in signature_tags(sig)
    assert MemoryEngine(tmp_path).recall(TENANT, sig, tower_id="tower-1").episode_ids[0] == "same"


@pytest.mark.parametrize("name", ["template_manifest", "building_manifest"])
def test_committed_schemas_match_the_models(name: str) -> None:
    model = TemplateManifest if name == "template_manifest" else BuildingManifest
    committed = json.loads((CONTRACTS_DIR / f"{name}.schema.json").read_text())
    assert committed == json.loads(json.dumps(model.model_json_schema(), sort_keys=True))


def test_elevations_are_cumulative_stable_and_independent_of_upload_order() -> None:
    heights = compute_elevations(5, 3.0, {1: 4.5, 5: 3.8})
    assert heights == [(0.0, 4.5), (4.5, 3.0), (7.5, 3.0), (10.5, 3.0), (13.5, 3.8)]
    shifted = compute_elevations(5, 3.0, {1: 4.5, 3: 3.4, 5: 3.8})
    assert [z for z, _ in shifted] == [0.0, 4.5, 7.5, 10.9, 13.9]
    assert ceiling_height(3.0) == pytest.approx(2.7)
    assert (unit_code("A", 2, 1), unit_code("A", 16, 4), unit_code("B", 17, 12)) == ("A-201", "A-1604", "B-1712")


def test_the_backends_building_manifest_validates_against_the_shared_contract() -> None:
    raw = json.loads((Path(__file__).parent / "fixtures" / "building_manifest.json").read_text())
    jsonschema.validate(raw, json.loads((CONTRACTS_DIR / "building_manifest.schema.json").read_text()))
    manifest = BuildingManifest.model_validate(raw)
    assert [s.status for s in manifest.slots] == ["EMPTY", "READY", "READY"]
    assert manifest.slots[2].units[1].unit_code == unit_code("A", 3, 2)
    expected = compute_elevations(3, 3.0, {1: 4.5})
    assert [(s.z_elevation_m, s.floor_height_m) for s in manifest.slots] == expected
    assert manifest.slots[1].alignment_source == "MANUAL" and manifest.slots[1].alignment_offset_xy == (0.5, -0.25)


def test_doorways_are_cut_out_of_the_walls_so_floors_are_walkable(tmp_path: Path) -> None:
    from strataiq_studio.tower.geometry import split_walls_at_doors  # noqa: PLC0415

    rebased = rebase_to_datum(parse_dxf(build_sample_floor_dxf(tmp_path / "t.dxf")))
    level = rebased.plan.levels[0]
    doors = [o for o in level.openings if o.kind.value == "DOOR"]
    cut = split_walls_at_doors(level.walls, level.openings)
    assert cut != level.walls
    from shapely.geometry import LineString, Point  # noqa: PLC0415

    for door in doors:
        assert min(LineString([w.start, w.end]).distance(Point(door.position)) for w in cut) >= door.width / 2 - 0.01
    assert split_walls_at_doors(level.walls, []) == level.walls
    settings = settings_for(tmp_path)
    ingest(settings, job("t-door", upload(settings, "d.dxf")))
    manifest = manifest_of(settings, "t-door")
    assert len(manifest.walls) == len(cut) and len(manifest.wall_colliders) == len(cut)
