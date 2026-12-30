import asyncio
import io
import json
import os
import re
from pathlib import Path
from typing import Any, cast

import ezdxf
import httpx
import jsonschema
import pytest
import trimesh
from shapely.geometry import LineString, Point, Polygon

from strataiq_studio import worker
from strataiq_studio.config import Settings
from strataiq_studio.constants import CONTRACTS_DIR
from strataiq_studio.errors import DrawingParseError, PreflightFailedError, SourceValidationError
from strataiq_studio.ingestion.datum import rebase_to_datum, split_walls_at_doors
from strataiq_studio.ingestion.dxf_parser import parse_dxf
from strataiq_studio.ingestion.extract import extract_drawing_spec
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.ingestion.sample_ifc import build_sample_building_ifc
from strataiq_studio.storage.local_store import LocalArtifactStore
from strataiq_studio.tower.building_manifest import BuildingManifest, unit_code
from strataiq_studio.tower.callback import post_completion
from strataiq_studio.tower.ingest import MANIFEST_FILENAME, run_building_ingest, template_version
from strataiq_studio.tower.models import BuildingIngestJob, ScaleMethod, TemplateCompletion, TemplateManifest
from strataiq_studio.tower.playable import build_playable
from support import DRAWING_SCRIPTS, ScriptedLlm

TENANT, TOWER = "tenant-a", "tower-1"


def settings_for(tmp_path: Path, **kwargs: Any) -> Settings:  # noqa: ANN401
    kwargs.setdefault("agent_provider", "CLAUDE_CLI")
    return Settings(
        _env_file=None,
        local_storage_root=tmp_path / "storage",
        mlflow_tracking_uri=os.environ["TEST_MLFLOW_URI"],
        **kwargs,
    )


def uploads(settings: Settings) -> Path:
    directory = LocalArtifactStore(settings.local_storage_root).upload_dir(TENANT, TOWER)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def upload_dxf(settings: Settings, name: str, **dxf: Any) -> str:  # noqa: ANN401
    build_sample_floor_dxf(uploads(settings) / name, **dxf)
    return name


def upload_ifc(settings: Settings, name: str, **ifc: Any) -> str:  # noqa: ANN401
    build_sample_building_ifc(uploads(settings) / name, **ifc)
    return name


def job(template_id: str, filename: str) -> BuildingIngestJob:
    return BuildingIngestJob(
        job_id=f"job-{template_id}", tenant_id=TENANT, tower_id=TOWER, template_id=template_id, upload_filename=filename
    )


@pytest.fixture(autouse=True)
def _pipeline(pipeline_env: None) -> None:
    return None


def ingest(settings: Settings, j: BuildingIngestJob) -> TemplateCompletion:
    return asyncio.run(run_building_ingest(j, settings, llm=ScriptedLlm(DRAWING_SCRIPTS)))


def bundle_of(settings: Settings, template_id: str) -> Path:
    return LocalArtifactStore(settings.local_storage_root).bundle_dir(TENANT, TOWER, template_version(template_id))


def manifest_of(settings: Settings, template_id: str) -> TemplateManifest:
    raw = json.loads((bundle_of(settings, template_id) / MANIFEST_FILENAME).read_text())
    jsonschema.validate(raw, json.loads((CONTRACTS_DIR / "template_manifest.schema.json").read_text()))
    return TemplateManifest.model_validate(raw)


def runtime_data(settings: Settings, template_id: str) -> dict[str, Any]:
    html = (bundle_of(settings, template_id) / "walkable_showcase.html").read_text(encoding="utf-8")
    match = re.search(r'id="strataiq-data">(.*?)</script>', html, re.S)
    assert match is not None
    return cast(dict[str, Any], json.loads(match.group(1)))


def test_parser_reads_walls_rooms_units_and_openings(tmp_path: Path) -> None:
    drawing = parse_dxf(build_sample_floor_dxf(tmp_path / "t.dxf"))
    level = drawing.plan.levels[0]
    assert (len(level.rooms), len(level.openings), len(drawing.unit_polygons)) == (25, 39, 4)
    assert len(level.walls) > 50 and level.id == "storey_01"
    assert [u.name for u in drawing.unit_polygons] == ["Flat 1", "Flat 2", "Flat 3", "Flat 4"]
    assert drawing.spatial.derived and [s.name for s in drawing.spatial.storeys] == ["Level 1"]


@pytest.mark.parametrize(
    ("kwargs", "method", "factor"),
    [
        ({"drawing_units": "mm"}, ScaleMethod.HEADER, 0.001),
        ({"drawing_units": "mm", "insunits": False}, ScaleMethod.INFERRED, 0.001),
        ({"drawing_units": "m", "insunits": False}, ScaleMethod.INFERRED, 1.0),
    ],
)
def test_scale_is_read_or_inferred(tmp_path: Path, kwargs: dict[str, Any], method: ScaleMethod, factor: float) -> None:
    scale = parse_dxf(build_sample_floor_dxf(tmp_path / "s.dxf", **kwargs)).scale
    assert (scale.method, scale.factor_to_m) == (method, factor)


def test_parser_rejects_dwg_and_empty_drawings(tmp_path: Path) -> None:
    with pytest.raises(DrawingParseError, match="convert"):
        parse_dxf(tmp_path / "plan.dwg")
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
    assert far.datum_xy == pytest.approx((near.datum_xy[0] + 1000.0, near.datum_xy[1] + 2500.0), abs=0.05)

    def rounded(drawing: Any) -> list[float]:  # noqa: ANN401
        walls = sorted(tuple(round(c, 2) for c in (*w.start, *w.end)) for w in drawing.plan.levels[0].walls)
        return [c for wall in walls for c in wall]

    assert rounded(far) == pytest.approx(rounded(near), abs=0.011)


def test_spawn_and_tour_stops_are_inside_rooms_and_eye_height(tmp_path: Path) -> None:
    artifacts = extract_drawing_spec(build_sample_floor_dxf(tmp_path / "t.dxf"), tmp_path / "ws")
    level = artifacts.rebased.plan.levels[0]
    play = build_playable(level, artifacts.spec)
    rooms = [Polygon(r.polygon) for r in level.rooms]
    assert any(r.contains(Point(play.spawn_position[0], play.spawn_position[2])) for r in rooms)
    assert 1 <= len(play.tour) <= 6
    assert all(
        any(r.contains(Point(s.position_xyz[0], s.position_xyz[2])) for r in rooms) and s.position_xyz[1] == 1.6
        for s in play.tour
    )
    assert [u.local_id for u in play.unit_shells] == [u.id for u in artifacts.spec.units_detected]


def test_doorways_are_cut_out_of_the_walls_so_floors_are_walkable(tmp_path: Path) -> None:
    level = rebase_to_datum(parse_dxf(build_sample_floor_dxf(tmp_path / "t.dxf"))).plan.levels[0]
    cut = split_walls_at_doors(level.walls, level.openings)
    assert cut != level.walls and split_walls_at_doors(level.walls, []) == level.walls
    for door in (o for o in level.openings if o.kind.value == "DOOR"):
        assert min(LineString([w.start, w.end]).distance(Point(door.position)) for w in cut) >= door.width / 2 - 0.01


def test_incomplete_drawings_are_rejected_with_the_exact_missing_pieces(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 6
    document.modelspace().add_line((0, 0), (8, 0), dxfattribs={"layer": "A-WALL"})
    document.modelspace().add_line((0, 0.2), (8, 0.2), dxfattribs={"layer": "A-WALL"})
    document.saveas(str(uploads(settings) / "bare.dxf"))
    with pytest.raises(PreflightFailedError) as raised:
        ingest(settings, job("t-bare", "bare.dxf"))
    message = str(raised.value)
    assert "enclosed rooms" in message and "dwelling outline" in message and "at least one door" in message
    assert "1 walls, 0 rooms found" in message


def test_one_dxf_upload_becomes_a_one_floor_walkable_building(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    result = ingest(settings, job("t-dxf", upload_dxf(settings, "only.dxf")))
    assert result.status == "READY" and result.bake_status == "REALTIME"
    assert result.building is not None and result.building.name is None and result.building.source_format == "DXF"
    assert [(s.floor_number, s.height_m) for s in result.building.storeys] == [(1, 3.0)]
    assert result.unit_shells and {u.floor_number for u in result.unit_shells} == {1}
    manifest = manifest_of(settings, "t-dxf")
    assert len(manifest.levels) == 1 and manifest.version == "2"
    level = manifest.levels[0]
    assert level.tour and level.unit_shells and level.walls and level.wall_colliders
    assert level.glb_node == "storey_node_storey_01"
    assert manifest.lighting.sun.intensity > 0 and manifest.lighting.interior_lights
    assert manifest.assets["walkable_html"] == "walkable_showcase.html"
    assert {p.name for p in bundle_of(settings, "t-dxf").iterdir()} >= {
        "template_manifest.json", "floorplan.json", "hitl_override_patch.json", "lineage.json", "scene.glb",
        "walkable_showcase.html", "drawing_spec.md", "scene_plan.json",
    }  # fmt: skip
    assert result.manifest_path == f"tenants/{TENANT}/projects/{TOWER}/bundles/tpl_t-dxf/template_manifest.json"


def test_one_ifc_upload_becomes_a_multi_storey_walkable_building(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    result = ingest(settings, job("t-ifc", upload_ifc(settings, "aurelia.ifc")))
    assert result.status == "READY" and result.building is not None
    assert result.building.name == "Aurelia Residences" and result.building.schema_version == "IFC4"
    storeys = [(s.floor_number, s.label, s.elevation_m, s.height_m) for s in result.building.storeys]
    assert storeys == [(1, "Ground Floor", 0.0, 3.2), (2, "Floor 1", 3.2, 3.2)]
    assert sorted((u.local_id, u.floor_number) for u in result.unit_shells) == [("unit_01", 1), ("unit_02", 2)]

    manifest = manifest_of(settings, "t-ifc")
    assert manifest.source_format == "IFC" and [lv.floor_number for lv in manifest.levels] == [1, 2]
    assert [lv.glb_node for lv in manifest.levels] == ["storey_node_storey_01", "storey_node_storey_02"]
    assert all(lv.rooms and lv.walls and lv.spawn for lv in manifest.levels)

    glb = (bundle_of(settings, "t-ifc") / "scene.glb").read_bytes()
    scene = cast(trimesh.Scene, trimesh.load(io.BytesIO(glb), file_type="glb"))
    assert {"storey_node_storey_01", "storey_node_storey_02"} <= set(scene.graph.nodes)
    assert scene.bounds[1][1] >= 6.0
    data = runtime_data(settings, "t-ifc")
    assert [(f["id"], f["elevation_m"]) for f in data["floors"]] == [("storey_01", 0.0), ("storey_02", 3.2)]
    assert all(f["colliders"] and f["bounds"] for f in data["floors"])
    assert data["unit_codes"]["unit_02"] == {"storey_02": "A-201"}

    spec_md = (bundle_of(settings, "t-ifc") / "drawing_spec.md").read_text()
    assert "IfcBuildingStorey" in spec_md and "Qto_WallBaseQuantities" in spec_md and "Pset_WallCommon" in spec_md


def test_bake_key_tracks_content_only(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    name = upload_dxf(settings, "a.dxf")
    first = ingest(settings, job("t-1", name))
    again = ingest(settings, job("t-2", name))
    other = ingest(settings, job("t-3", upload_dxf(settings, "b.dxf", variant="penthouse")))
    assert first.bake_input_sha256 == again.bake_input_sha256 != other.bake_input_sha256


def test_spoofed_and_unapproved_uploads_fail_before_any_work(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    build_sample_floor_dxf(uploads(settings) / "plan.ifc")
    with pytest.raises(SourceValidationError, match="content is a DXF file"):
        ingest(settings, job("t-spoof", "plan.ifc"))
    (uploads(settings) / "mesh.obj").write_text("v 0 0 0\n")
    with pytest.raises(SourceValidationError, match="not an approved source format"):
        ingest(settings, job("t-obj", "mesh.obj"))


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

    async def fake_post(_settings: Settings, _job: BuildingIngestJob, completion: TemplateCompletion, **_: Any) -> bool:  # noqa: ANN401
        captured.append(completion)
        return True

    monkeypatch.setattr(worker, "post_completion", fake_post)
    monkeypatch.setattr("strataiq_studio.tower.ingest.get_llm_provider", lambda _settings: ScriptedLlm(DRAWING_SCRIPTS))
    asyncio.run(worker.handle_job_message(job("t-ok", upload_ifc(settings, "ok.ifc")).model_dump_json(), settings))
    asyncio.run(worker.handle_job_message(job("t-missing", "missing.dxf").model_dump_json(), settings))
    asyncio.run(worker.handle_job_message("{not json", settings))
    asyncio.run(worker.handle_job_message('{"job_type": "FLOOR_TEMPLATE_INGEST"}', settings))
    assert [c.status for c in captured] == ["READY", "FAILED"]
    assert captured[0].building is not None and len(captured[0].building.storeys) == 2
    assert captured[1].error and "missing.dxf" in captured[1].error


def test_a_missing_claude_binary_fails_the_job_with_the_exact_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = settings_for(tmp_path, claude_cli_bin="/nonexistent/claude")
    captured: list[TemplateCompletion] = []

    async def fake_post(_settings: Settings, _job: BuildingIngestJob, completion: TemplateCompletion, **_: Any) -> bool:  # noqa: ANN401
        captured.append(completion)
        return True

    monkeypatch.setattr(worker, "post_completion", fake_post)
    asyncio.run(worker.handle_job_message(job("t-x", upload_dxf(settings, "x.dxf")).model_dump_json(), settings))
    assert captured[0].status == "FAILED"
    assert captured[0].error and "spatial_architect" in captured[0].error and "/nonexistent/claude" in captured[0].error


@pytest.mark.parametrize("name", ["template_manifest", "building_manifest"])
def test_committed_schemas_match_the_models(name: str) -> None:
    model = TemplateManifest if name == "template_manifest" else BuildingManifest
    committed = json.loads((CONTRACTS_DIR / f"{name}.schema.json").read_text())
    assert committed == json.loads(json.dumps(model.model_json_schema(), sort_keys=True))


def test_the_backends_building_manifest_validates_against_the_shared_contract() -> None:
    raw = json.loads((Path(__file__).parent / "fixtures" / "building_manifest.json").read_text())
    jsonschema.validate(raw, json.loads((CONTRACTS_DIR / "building_manifest.schema.json").read_text()))
    manifest = BuildingManifest.model_validate(raw)
    assert [s.status for s in manifest.slots] == ["READY", "READY"]
    assert manifest.slots[1].units[0].unit_code == unit_code("A", 2, 1)
    assert [s.z_elevation_m for s in manifest.slots] == [0.0, 3.2]
