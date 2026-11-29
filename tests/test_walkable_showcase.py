import io
import json
import re
import stat
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import trimesh

from strataiq_studio.code_mode.sandbox import CodeModeSandbox
from strataiq_studio.code_mode.sdk import StrataSceneSDK
from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.geometry.blender_bake import bake_with_blender
from strataiq_studio.geometry.compiler import CompiledScene, compile_scene
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.geometry.viewer_config import AmbientMood, ViewerExperienceConfig
from strataiq_studio.ingestion.dwg_dxf_to_markdown import SpecArtifacts, convert_drawing_to_spec
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.models import FloorPlan, HitlOverridePatch, LightingRig, StagingAsset
from strataiq_studio.webview.exporter import (
    build_runtime_data,
    export_walkable_showcase,
    floors_for_range,
    render_html,
    walk_colliders,
)


def viewer_config(artifacts: SpecArtifacts, mood: AmbientMood = AmbientMood.NEUTRAL) -> ViewerExperienceConfig:
    room = artifacts.spec.rooms[0]
    return ViewerExperienceConfig.model_validate(
        {
            "welcome": {"title": "Welcome", "subtitle": "Home", "body": "Walk the space."},
            "ambient_mood": mood.value,
            "tour_stops": [{"id": "a", "label": room.name.title(), "narration": "A room.", "room_id": room.id}],
        }
    )


def load_scene(scene: CompiledScene) -> trimesh.Scene:
    return cast(trimesh.Scene, trimesh.load(io.BytesIO(scene.glb), file_type="glb"))


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> SpecArtifacts:
    root = tmp_path_factory.mktemp("showcase")
    dxf = build_sample_floor_dxf(root / "plan.dxf", variant="2bhk")
    return convert_drawing_to_spec(dxf, root / "ws")


@pytest.fixture(scope="module")
def scene(artifacts: SpecArtifacts) -> CompiledScene:
    return compile_scene(artifacts.spec, GeometryPlan(), HitlOverridePatch())


def test_glb_is_valid_and_matches_the_drawing(artifacts: SpecArtifacts, scene: CompiledScene) -> None:
    loaded = load_scene(scene)
    names = set(loaded.geometry)
    assert any(n.startswith("wall_") for n in names) and any(n.startswith("floor_") for n in names)
    assert any(n.startswith("ceiling_") for n in names) and "pick_unit_01" in names
    assert sum(n.startswith("glass_") for n in names) == sum(o.kind == "WINDOW" for o in artifacts.spec.openings)
    low, high = np.array(scene.bounds_min), np.array(scene.bounds_max)
    assert low[0] == pytest.approx(artifacts.spec.frame.bounds_min[0], abs=0.01)
    assert high[2] == pytest.approx(artifacts.spec.frame.bounds_max[1], abs=0.01)
    assert low[1] == pytest.approx(-0.15, abs=1e-3) and high[1] == pytest.approx(2.82, abs=1e-3)


def test_doors_are_cut_out_of_the_walls(artifacts: SpecArtifacts, scene: CompiledScene) -> None:
    door = next(o for o in artifacts.spec.openings if o.kind == "DOOR")
    loaded = load_scene(scene)
    solids = [g for n, g in loaded.geometry.items() if n.startswith("wall_")]
    point = np.array([door.position[0], 1.0, door.position[1]])
    assert not any(g.contains([point])[0] for g in solids if g.is_watertight)


RIG = LightingRig(
    hdri_preset="studio_soft", sun_elevation_deg=40.0, sun_azimuth_deg=200.0, room_light_kelvin=3500, exposure=1.0
)


def test_compiled_geometry_is_unlit_pbr_and_blender_bakes_it(scene: CompiledScene, fake_blender: Path) -> None:
    unbaked = load_scene(scene)
    wall = next(g for n, g in unbaked.geometry.items() if n.startswith("wall_"))
    assert wall.visual.kind == "texture"
    baked = bake_with_blender(scene.glb, RIG)
    loaded = cast(trimesh.Scene, trimesh.load(io.BytesIO(baked), file_type="glb"))
    floor = next(g for n, g in loaded.geometry.items() if n.startswith("floor_"))
    assert floor.visual.kind == "vertex"


def test_missing_or_failing_blender_is_a_loud_failure(
    scene: CompiledScene, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BLENDER_BIN", str(tmp_path / "absent"))
    monkeypatch.setattr("strataiq_studio.geometry.blender_bake.BLENDER_MACOS_PATH", str(tmp_path / "absent-app"))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(PipelineExecutionError, match="headless Blender was not found"):
        bake_with_blender(scene.glb, RIG)
    failing = tmp_path / "failing_blender.py"
    failing.write_text(f"#!{sys.executable}\nimport sys\nsys.stderr.write('bpy exploded')\nsys.exit(3)\n")
    failing.chmod(failing.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("BLENDER_BIN", str(failing))
    with pytest.raises(PipelineExecutionError, match="exit code 3") as raised:
        bake_with_blender(scene.glb, RIG)
    assert "bpy exploded" in str(raised.value)
    silent = tmp_path / "silent_blender.py"
    silent.write_text(
        f"#!{sys.executable}\nimport sys, shutil\nshutil.copy(sys.argv[sys.argv.index('--')+1], sys.argv[sys.argv.index('--')+2])\n"
    )
    silent.chmod(silent.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("BLENDER_BIN", str(silent))
    with pytest.raises(PipelineExecutionError, match="without baked vertex colours"):
        bake_with_blender(scene.glb, RIG)


def test_staging_and_materials_reach_the_model(artifacts: SpecArtifacts) -> None:
    room = next(r for r in artifacts.spec.rooms if "LIVING" in r.name.upper())
    patch = HitlOverridePatch(
        staging_assets=[
            StagingAsset(room_id=room.id, asset_id="sofa_3_seater", position_xz=room.centroid, rotation_deg=0.0)
        ]
    )
    result = compile_scene(artifacts.spec, GeometryPlan(), patch)
    assert any(n.startswith("furn_") for n in result.mesh_names)


def test_geometry_plan_ranges_are_enforced() -> None:
    from strataiq_studio.errors import GuardrailViolationError  # noqa: PLC0415
    from strataiq_studio.geometry.plan import validate_geometry_plan  # noqa: PLC0415

    with pytest.raises(GuardrailViolationError):
        validate_geometry_plan(GeometryPlan(wall_height_m=2.3, door_height_m=2.25))


def sdk_for(artifacts: SpecArtifacts) -> StrataSceneSDK:
    plan = FloorPlan.model_validate({**json.loads(artifacts.floorplan_path.read_text()), "drawing_spec": None})
    return StrataSceneSDK(plan, drawing=artifacts.spec)


def test_sdk_accepts_a_valid_viewer_experience_and_mood(artifacts: SpecArtifacts) -> None:
    sdk, sandbox = sdk_for(artifacts), CodeModeSandbox()
    room = artifacts.spec.rooms[0].id
    code = (
        "d = sdk.get_drawing()\n"
        "sdk.configure_geometry(2.8, 2.1, 0.9, 2.1, True)\n"
        f"sdk.set_viewer_experience({{'welcome': {{'title': 'Hi', 'subtitle': 'S', 'body': 'B'}}, "
        f"'tour_stops': [{{'id': 'a', 'label': 'L', 'narration': 'N', 'room_id': '{room}'}}], "
        "'unit_hotspots': [{'local_id': 'unit_01', 'title': 'T', 'blurb': 'B', 'accent_hex': '#aa8844'}]})\n"
        "sdk.set_ambient_mood('WARM')\n"
    )
    result = sandbox.execute(code, sdk)
    assert result.success and not result.guardrail_rejections, result.error
    assert sdk.geometry.wall_height_m == 2.8 and sdk.ambient_mood is AmbientMood.WARM
    assert sdk.viewer_config is not None and sdk.viewer_config.ambient_mood is AmbientMood.WARM


@pytest.mark.parametrize(
    "config",
    [
        {"welcome": {"title": "<script>alert(1)</script>"}},
        {"welcome": {"title": "ok"}, "tour_stops": [{"id": "a", "label": "x", "room_id": "ghost"}]},
        {"welcome": {"title": "ok"}, "unit_hotspots": [{"local_id": "unit_01", "title": "x", "accent_hex": "red"}]},
        {"welcome": {"title": "ok"}, "unit_hotspots": [{"local_id": "nope", "title": "x"}]},
        {"welcome": {"title": "x" * 500}},
    ],
)
def test_sdk_rejects_bad_viewer_configs(artifacts: SpecArtifacts, config: dict[str, object]) -> None:
    sdk = sdk_for(artifacts)
    result = sdk.set_viewer_experience(config)
    assert result["ok"] is False and sdk.viewer_config is None


def test_sdk_rejects_unknown_moods_and_bad_geometry(artifacts: SpecArtifacts) -> None:
    sdk = sdk_for(artifacts)
    assert sdk.set_ambient_mood("NEON")["ok"] is False
    assert sdk.configure_geometry(2.3, 2.25, 0.9, 2.1)["ok"] is False


def test_html_is_self_contained_and_safe(tmp_path: Path, artifacts: SpecArtifacts, scene: CompiledScene) -> None:
    config = viewer_config(artifacts, AmbientMood.GOLDEN_HOUR)
    paths = export_walkable_showcase(
        tmp_path, artifacts.spec, scene, config, HitlOverridePatch(), floors_for_range(1, 3)
    )
    html = paths["walkable_html"].read_text(encoding="utf-8")
    assert not re.findall(r'(?:src|href)=["\']?https?://', html) and "<link" not in html
    assert "Content-Security-Policy" in html and "connect-src 'none'" in html and "default-src 'none'" in html
    assert html.count("<script") == 2 and paths["scene_glb"].read_bytes() == scene.glb
    data = json.loads(re.search(r'id="strataiq-data">(.*?)</script>', html, re.S).group(1))  # type: ignore[union-attr]
    assert data["config"]["ambient_mood"] == "GOLDEN_HOUR" and len(data["floors"]) == 3 and data["tour"]


def test_html_escapes_hostile_text(artifacts: SpecArtifacts, scene: CompiledScene) -> None:
    config = ViewerExperienceConfig.model_validate({"welcome": {"title": "Fine & dandy"}})
    data = build_runtime_data(artifacts.spec, scene, config, HitlOverridePatch(), floors_for_range(1, 1))
    data["config"]["welcome"]["title"] = "</script><img src=x onerror=alert(1)>"
    html = render_html(data, "<b>x</b>")
    assert "</script><img" not in html and "<title>bxb</title>" in html


def test_walkers_can_pass_through_doors_but_not_walls(artifacts: SpecArtifacts) -> None:
    colliders = walk_colliders(artifacts.spec)
    full = sum(w.length_m for w in artifacts.spec.walls)
    blocked = sum(((c["x1"] - c["x0"]) ** 2 + (c["z1"] - c["z0"]) ** 2) ** 0.5 for c in colliders)
    doors = sum(o.width_m for o in artifacts.spec.openings if o.kind == "DOOR" and o.host_wall_id)
    assert blocked == pytest.approx(full - doors, abs=0.1)


def test_sandbox_blocks_bpy_os_and_cross_persona_methods(artifacts: SpecArtifacts) -> None:
    sdk, sandbox = sdk_for(artifacts), CodeModeSandbox()
    for code in ("import bpy", "import os", "from subprocess import run", "open('/etc/passwd')", "__import__('os')"):
        result = sandbox.execute(code, sdk)
        assert result.success is False, code
    lighting_only = frozenset({"get_scene_summary", "set_lighting", "set_ambient_mood"})
    denied = sandbox.execute("sdk.set_viewer_experience({})", sdk, lighting_only)
    assert denied.success is False and "not available" in (denied.error or "")
    assert sdk.viewer_config is None
