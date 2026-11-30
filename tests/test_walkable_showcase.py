import io
import json
import re
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import trimesh

from strataiq_studio.code_mode.sandbox import CodeModeSandbox
from strataiq_studio.code_mode.sdk import StrataSceneSDK
from strataiq_studio.geometry.compiler import CompiledScene, compile_scene
from strataiq_studio.geometry.lighting import LightingSpec, resolve_lighting
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.geometry.viewer_config import AmbientMood, ViewerExperienceConfig
from strataiq_studio.ingestion.extract import SpecArtifacts, extract_drawing_spec
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.models import FloorPlan, HitlOverridePatch, LightingRig, StagingAsset
from strataiq_studio.webview.exporter import (
    build_runtime_data,
    export_walkable_showcase,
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
    return extract_drawing_spec(dxf, root / "ws")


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


def test_every_mesh_carries_unit_normals_for_lighting_and_ambient_occlusion(scene: CompiledScene) -> None:
    loaded = load_scene(scene)
    for name, geometry in loaded.geometry.items():
        normals = np.asarray(geometry.vertex_normals)
        assert normals.shape == geometry.vertices.shape, name
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3), name
    gltf = scene.glb
    assert b'"NORMAL"' in gltf[: gltf.index(b"BIN")]


def test_doors_are_cut_out_of_the_walls(artifacts: SpecArtifacts, scene: CompiledScene) -> None:
    door = next(o for o in artifacts.spec.openings if o.kind == "DOOR")
    loaded = load_scene(scene)
    solids = [g for n, g in loaded.geometry.items() if n.startswith("wall_")]
    point = np.array([door.position[0], 1.0, door.position[1]])
    assert not any(g.contains([point])[0] for g in solids if g.is_watertight)


RIG = LightingRig(
    hdri_preset="studio_soft", sun_elevation_deg=40.0, sun_azimuth_deg=200.0, room_light_kelvin=3500, exposure=1.0
)


def lighting_for(artifacts: SpecArtifacts, scene: CompiledScene) -> LightingSpec:
    return resolve_lighting(RIG, AmbientMood.WARM, artifacts.spec, (scene.bounds_min, scene.bounds_max), 2.7)


def test_compiled_geometry_is_unlit_pbr_with_the_designed_materials(scene: CompiledScene) -> None:
    unbaked = load_scene(scene)
    wall = next(g for n, g in unbaked.geometry.items() if n.startswith("wall_"))
    assert wall.visual.kind == "texture"
    assert wall.visual.material.baseColorFactor is not None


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
        tmp_path,
        artifacts.spec,
        scene,
        config,
        HitlOverridePatch(),
        lighting_for(artifacts, scene),
        {},
    )
    html = paths["walkable_html"].read_text(encoding="utf-8")
    assert not re.findall(r'(?:src|href)=["\']?https?://', html) and "<link" not in html
    assert "Content-Security-Policy" in html and "connect-src 'none'" in html and "default-src 'none'" in html
    assert html.count("<script") == 2 and paths["scene_glb"].read_bytes() == scene.glb
    data = json.loads(re.search(r'id="strataiq-data">(.*?)</script>', html, re.S).group(1))  # type: ignore[union-attr]
    assert data["config"]["ambient_mood"] == "GOLDEN_HOUR" and len(data["floors"]) == 1 and data["tour"]
    assert data["floors"][0]["node"] == "storey_node_storey_01" and data["floors"][0]["colliders"]
    assert data["manifest"]["spawn"]["floor"] == "storey_01" and data["tour"][0]["floor"] == "storey_01"
    assert data["lighting"]["sun"]["intensity"] > 0 and data["lighting"]["shadow"]["map_size"] == 2048


def test_html_escapes_hostile_text(artifacts: SpecArtifacts, scene: CompiledScene) -> None:
    config = ViewerExperienceConfig.model_validate({"welcome": {"title": "Fine & dandy"}})
    data = build_runtime_data(
        artifacts.spec, scene, config, HitlOverridePatch(), lighting_for(artifacts, scene), {}
    )
    data["config"]["welcome"]["title"] = "</script><img src=x onerror=alert(1)>"
    html = render_html(data, "<b>x</b>")
    assert "</script><img" not in html and "<title>bxb</title>" in html


def test_walkers_can_pass_through_doors_but_not_walls(artifacts: SpecArtifacts) -> None:
    colliders = walk_colliders(artifacts.spec, "storey_01")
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
