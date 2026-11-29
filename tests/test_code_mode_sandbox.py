import hashlib
import time

import pytest

from strataiq_studio.code_mode import CodeModeSandbox, StrataSceneSDK
from strataiq_studio.code_mode.sdk import SDK_METHODS
from strataiq_studio.models import FloorPlan


@pytest.fixture
def sdk(floorplan: FloorPlan) -> StrataSceneSDK:
    instance = StrataSceneSDK(floorplan)
    instance.bind("material_specifier", "step-01-material_specifier")
    return instance


@pytest.fixture
def sandbox() -> CodeModeSandbox:
    return CodeModeSandbox(timeout_secs=0.5, max_trace_events=50_000)


@pytest.mark.parametrize(
    "script",
    [
        "import os",
        "from os import path",
        "x = open('/etc/passwd')",
        "x = ().__class__.__subclasses__()",
        "x = sdk.__class__",
        "eval('1')",
        "exec('x = 1')",
        "x = getattr(sdk, 'place_asset')",
        "x = compile('1', 'f', 'eval')",
        "with sdk as s:\n    pass",
        "try:\n    x = 1\nexcept Exception:\n    pass",
        "def f():\n    pass",
        "async def f():\n    pass",
        "x = lambda: 1",
        "x = 2 ** 8",
        "x = 99999999999",
        "x = f'{sdk.__dict__}'",
        "x = '{0.__class__}'.format(sdk)",
        "x = globals()",
        "x = __builtins__",
    ],
)
def test_ast_blocks_unsafe_scripts(sandbox: CodeModeSandbox, sdk: StrataSceneSDK, script: str) -> None:
    result = sandbox.execute(script, sdk)
    assert result.ast_valid is False
    assert result.success is False
    assert result.mutations_applied == 0
    assert result.error


def test_namespace_has_no_leaked_modules(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    result = sandbox.execute("print(os)", sdk)
    assert result.ast_valid is True
    assert result.success is False
    assert "NameError" in (result.error or "")


def test_infinite_loop_times_out(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    started = time.monotonic()
    result = sandbox.execute("while True:\n    pass", sdk)
    assert result.success is False
    assert "sandbox limit" in (result.error or "")
    assert time.monotonic() - started < 3


def test_instruction_cap_stops_runaway_loops(sdk: StrataSceneSDK) -> None:
    tight = CodeModeSandbox(timeout_secs=30, max_trace_events=2_000)
    result = tight.execute("total = 0\nfor i in range(1000000):\n    total += i", sdk)
    assert result.success is False
    assert "instruction cap" in (result.error or "")


def test_scripts_cannot_swallow_limit_errors(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    result = sandbox.execute("while True:\n    x = [i for i in range(10)]", sdk)
    assert result.success is False


def test_valid_sdk_loop_mutates_and_tags_provenance(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    script = (
        "targets = [('floors', 'IfcSlab', 'oak_engineered'), ('facade', 'IfcWall', 'warm_grey_plaster')]\n"
        "for target, surface, preset in targets:\n"
        "    print(sdk.assign_material(target, surface, preset)['ok'])\n"
    )
    result = sandbox.execute(script, sdk)
    assert result.success is True
    assert result.mutations_applied == 2
    assert result.sdk_calls_count == 2
    assert result.stdout_logs == ["True", "True"]
    assert result.script_sha256 == hashlib.sha256(script.encode()).hexdigest()
    bindings = sdk.patch.material_bindings
    assert {b.persona_id for b in bindings} == {"material_specifier"}
    assert {b.lineage_step_id for b in bindings} == {"step-01-material_specifier"}


def test_material_ontology_guardrail_records_structured_rejection(
    sandbox: CodeModeSandbox, sdk: StrataSceneSDK
) -> None:
    result = sandbox.execute("print(sdk.assign_material('facade', 'IfcWall', 'clear_glass'))", sdk)
    assert result.success is True
    assert result.mutations_applied == 0
    rejection = result.guardrail_rejections[0]
    assert rejection.reason == "MATERIAL_ONTOLOGY"
    assert rejection.persona_id == "material_specifier"
    assert rejection.method == "assign_material"
    assert sdk.patch.material_bindings == []


def test_water_on_slab_and_unknown_preset_rejected(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    result = sandbox.execute(
        "sdk.assign_material('floors', 'IfcSlab', 'reflecting_water')\n"
        "sdk.assign_material('floors', 'IfcSlab', 'nope')",
        sdk,
    )
    assert [r.reason for r in result.guardrail_rejections] == ["MATERIAL_ONTOLOGY", "UNKNOWN_PRESET"]


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        ("'living', 'coffee_table', 0.6, 2.0, 0", "SPATIAL_WALL_COLLISION"),
        ("'living', 'coffee_table', 3.9, 0.8, 0", "SPATIAL_DOOR_CLEARANCE"),
        ("'living', 'sofa_3_seater', 0.5, 2.0, 0", "SPATIAL_OUT_OF_ROOM"),
        ("'ghost', 'sofa_3_seater', 2.5, 2.0, 0", "UNKNOWN_ROOM"),
        ("'living', 'throne', 2.5, 2.0, 0", "UNKNOWN_ASSET"),
        ("'living', 'sofa_3_seater', 'a', 2.0, 0", "BAD_ARGUMENT"),
    ],
)
def test_spatial_guardrails_reject_bad_placements(
    sandbox: CodeModeSandbox, floorplan: FloorPlan, args: str, reason: str
) -> None:
    staging_sdk = StrataSceneSDK(floorplan)
    staging_sdk.bind("staging_specialist", "step-04-staging_specialist")
    result = sandbox.execute(f"sdk.place_asset({args})", staging_sdk)
    assert [r.reason for r in result.guardrail_rejections] == [reason]
    assert staging_sdk.patch.staging_assets == []


def test_valid_placement_then_overlap_rejected(sandbox: CodeModeSandbox, floorplan: FloorPlan) -> None:
    staging_sdk = StrataSceneSDK(floorplan)
    staging_sdk.bind("staging_specialist", "step-04-staging_specialist")
    result = sandbox.execute(
        "sdk.place_asset('living', 'sofa_3_seater', 2.5, 2.0, 0)\n"
        "sdk.place_asset('living', 'coffee_table', 2.5, 2.2, 0)",
        staging_sdk,
    )
    assert result.mutations_applied == 1
    assert [r.reason for r in result.guardrail_rejections] == ["SPATIAL_ASSET_OVERLAP"]
    assert staging_sdk.patch.staging_assets[0].persona_id == "staging_specialist"


def test_persona_cannot_call_methods_outside_its_allowlist(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    result = sandbox.execute(
        "sdk.set_lighting('studio_soft', 45, 180, 3500, 1.0)", sdk, allowed_methods=frozenset({"assign_material"})
    )
    assert result.success is False
    assert "not available to this persona" in (result.error or "")
    assert sdk.patch.lighting_rig is None


def test_lighting_and_camera_ranges(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    result = sandbox.execute(
        "sdk.set_lighting('studio_soft', 120, 180, 3500, 1.0)\n"
        "sdk.set_lighting('studio_soft', 45, 180, 3500, 1.0)\n"
        "sdk.set_camera_tour([20, 1.6, 20], [])\n"
        "sdk.set_camera_tour([1.5, 1.6, 1.5], [])",
        sdk,
    )
    assert [r.reason for r in result.guardrail_rejections] == ["LIGHTING_RANGE", "CAMERA_OUT_OF_BOUNDS"]
    assert result.mutations_applied == 2


def test_every_sdk_method_is_exposed() -> None:
    assert {
        "get_scene_summary", "list_materials", "list_staging_assets", "assign_material",
        "set_lighting", "place_asset", "set_camera_tour", "get_drawing", "configure_geometry",
        "set_viewer_experience", "set_ambient_mood",
    } == SDK_METHODS  # fmt: skip


def test_runtime_errors_do_not_escape(sandbox: CodeModeSandbox, sdk: StrataSceneSDK) -> None:
    result = sandbox.execute("x = 1 / 0", sdk)
    assert result.success is False
    assert "ZeroDivisionError" in (result.error or "")
