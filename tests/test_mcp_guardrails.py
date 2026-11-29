import asyncio
import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from strataiq_studio.ai_design.base import AiDesignStatus
from strataiq_studio.ai_design.gemini_cli_adapter import GeminiCliAdapter
from strataiq_studio.constants import FLOORPLAN_FILENAME, HITL_PATCH_FILENAME
from strataiq_studio.contracts import load_schema, validate_against_contract
from strataiq_studio.mcp_server.server import ArtDirectorService
from strataiq_studio.models import AgentProvider, HitlOverridePatch

FLOORPLAN = {
    "units": "meters",
    "origin_rebased": True,
    "levels": [
        {
            "id": "L0",
            "elevation": 0.0,
            "walls": [
                {"start": [0, 0], "end": [5, 0], "thickness": 0.2, "height": 2.8},
                {"start": [5, 0], "end": [5, 4], "thickness": 0.2, "height": 2.8},
                {"start": [5, 4], "end": [0, 4], "thickness": 0.2, "height": 2.8},
                {"start": [0, 4], "end": [0, 0], "thickness": 0.2, "height": 2.8},
            ],
            "openings": [{"id": "D1", "kind": "DOOR", "position": [4.5, 0], "width": 0.9}],
            "rooms": [{"id": "living", "name": "Living", "polygon": [[0, 0], [5, 0], [5, 4], [0, 4]]}],
        }
    ],
}


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    (tmp_path / FLOORPLAN_FILENAME).write_text(json.dumps(FLOORPLAN))
    return tmp_path


@pytest.fixture
def service(job_dir: Path) -> ArtDirectorService:
    return ArtDirectorService(job_dir)


def test_glass_on_structural_wall_is_rejected(service: ArtDirectorService, job_dir: Path) -> None:
    result = service.assign_material_preset("wall_1", "IfcWall", "clear_glass")
    assert result["ok"] is False
    assert result["error"].startswith("GUARDRAIL_REJECTED")
    assert not (job_dir / HITL_PATCH_FILENAME).exists()


def test_water_on_slab_is_rejected(service: ArtDirectorService) -> None:
    assert service.assign_material_preset("slab_1", "IfcSlab", "reflecting_water")["ok"] is False


def test_valid_material_binding_is_written(service: ArtDirectorService, job_dir: Path) -> None:
    assert service.assign_material_preset("slab_1", "IfcSlab", "oak_engineered")["ok"] is True
    patch = HitlOverridePatch.model_validate_json((job_dir / HITL_PATCH_FILENAME).read_text())
    assert patch.material_bindings[0].preset_id == "oak_engineered"
    validate_against_contract("hitl_override_patch", patch.model_dump(mode="json"))


def test_asset_clipping_wall_is_rejected(service: ArtDirectorService) -> None:
    assert service.place_staging_asset("living", "sofa_3_seater", 0.5, 2.0, 0.0)["ok"] is False


def test_asset_blocking_door_is_rejected(service: ArtDirectorService) -> None:
    assert service.place_staging_asset("living", "coffee_table", 4.4, 0.8, 0.0)["ok"] is False


def test_valid_placement_is_accepted_and_overlap_rejected(service: ArtDirectorService) -> None:
    assert service.place_staging_asset("living", "sofa_3_seater", 2.5, 2.0, 0.0)["ok"] is True
    assert service.place_staging_asset("living", "coffee_table", 2.5, 2.2, 0.0)["ok"] is False


def test_camera_spawn_outside_bounds_is_rejected(service: ArtDirectorService) -> None:
    assert service.set_camera_waypoints([20.0, 1.6, 20.0], [])["ok"] is False
    assert service.set_camera_waypoints([2.0, 1.6, 2.0], [])["ok"] is True


def test_lighting_out_of_range_is_rejected(service: ArtDirectorService) -> None:
    assert service.configure_lighting_rig("studio_soft", 120.0, 90.0, 3500, 1.0)["ok"] is False
    assert service.configure_lighting_rig("studio_soft", 45.0, 90.0, 3500, 1.0)["ok"] is True


def test_patch_model_matches_schema_fields() -> None:
    assert set(HitlOverridePatch.model_fields) == set(load_schema("hitl_override_patch")["properties"])


def _fake_gemini(directory: Path, body: str) -> str:
    script = directory / "fake_gemini.py"
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_gemini_adapter_parses_jsonl_stream(job_dir: Path, tmp_path: Path) -> None:
    binary = _fake_gemini(
        tmp_path,
        """
        import json
        for event in [
            {"type": "init", "model": "gemini-test"},
            {"type": "tool_use", "tool_name": "assign_material_preset"},
            {"type": "tool_result", "status": "success", "output": "GUARDRAIL_REJECTED: nope"},
            {"type": "result", "status": "success"},
        ]:
            print(json.dumps(event))
        """,
    )
    result = asyncio.run(GeminiCliAdapter(binary, 10, tmp_path).run_design_pass(job_dir, "brief"))
    assert result.status is AiDesignStatus.COMPLETED
    assert (result.model_id, result.tool_call_count, result.guardrail_rejections_count) == ("gemini-test", 1, 1)
    patch = HitlOverridePatch.model_validate_json((job_dir / HITL_PATCH_FILENAME).read_text())
    assert patch.ai_design_audit is not None
    assert patch.ai_design_audit.provider is AgentProvider.GEMINI_CLI
    assert patch.ai_design_audit.human_approved is False


def test_gemini_adapter_timeout_falls_back_to_defaults(job_dir: Path, tmp_path: Path) -> None:
    binary = _fake_gemini(tmp_path, "import time\ntime.sleep(30)\n")
    result = asyncio.run(GeminiCliAdapter(binary, 1, tmp_path).run_design_pass(job_dir, "brief"))
    assert result.status is AiDesignStatus.FALLBACK_DEFAULTS
    assert result.error is not None
    assert HitlOverridePatch.model_validate_json((job_dir / HITL_PATCH_FILENAME).read_text()).lighting_rig


@pytest.mark.parametrize("code", [1, 42, 53])
def test_gemini_adapter_exit_codes_fall_back(job_dir: Path, tmp_path: Path, code: int) -> None:
    binary = _fake_gemini(tmp_path, f"import sys\nsys.exit({code})\n")
    result = asyncio.run(GeminiCliAdapter(binary, 10, tmp_path).run_design_pass(job_dir, "brief"))
    assert result.status is AiDesignStatus.FALLBACK_DEFAULTS


def test_missing_binary_falls_back(job_dir: Path, tmp_path: Path) -> None:
    result = asyncio.run(GeminiCliAdapter("/nonexistent/gemini", 5, tmp_path).run_design_pass(job_dir, "b"))
    assert result.status is AiDesignStatus.FALLBACK_DEFAULTS
