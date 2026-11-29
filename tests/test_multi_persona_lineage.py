import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from strataiq_studio.agents.models import DesignJobContext, DesignRunResult
from strataiq_studio.agents.orchestrator import DesignOrchestrator
from strataiq_studio.constants import HITL_PATCH_FILENAME, LINEAGE_FILENAME
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.lineage.tracker import patch_design_sha256, record_compiled_glb, record_human_signoff, sha256_json
from strataiq_studio.models import HitlOverridePatch, LightingRig
from support import GOOD_SCRIPTS, LIGHTING, NOOP, STAGING_BAD, STAGING_GOOD, FailingLlm, ScriptedLlm

PERSONA_IDS = {"spatial_architect", "material_specifier", "lighting_director", "staging_specialist", "design_critic"}


def make_ctx(job_dir: Path, tenant_id: str = "tenant-a") -> DesignJobContext:
    return DesignJobContext(
        job_id="job-1", tenant_id=tenant_id, project_id="proj-1", job_dir=job_dir,
        brief="Warm modern apartment", source_drawing_sha256="a" * 64, policy_snapshot={"agent_provider": "GEMINI_CLI"},
    )  # fmt: skip


def run(orchestrator: DesignOrchestrator, ctx: DesignJobContext) -> DesignRunResult:
    return asyncio.run(orchestrator.run(ctx))


def load_patch(job_dir: Path) -> HitlOverridePatch:
    return HitlOverridePatch.model_validate_json((job_dir / HITL_PATCH_FILENAME).read_text())


def test_five_personas_end_to_end(job_dir: Path) -> None:
    llm = ScriptedLlm(GOOD_SCRIPTS)
    result = run(DesignOrchestrator(llm), make_ctx(job_dir))

    assert result.critic is not None
    assert result.critic.approved is True
    assert result.critic.overall == 1.0

    patch = load_patch(job_dir)
    validate_against_contract("hitl_override_patch", patch.model_dump(mode="json"))
    assert len(patch.material_bindings) == 3
    assert patch.lighting_rig is not None
    assert [asset.asset_id for asset in patch.staging_assets] == ["sofa_3_seater"]
    assert [w.id for w in patch.camera_waypoints] == ["spawn", "w1", "w2"]
    assert {b.persona_id for b in patch.material_bindings} == {"material_specifier"}
    assert patch.lighting_rig.persona_id == "lighting_director"
    assert all(w.lineage_step_id and w.lineage_step_id.endswith("spatial_architect") for w in patch.camera_waypoints)

    audit = patch.ai_design_audit
    assert audit is not None
    assert audit.human_approved is False
    assert audit.code_mode_enabled is True
    assert audit.critic_score == 1.0
    assert {s.persona_id for s in audit.persona_summaries} == PERSONA_IDS
    assert audit.model_id == "mock-model"


def test_lineage_hashes_are_content_addressed(job_dir: Path) -> None:
    result = run(DesignOrchestrator(ScriptedLlm(GOOD_SCRIPTS)), make_ctx(job_dir))
    lineage = json.loads((job_dir / LINEAGE_FILENAME).read_text())
    patch = load_patch(job_dir)

    assert lineage["lineage_version"] == "1.0"
    assert (lineage["job_id"], lineage["tenant_id"], lineage["project_id"]) == ("job-1", "tenant-a", "proj-1")
    assert lineage["inputs"]["source_drawing_sha256"] == "a" * 64
    assert lineage["inputs"]["canonical_floorplan_sha256"] == sha256_json(
        json.loads((job_dir / "floorplan.json").read_text())
    )
    assert lineage["inputs"]["policy_snapshot_sha256"] == sha256_json({"agent_provider": "GEMINI_CLI"})
    assert lineage["outputs"]["hitl_override_patch_sha256"] == patch_design_sha256(patch)
    assert lineage["outputs"]["compiled_glb_sha256"] is None
    assert lineage["human_signoff"] == {"approved": False, "operator_id": None, "human_override_diff_sha256": None}

    scripted = [s for s in lineage["agent_steps"] if s["persona_id"] != "design_critic"]
    assert len(scripted) == 4
    for step in scripted:
        assert hashlib.sha256(step["code_script_text"].encode()).hexdigest() == step["code_script_sha256"]
        assert step["provider"] == "GEMINI_CLI"
        assert step["sdk_calls_count"] >= 1
    assert {s["persona_id"] for s in lineage["agent_steps"]} == PERSONA_IDS
    assert patch.ai_design_audit is not None
    assert patch.ai_design_audit.lineage_id == lineage["lineage_id"] == result.lineage_id
    assert patch.ai_design_audit.lineage_sha256 == lineage["lineage_sha256"]
    assert (job_dir / "code_mode_scripts").is_dir()


def test_lineage_is_deterministic_across_runs(tmp_path: Path) -> None:
    hashes = []
    for name in ("one", "two"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "floorplan.json").write_text(json.dumps(_floorplan()))
        run(DesignOrchestrator(ScriptedLlm(GOOD_SCRIPTS)), make_ctx(directory))
        lineage = json.loads((directory / LINEAGE_FILENAME).read_text())
        hashes.append((lineage["lineage_id"], lineage["lineage_sha256"]))
    assert hashes[0] == hashes[1]


def _floorplan() -> dict[str, Any]:
    from conftest import FLOORPLAN_DICT  # noqa: PLC0415

    return FLOORPLAN_DICT


def test_lineage_updates_after_bake_and_signoff_keep_design_hash(job_dir: Path) -> None:
    run(DesignOrchestrator(ScriptedLlm(GOOD_SCRIPTS)), make_ctx(job_dir))
    before = json.loads((job_dir / LINEAGE_FILENAME).read_text())["lineage_sha256"]
    record_compiled_glb(job_dir, "b" * 64)
    record_human_signoff(job_dir, "operator-7", "c" * 64)
    after = json.loads((job_dir / LINEAGE_FILENAME).read_text())
    assert after["lineage_sha256"] == before
    assert after["outputs"]["compiled_glb_sha256"] == "b" * 64
    assert after["human_signoff"] == {
        "approved": True,
        "operator_id": "operator-7",
        "human_override_diff_sha256": "c" * 64,
    }


def test_staging_recovers_after_collision_rejection(job_dir: Path) -> None:
    scripts = {**GOOD_SCRIPTS, "staging_specialist": [STAGING_BAD, STAGING_GOOD]}
    result = run(DesignOrchestrator(ScriptedLlm(scripts)), make_ctx(job_dir))
    staging_steps = [s for s in result.steps if s.persona_id == "staging_specialist"]
    assert [s.kind for s in staging_steps] == ["primary", "recovery"]
    assert staging_steps[0].guardrail_rejections[0].reason == "SPATIAL_WALL_COLLISION"
    assert staging_steps[1].mutations_applied == 1
    patch = load_patch(job_dir)
    assert len(patch.staging_assets) == 1
    assert patch.ai_design_audit is not None
    assert patch.ai_design_audit.guardrail_rejections_count == 1


def test_critic_triggers_one_targeted_refinement(job_dir: Path) -> None:
    scripts = {**GOOD_SCRIPTS, "lighting_director": [NOOP, LIGHTING]}
    llm = ScriptedLlm(scripts)
    result = run(DesignOrchestrator(llm), make_ctx(job_dir))
    lighting_steps = [s for s in result.steps if s.persona_id == "lighting_director"]
    assert [s.kind for s in lighting_steps] == ["primary", "refine"]
    assert sum(1 for s in result.steps if s.persona_id == "design_critic") == 2
    assert result.critic is not None and result.critic.approved is True
    refine_context = [ctx for persona, ctx in llm.contexts if persona == "lighting_director"][1]
    assert "critic_feedback" in refine_context
    assert load_patch(job_dir).lighting_rig is not None


def test_refinement_is_capped_at_one_pass(job_dir: Path) -> None:
    scripts = {**GOOD_SCRIPTS, "staging_specialist": [NOOP]}
    result = run(DesignOrchestrator(ScriptedLlm(scripts)), make_ctx(job_dir))
    assert [s.kind for s in result.steps if s.persona_id == "staging_specialist"] == ["primary", "refine"]
    assert result.critic is not None and result.critic.approved is False


def test_probing_past_guardrail_rejections_is_fine_once_something_is_applied(job_dir: Path) -> None:
    probing = "sdk.place_asset('living', 'coffee_table', 0.6, 2.0, 0)\nsdk.place_asset('living', 'sofa_3_seater', 2.5, 2.0, 0)"
    result = run(DesignOrchestrator(ScriptedLlm({**GOOD_SCRIPTS, "staging_specialist": [probing]})), make_ctx(job_dir))
    assert [s.kind for s in result.steps if s.persona_id == "staging_specialist"] == ["primary"]
    assert len(load_patch(job_dir).staging_assets) == 1


def test_a_persona_that_sets_nothing_required_fails_loudly(job_dir: Path) -> None:
    scripts = {**GOOD_SCRIPTS, "lighting_director": [NOOP]}
    with pytest.raises(PipelineExecutionError, match="no lighting rig was set"):
        run(DesignOrchestrator(ScriptedLlm(scripts)), make_ctx(job_dir))


def test_provider_failure_raises_with_the_persona_and_cause(job_dir: Path) -> None:
    with pytest.raises(PipelineExecutionError, match=r"spatial_architect.*provider down"):
        run(DesignOrchestrator(FailingLlm()), make_ctx(job_dir))


def test_a_persona_that_never_produces_a_valid_script_fails_loudly(job_dir: Path) -> None:
    scripts = {**GOOD_SCRIPTS, "staging_specialist": [STAGING_BAD]}
    with pytest.raises(PipelineExecutionError, match="staging_specialist"):
        run(DesignOrchestrator(ScriptedLlm(scripts)), make_ctx(job_dir))


def test_missing_floorplan_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run(DesignOrchestrator(ScriptedLlm(GOOD_SCRIPTS)), make_ctx(tmp_path))


def _rig(patch: HitlOverridePatch) -> LightingRig:
    assert patch.lighting_rig is not None
    return patch.lighting_rig


def _seed_patch_json() -> str:
    return json.dumps(
        {
            "material_bindings": [
                {
                    "anchor": {"global_id": None, "semantic_path": "floors", "centroid": None},
                    "surface_class": "IfcSlab",
                    "preset_id": "oak_engineered",
                },
                {
                    "anchor": {"global_id": None, "semantic_path": "facade", "centroid": None},
                    "surface_class": "IfcWall",
                    "preset_id": "warm_grey_plaster",
                },
                {
                    "anchor": {"global_id": None, "semantic_path": "ceilings", "centroid": None},
                    "surface_class": "IfcCovering",
                    "preset_id": "matte_white_paint",
                },
            ],
            "lighting_rig": {
                "hdri_preset": "golden_hour",
                "sun_elevation_deg": 32,
                "sun_azimuth_deg": 235,
                "room_light_kelvin": 3200,
                "exposure": 1.1,
            },
            "staging_assets": [],
            "camera_waypoints": [],
            "ai_design_audit": None,
        }
    )
