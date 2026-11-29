import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from conftest import FLOORPLAN_DICT
from strataiq_studio.agents.models import DesignJobContext
from strataiq_studio.agents.orchestrator import DesignOrchestrator
from strataiq_studio.config import Settings
from strataiq_studio.constants import HITL_PATCH_FILENAME
from strataiq_studio.errors import StoragePathError
from strataiq_studio.llm.base import LlmCodeResponse
from strataiq_studio.memory.engine import MemoryEngine
from strataiq_studio.memory.enrichment import enrich_active_rules
from strataiq_studio.memory.episodic import EpisodicMemoryStore
from strataiq_studio.memory.feedback import HitlFeedbackMessage, memory_engine_for, process_feedback
from strataiq_studio.memory.models import ArchitecturalSignature, EpisodeRecord, HumanFeedback
from strataiq_studio.memory.signature import extract_signature, signature_tags
from strataiq_studio.memory.snippets import validate_snippet
from strataiq_studio.models import AgentProvider, FloorPlan, HitlOverridePatch
from strataiq_studio.observability.mlflow_tracker import MlflowRunTracker
from strataiq_studio.storage.local_store import LocalArtifactStore
from strataiq_studio.worker import handle_feedback_payload
from support import GOOD_SCRIPTS, ScriptedLlm

TENANT_A = "tenant-a"
TENANT_B = "tenant-b"
MATERIAL = "material_specifier"
LIGHTING = "lighting_director"


def new_job(tmp_path: Path, name: str) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "floorplan.json").write_text(json.dumps(FLOORPLAN_DICT))
    return directory


def design(
    engine: MemoryEngine, job_dir: Path, tenant: str = TENANT_A, tracker: MlflowRunTracker | None = None
) -> tuple[ScriptedLlm, HitlOverridePatch]:
    llm = ScriptedLlm(GOOD_SCRIPTS)
    ctx = DesignJobContext(
        job_id=job_dir.name, tenant_id=tenant, project_id="proj-1", job_dir=job_dir, brief="Warm modern",
        source_drawing_sha256="a" * 64, policy_snapshot={"agent_provider": "CLAUDE_CLI"},
    )  # fmt: skip
    asyncio.run(DesignOrchestrator(llm, tracker=tracker, memory=engine).run(ctx))
    return llm, HitlOverridePatch.model_validate_json((job_dir / HITL_PATCH_FILENAME).read_text())


def human_edit(
    patch: HitlOverridePatch, *, floors: str | None = None, exposure: float | None = None
) -> HitlOverridePatch:
    bindings = [
        b.model_copy(update={"preset_id": floors}) if floors and b.anchor.semantic_path == "floors" else b
        for b in patch.material_bindings
    ]
    rig = patch.lighting_rig
    assert rig is not None
    if exposure is not None:
        rig = rig.model_copy(update={"exposure": exposure})
    return patch.model_copy(update={"material_bindings": bindings, "lighting_rig": rig})


def rules_by_key(engine: MemoryEngine, tenant: str = TENANT_A) -> dict[str, Any]:
    return {rule.pattern_key: rule for rule in engine.procedural.load(tenant)}


def signature(
    rooms: int = 3, area: float = 80.0, types: tuple[str, ...] = ("living", "bedroom")
) -> ArchitecturalSignature:
    return ArchitecturalSignature(
        room_count=rooms,
        total_area_sqm=area,
        ceiling_height_m=2.8,
        room_types=list(types),
        window_count=2,
        aspect_ratio=1.4,
    )


def episode(
    tenant: str, episode_id: str, sig: ArchitecturalSignature, *, approved: bool | None = None
) -> EpisodeRecord:
    feedback = HumanFeedback(approved=approved) if approved is not None else None
    return EpisodeRecord(
        episode_id=episode_id, tenant_id=tenant, project_id="p", job_id="j", architectural_signature=sig,
        ai_patch_snapshot=HitlOverridePatch(), human_feedback=feedback,
    )  # fmt: skip


def test_signature_is_extracted_deterministically_from_the_floorplan() -> None:
    sig = extract_signature(FloorPlan.model_validate(FLOORPLAN_DICT))
    assert (sig.room_count, sig.total_area_sqm, sig.ceiling_height_m) == (1, 20.0, 2.8)
    assert (sig.room_types, sig.window_count, sig.aspect_ratio) == (["living"], 0, 1.25)
    assert signature_tags(sig) == ["room_type:living", "size:compact"]


def test_episodes_are_strictly_isolated_by_tenant(tmp_path: Path) -> None:
    store = EpisodicMemoryStore(tmp_path / "memory")
    sig = signature()
    store.append(episode(TENANT_A, "ep-a", sig, approved=True))
    store.append(episode(TENANT_B, "ep-b", sig))

    assert [e.episode_id for e in store.retrieve_similar_episodes(TENANT_A, sig)] == ["ep-a"]
    assert [e.episode_id for e in store.retrieve_similar_episodes(TENANT_B, sig)] == ["ep-b"]
    assert store.retrieve_similar_episodes("tenant-c", sig) == []
    assert (tmp_path / "memory" / TENANT_A / "episodic.jsonl").exists()
    assert "ep-b" not in (tmp_path / "memory" / TENANT_A / "episodic.jsonl").read_text()

    smuggled = episode(TENANT_B, "ep-smuggled", sig).model_dump_json()
    with (tmp_path / "memory" / TENANT_A / "episodic.jsonl").open("a") as handle:
        handle.write(smuggled + "\n")
    assert "ep-smuggled" not in [e.episode_id for e in store.load(TENANT_A)]


@pytest.mark.parametrize("bad_tenant", ["../escape", "a/b", "", ".hidden", "x" * 80])
def test_tenant_ids_cannot_traverse_paths(tmp_path: Path, bad_tenant: str) -> None:
    engine = MemoryEngine(tmp_path / "memory")
    with pytest.raises(StoragePathError):
        engine.recall(bad_tenant, signature())
    with pytest.raises(StoragePathError):
        engine.procedural.load(bad_tenant)


def test_similarity_ranks_by_structure_and_boosts_human_signoff(tmp_path: Path) -> None:
    store = EpisodicMemoryStore(tmp_path)
    store.append(episode(TENANT_A, "plain", signature()))
    store.append(episode(TENANT_A, "signed-off", signature(), approved=True))
    store.append(episode(TENANT_A, "near", signature(rooms=4, area=95.0)))
    store.append(episode(TENANT_A, "unrelated", signature(rooms=12, area=400.0, types=("kitchen", "bathroom"))))
    ranked = [e.episode_id for e in store.retrieve_similar_episodes(TENANT_A, signature(), top_k=5)]
    assert ranked[0] == "signed-off"
    assert ranked.index("plain") < ranked.index("near")
    assert "unrelated" not in ranked
    assert len(store.retrieve_similar_episodes(TENANT_A, signature(), top_k=2)) == 2


def test_concurrent_appends_are_atomic(tmp_path: Path) -> None:
    store = EpisodicMemoryStore(tmp_path)
    threads = [
        threading.Thread(target=store.append, args=(episode(TENANT_A, f"ep-{i}", signature()),)) for i in range(25)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(store.load(TENANT_A)) == 25
    assert len((tmp_path / TENANT_A / "episodic.jsonl").read_text().splitlines()) == 25


def test_repeated_human_overrides_distill_into_active_rules_that_reach_prompts(tmp_path: Path) -> None:
    engine = MemoryEngine(tmp_path / "memory")
    outcomes = []
    for index in (1, 2):
        _, ai_patch = design(engine, new_job(tmp_path, f"job-{index}"))
        outcomes.append(
            engine.record_hitl_feedback(
                TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete", exposure=1.4), operator_id="op-1"
            )
        )
        if index == 1:
            assert (
                engine.procedural.get_active_procedures(
                    TENANT_A, MATERIAL, signature_tags(signature(1, 20.0, ("living",)))
                )
                == []
            )
            assert all(not rule.active for rule in rules_by_key(engine).values())

    first = outcomes[0].feedback
    assert [(s.target, s.from_preset, s.to_preset) for s in first.material_swaps] == [
        ("floors", "oak_engineered", "polished_concrete")
    ]
    assert first.lighting_adjustments["exposure_delta"] == pytest.approx(0.3)

    rules = rules_by_key(engine)
    material_rule = rules["material:floors->polished_concrete"]
    exposure_rule = rules["lighting:exposure:up"]
    assert material_rule.active and exposure_rule.active
    assert (material_rule.target_persona, exposure_rule.target_persona) == (MATERIAL, LIGHTING)
    assert material_rule.confidence_score == pytest.approx(0.8)
    assert len(material_rule.evidence_episode_ids) == 2
    assert (exposure_rule.parameters["lo"], exposure_rule.parameters["hi"]) == (1.35, 1.45)
    assert "polished_concrete" in material_rule.directive
    assert material_rule.reference_code_snippet and validate_snippet(material_rule.reference_code_snippet)
    assert exposure_rule.reference_code_snippet and validate_snippet(exposure_rule.reference_code_snippet)

    llm, _ = design(engine, new_job(tmp_path, "job-3"))
    contexts = dict(llm.contexts)
    material_rules = contexts[MATERIAL]["PROCEDURAL_PLAYBOOK_RULES"]
    assert [r["rule_id"] for r in material_rules] == [material_rule.rule_id]
    assert [r["rule_id"] for r in contexts[LIGHTING]["PROCEDURAL_PLAYBOOK_RULES"]] == [exposure_rule.rule_id]
    assert contexts["spatial_architect"]["PROCEDURAL_PLAYBOOK_RULES"] == []
    assert contexts["staging_specialist"]["PROCEDURAL_PLAYBOOK_RULES"] == []
    for persona in ("spatial_architect", MATERIAL, LIGHTING, "staging_specialist"):
        assert len(contexts[persona]["EPISODIC_CASE_PRIORS"]) == 2
    prior = contexts[MATERIAL]["EPISODIC_CASE_PRIORS"][0]
    assert prior["approved_by_human"] is True
    assert prior["human_material_swaps"][0]["to_preset"] == "polished_concrete"


def test_lineage_records_recalled_episodes_and_applied_rules(tmp_path: Path) -> None:
    engine = MemoryEngine(tmp_path / "memory")
    for index in (1, 2):
        _, ai_patch = design(engine, new_job(tmp_path, f"job-{index}"))
        engine.record_hitl_feedback(TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete"))
    episodes = engine.episodic.load(TENANT_A)
    active = [r for r in engine.procedural.load(TENANT_A) if r.active]
    assert len(episodes) == 2 and len(active) == 1

    job3 = new_job(tmp_path, "job-3")
    design(engine, job3)
    lineage = json.loads((job3 / "lineage.json").read_text())
    assert lineage["recalled_episode_ids"] == sorted(e.episode_id for e in episodes)
    assert lineage["applied_procedural_rule_ids"] == [active[0].rule_id]
    step_rules = {s["persona_id"]: s["procedural_rule_ids"] for s in lineage["agent_steps"]}
    assert step_rules[MATERIAL] == [active[0].rule_id]
    assert step_rules[LIGHTING] == []

    job0 = new_job(tmp_path, "job-0")
    design(MemoryEngine(tmp_path / "other-memory"), job0)
    cold = json.loads((job0 / "lineage.json").read_text())
    assert cold["recalled_episode_ids"] == [] and cold["applied_procedural_rule_ids"] == []
    assert cold["lineage_sha256"] != lineage["lineage_sha256"]

    stored = engine.episodic.load(TENANT_A)[-1]
    assert stored.recalled_episode_ids == lineage["recalled_episode_ids"]
    assert stored.applied_procedural_rule_ids == lineage["applied_procedural_rule_ids"]


def test_a_human_reversal_deactivates_an_applied_rule_and_reaffirmation_keeps_it(tmp_path: Path) -> None:
    engine = MemoryEngine(tmp_path / "memory")
    for index in (1, 2):
        _, ai_patch = design(engine, new_job(tmp_path, f"job-{index}"))
        engine.record_hitl_feedback(TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete"))
    rule = rules_by_key(engine)["material:floors->polished_concrete"]
    assert rule.active

    _, ai_patch = design(engine, new_job(tmp_path, "job-3"))
    reaffirm = engine.record_hitl_feedback(TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete"))
    kept = rules_by_key(engine)["material:floors->polished_concrete"]
    assert rule.rule_id in reaffirm.distillation.reaffirmed
    assert kept.active and kept.confidence_score == pytest.approx(0.95)

    _, ai_patch = design(engine, new_job(tmp_path, "job-4"))
    reversal = engine.record_hitl_feedback(TENANT_A, ai_patch, ai_patch)
    reversed_rule = rules_by_key(engine)["material:floors->polished_concrete"]
    assert rule.rule_id in reversal.distillation.reversed
    assert reversed_rule.reversal_penalty == pytest.approx(0.3)
    assert reversed_rule.confidence_score == pytest.approx(0.65)
    assert reversed_rule.active

    _, ai_patch = design(engine, new_job(tmp_path, "job-5"))
    again = engine.record_hitl_feedback(TENANT_A, ai_patch, ai_patch)
    final = rules_by_key(engine)["material:floors->polished_concrete"]
    assert rule.rule_id in again.distillation.deactivated
    assert final.active is False
    assert engine.procedural.get_active_procedures(TENANT_A, MATERIAL, ["room_type:living", "size:compact"]) == []


def test_procedural_rules_do_not_leak_across_tenants(tmp_path: Path) -> None:
    engine = MemoryEngine(tmp_path / "memory")
    for index in (1, 2):
        _, ai_patch = design(engine, new_job(tmp_path, f"job-{index}"))
        engine.record_hitl_feedback(TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete"))
    tags = ["room_type:living", "size:compact"]
    assert engine.procedural.get_active_procedures(TENANT_A, MATERIAL, tags)
    assert engine.procedural.get_active_procedures(TENANT_B, MATERIAL, tags) == []
    cold = engine.recall(TENANT_B, extract_signature(FloorPlan.model_validate(FLOORPLAN_DICT)))
    assert cold.episodes == [] and cold.rule_count == 0
    assert not (tmp_path / "memory" / TENANT_B).exists()


def test_snippet_validation_rejects_unsafe_or_guardrail_violating_code() -> None:
    assert validate_snippet("sdk.assign_material('floors', 'IfcSlab', 'oak_engineered')")
    assert not validate_snippet("sdk.assign_material('facade', 'IfcWall', 'clear_glass')")
    assert not validate_snippet("import os")
    assert not validate_snippet("while True:\n    pass")


class RewritingLlm:
    provider = AgentProvider.CLAUDE_CLI

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        return LlmCodeResponse(
            code="", model_id="m", latency_ms=1, raw_text="Favour polished concrete floors for this client.\nextra"
        )


class BrokenLlm:
    provider = AgentProvider.CLAUDE_CLI

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        raise RuntimeError("down")


def test_optional_llm_enrichment_polishes_only_active_rules_and_surfaces_llm_failures(tmp_path: Path) -> None:
    engine = MemoryEngine(tmp_path / "memory")
    for index in (1, 2):
        _, ai_patch = design(engine, new_job(tmp_path, f"job-{index}"))
        engine.record_hitl_feedback(TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete"))
    before = rules_by_key(engine)["material:floors->polished_concrete"].directive

    with pytest.raises(RuntimeError, match="down"):
        asyncio.run(enrich_active_rules(engine.procedural, TENANT_A, BrokenLlm()))
    assert rules_by_key(engine)["material:floors->polished_concrete"].directive == before

    assert asyncio.run(enrich_active_rules(engine.procedural, TENANT_A, RewritingLlm())) == 1
    enriched = rules_by_key(engine)["material:floors->polished_concrete"]
    assert enriched.directive == "Favour polished concrete floors for this client." and enriched.enriched

    _, ai_patch = design(engine, new_job(tmp_path, "job-3"))
    engine.record_hitl_feedback(TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete"))
    assert rules_by_key(engine)["material:floors->polished_concrete"].directive == enriched.directive


def test_memory_counts_and_human_override_rate_reach_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    from mlflow.tracking import MlflowClient  # noqa: PLC0415

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    settings = Settings(
        local_storage_root=tmp_path / "storage", mlflow_tracking_uri=uri, mlflow_experiment_name="memory-test"
    )
    engine = memory_engine_for(settings)
    for index in (1, 2):
        _, ai_patch = design(engine, new_job(tmp_path, f"job-{index}"))
        engine.record_hitl_feedback(TENANT_A, ai_patch, human_edit(ai_patch, floors="polished_concrete", exposure=1.4))

    tracker = MlflowRunTracker(uri, "memory-test")
    job3 = new_job(tmp_path, "job-3")
    _, ai_patch = design(engine, job3, tracker=tracker)
    audit = ai_patch.ai_design_audit
    assert audit is not None and audit.mlflow_run_id
    client = MlflowClient(tracking_uri=uri)
    metrics = client.get_run(audit.mlflow_run_id).data.metrics
    assert metrics["episodic_priors_count"] == 2.0
    assert metrics["procedural_rules_count"] == 2.0

    store = LocalArtifactStore(settings.local_storage_root)
    store.publish_design_outputs(TENANT_A, "proj-1", "v1", job3)
    message = HitlFeedbackMessage(
        tenant_id=TENANT_A, ai_generated_patch=ai_patch,
        human_approved_patch=human_edit(ai_patch, floors="vitrified_tile_beige"),
        project_id="proj-1", bundle_version="v1", operator_id="op-9", approved=True,
    )  # fmt: skip
    outcome = process_feedback(message, settings)
    assert outcome is not None
    assert outcome.override_rate == pytest.approx(1 - outcome.acceptance_rate)
    after = client.get_run(audit.mlflow_run_id).data.metrics
    assert after["human_acceptance_rate"] == pytest.approx(outcome.acceptance_rate)
    assert after["human_override_rate"] == pytest.approx(outcome.override_rate)

    signoff = json.loads((store.bundle_dir(TENANT_A, "proj-1", "v1") / "lineage.json").read_text())["human_signoff"]
    assert signoff == {
        "approved": True,
        "operator_id": "op-9",
        "human_override_diff_sha256": outcome.feedback.diff_sha256,
    }
    assert (
        process_feedback(
            message, Settings(_env_file=None, local_storage_root=tmp_path / "off", self_learning_enabled=False)
        )
        is None
    )


def test_feedback_queue_payload_is_handled_and_bad_payloads_are_discarded(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, local_storage_root=tmp_path / "storage", mlflow_tracking_uri=f"sqlite:///{tmp_path / 'm.db'}"
    )
    engine = memory_engine_for(settings)
    _, ai_patch = design(engine, new_job(tmp_path, "job-1"))
    payload = HitlFeedbackMessage(
        tenant_id=TENANT_A,
        ai_generated_patch=ai_patch,
        human_approved_patch=human_edit(ai_patch, exposure=1.5),
        operator_id="op-1",
    ).model_dump_json()
    asyncio.run(handle_feedback_payload(payload, settings))
    asyncio.run(handle_feedback_payload("{not json", settings))
    assert engine.episodic.load(TENANT_A)[0].human_feedback is not None
    assert (settings.local_storage_root / "memory" / TENANT_A / "procedural.json").exists()
