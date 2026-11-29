import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from strataiq_studio.agents.personas import LIGHTING_DIRECTOR, MATERIAL_SPECIFIER, PERSONAS, STAGING_SPECIALIST
from strataiq_studio.constants import EPISODE_TOP_K
from strataiq_studio.memory.diff import diff_patches
from strataiq_studio.memory.episodic import EpisodicMemoryStore
from strataiq_studio.memory.models import (
    ArchitecturalSignature,
    EpisodeRecord,
    HumanFeedback,
    ProceduralRule,
)
from strataiq_studio.memory.procedural import (
    DistillationReport,
    ProceduralMemoryStore,
    distill_procedures_from_feedback,
)
from strataiq_studio.memory.signature import signature_tags
from strataiq_studio.models import HitlOverridePatch

UNKNOWN_SIGNATURE = ArchitecturalSignature(
    room_count=0, total_area_sqm=0.0, ceiling_height_m=0.0, room_types=[], window_count=0, aspect_ratio=0.0
)


@dataclass
class MemoryRecall:
    episodes: list[tuple[EpisodeRecord, float]] = field(default_factory=list)
    rules_by_persona: dict[str, list[ProceduralRule]] = field(default_factory=dict)

    @property
    def episode_ids(self) -> list[str]:
        return [episode.episode_id for episode, _ in self.episodes]

    @property
    def rule_ids(self) -> list[str]:
        return sorted({rule.rule_id for rules in self.rules_by_persona.values() for rule in rules})

    @property
    def rule_count(self) -> int:
        return len(self.rule_ids)


@dataclass
class FeedbackOutcome:
    episode_id: str
    feedback: HumanFeedback
    distillation: DistillationReport
    mlflow_run_id: str | None
    job_id: str
    project_id: str

    @property
    def acceptance_rate(self) -> float:
        return self.feedback.acceptance_rate

    @property
    def override_rate(self) -> float:
        return round(1.0 - self.feedback.acceptance_rate, 4)


def _persona_slice(persona_id: str, episode: EpisodeRecord) -> dict[str, Any]:
    patch, feedback = episode.ai_patch_snapshot, episode.human_feedback
    if persona_id == MATERIAL_SPECIFIER:
        return {
            "ai_materials": [
                {"target": b.anchor.semantic_path, "preset_id": b.preset_id} for b in patch.material_bindings
            ],
            "human_material_swaps": [s.model_dump() for s in feedback.material_swaps] if feedback else [],
        }
    if persona_id == LIGHTING_DIRECTOR:
        rig = (
            patch.lighting_rig.model_dump(mode="json", exclude={"persona_id", "lineage_step_id"})
            if patch.lighting_rig
            else None
        )
        return {"ai_lighting": rig, "human_lighting_adjustments": feedback.lighting_adjustments if feedback else {}}
    if persona_id == STAGING_SPECIALIST:
        return {
            "ai_assets": [
                {"asset_id": a.asset_id, "room_id": a.room_id, "position_xz": a.position_xz}
                for a in patch.staging_assets
            ],
            "human_asset_repositions": feedback.asset_repositions if feedback else [],
            "guardrail_rejection_reasons": sorted({r.get("reason", "") for r in episode.guardrail_rejections}),
        }
    return {"tour_stops": [w.label for w in patch.camera_waypoints if w.id != "spawn"]}


class MemoryEngine:
    """Dual-store agent memory: episodic (what happened) and procedural (what to do), strictly per tenant."""

    def __init__(self, memory_root: Path) -> None:
        self.episodic = EpisodicMemoryStore(memory_root)
        self.procedural = ProceduralMemoryStore(memory_root)

    def recall(
        self, tenant_id: str, signature: ArchitecturalSignature, top_k: int = EPISODE_TOP_K, tower_id: str | None = None
    ) -> MemoryRecall:
        tags = signature_tags(signature, tower_id)
        return MemoryRecall(
            episodes=self.episodic.retrieve_similar_scored(tenant_id, signature, top_k, tower_id),
            rules_by_persona={
                spec.persona_id: self.procedural.get_active_procedures(tenant_id, spec.persona_id, tags)
                for spec in PERSONAS
            },
        )

    @staticmethod
    def persona_context(persona_id: str, recall: MemoryRecall) -> dict[str, Any]:
        priors = [
            {
                "episode_id": episode.episode_id,
                "similarity": score,
                "signature": episode.architectural_signature.model_dump(),
                "approved_by_human": bool(episode.human_feedback and episode.human_feedback.approved),
                "critic_score": episode.critic_score,
                "human_diff_summary": episode.human_feedback.human_diff_summary if episode.human_feedback else [],
                **_persona_slice(persona_id, episode),
            }
            for episode, score in recall.episodes
        ]
        playbook = [
            {
                "rule_id": rule.rule_id,
                "directive": rule.directive,
                "confidence": rule.confidence_score,
                "reference_code_snippet": rule.reference_code_snippet,
            }
            for rule in recall.rules_by_persona.get(persona_id, [])
        ]
        return {"EPISODIC_CASE_PRIORS": priors, "PROCEDURAL_PLAYBOOK_RULES": playbook}

    def record_run(self, episode: EpisodeRecord) -> None:
        self.episodic.append(episode)

    def record_hitl_feedback(  # noqa: PLR0913
        self,
        tenant_id: str,
        ai_patch: HitlOverridePatch,
        human_patch: HitlOverridePatch,
        *,
        approved: bool = True,
        operator_id: str | None = None,
        project_id: str | None = None,
        job_id: str | None = None,
    ) -> FeedbackOutcome:
        feedback = diff_patches(ai_patch, human_patch, approved=approved, operator_id=operator_id)
        audit = ai_patch.ai_design_audit
        episode = self.episodic.find_by_lineage(tenant_id, audit.lineage_id) if audit and audit.lineage_id else None
        if episode is None:
            seed = (audit.lineage_id if audit and audit.lineage_id else feedback.diff_sha256) or "unknown"
            episode = EpisodeRecord(
                episode_id="ep_" + hashlib.sha256(f"{tenant_id}|{seed}".encode()).hexdigest()[:16],
                tenant_id=tenant_id,
                project_id=project_id or "unknown",
                job_id=job_id or "unknown",
                architectural_signature=UNKNOWN_SIGNATURE,
                ai_patch_snapshot=ai_patch,
                critic_score=audit.critic_score if audit else None,
                lineage_id=audit.lineage_id if audit else None,
                mlflow_run_id=audit.mlflow_run_id if audit else None,
            )
            self.episodic.append(episode)
        attached = self.episodic.attach_feedback(tenant_id, episode.episode_id, feedback)
        if attached is None:
            raise RuntimeError("episode vanished while attaching feedback")
        report = distill_procedures_from_feedback(self.procedural, tenant_id, self.episodic.load(tenant_id), attached)
        return FeedbackOutcome(
            episode_id=attached.episode_id,
            feedback=feedback,
            distillation=report,
            mlflow_run_id=attached.mlflow_run_id,
            job_id=attached.job_id,
            project_id=attached.project_id,
        )
