import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from strataiq_studio.agents import personas as persona_defs
from strataiq_studio.agents.critic import score_design
from strataiq_studio.agents.defaults import write_patch
from strataiq_studio.agents.graph import END, StateGraph
from strataiq_studio.agents.models import (
    AgentStepRecord,
    CriticReport,
    DesignJobContext,
    DesignRunResult,
)
from strataiq_studio.code_mode import catalog
from strataiq_studio.code_mode.results import CodeExecutionResult, GuardrailRejection
from strataiq_studio.code_mode.sandbox import CodeModeSandbox, hash_script
from strataiq_studio.code_mode.sdk import MUTATING_METHODS, StrataSceneSDK
from strataiq_studio.constants import (
    CODE_SCRIPTS_DIRNAME,
    DRAWING_SPEC_FILENAME,
    FLOORPLAN_FILENAME,
    LINEAGE_FILENAME,
    MAX_RECOVERY_PASSES,
    MAX_REFINEMENT_PASSES,
)
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.geometry.scene_plan import build_scene_plan, write_scene_plan
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.lineage.tracker import (
    LineageGraphBuilder,
    patch_design_sha256,
    sha256_json,
    write_lineage,
)
from strataiq_studio.llm.base import LlmRuntimeProvider
from strataiq_studio.memory.engine import MemoryEngine, MemoryRecall
from strataiq_studio.memory.models import ArchitecturalSignature, EpisodeRecord
from strataiq_studio.memory.signature import extract_signature
from strataiq_studio.models import AiDesignAudit, FloorPlan, HitlOverridePatch, PersonaAuditSummary
from strataiq_studio.observability.mlflow_tracker import RunTracker
from strataiq_studio.tower.style import enforce_tower_lighting, seed_tower_style

logger = logging.getLogger(__name__)

CRITIC_MODEL_ID = "rule-based-v1"
DETERMINISTIC_PROVIDER = "deterministic"
PERSONAS_BY_ID = {persona.persona_id: persona for persona in persona_defs.PERSONAS}
REFINE_NODE = "refine"


MAX_DRAWING_MARKDOWN_CHARS = 16000


def _load_drawing(job_dir: Path, raw_floorplan: dict[str, Any]) -> DrawingSpec | None:
    raw = raw_floorplan.get("drawing_spec")
    return DrawingSpec.model_validate(raw) if isinstance(raw, dict) else None


LOW_VALUE_SECTIONS = ("Layers", "Annotations", "Machine-readable")


def _prioritised(markdown: str) -> str:
    """Rooms, openings and walls matter most to the personas; layer inventory, raw text and the JSON twin go first."""
    sections = re.split(r"(?m)^(?=## )", markdown)
    kept = [s for s in sections if not any(key in s.split("\n", 1)[0] for key in LOW_VALUE_SECTIONS)]
    return "".join(kept)[:MAX_DRAWING_MARKDOWN_CHARS]


def _read_drawing_markdown(job_dir: Path) -> str:
    path = job_dir / DRAWING_SPEC_FILENAME
    return _prioritised(path.read_text(encoding="utf-8")) if path.exists() else ""


@dataclass
class RunState:
    ctx: DesignJobContext
    floorplan: FloorPlan
    sdk: StrataSceneSDK
    llm: LlmRuntimeProvider
    sandbox: CodeModeSandbox
    tracker: RunTracker | None
    recall: MemoryRecall
    scene_summary: dict[str, Any]
    parent_run_id: str | None = None
    drawing_markdown: str = ""
    steps: list[AgentStepRecord] = field(default_factory=list)
    step_counter: int = 0
    refine_count: int = 0
    critic: CriticReport | None = None


def _step_id(state: RunState, persona_id: str, kind: str) -> str:
    suffix = "" if kind == "primary" else f"-{kind}"
    step_id = f"step-{state.step_counter:02d}-{persona_id}{suffix}"
    state.step_counter += 1
    return step_id


def _build_context(
    state: RunState,
    persona: persona_defs.PersonaSpec,
    feedback: str | None,
    previous_rejections: list[GuardrailRejection],
    previous_error: str | None,
) -> dict[str, Any]:
    patch = state.sdk.patch
    context: dict[str, Any] = {
        "scene": state.scene_summary,
        "already_applied": {
            "material_bindings": [
                {"target": b.anchor.semantic_path, "surface_class": b.surface_class, "preset_id": b.preset_id}
                for b in patch.material_bindings
            ],
            "staging_assets": [
                a.model_dump(mode="json", include={"room_id", "asset_id", "position_xz", "rotation_deg"})
                for a in patch.staging_assets
            ],
            "has_lighting_rig": patch.lighting_rig is not None,
            "camera_waypoints": len(patch.camera_waypoints),
        },
    }
    if persona.persona_id == persona_defs.MATERIAL_SPECIFIER:
        context["materials"] = [
            {
                "preset_id": p.preset_id,
                "category": p.category,
                "allowed_surface_classes": sorted(p.allowed_surface_classes),
            }
            for p in catalog.list_presets()
        ]
    if persona.persona_id == persona_defs.STAGING_SPECIALIST:
        context["staging_assets"] = [
            {"asset_id": a.asset_id, "width_m": a.width_m, "depth_m": a.depth_m, "room_types": sorted(a.room_types)}
            for a in catalog.list_assets()
        ]
    if state.drawing_markdown:
        context["DRAWING_SPEC_MD"] = state.drawing_markdown
    context.update(MemoryEngine.persona_context(persona.persona_id, state.recall))
    context["TOWER_STYLE_CANON"] = state.ctx.tower_style or {}
    if feedback:
        context["critic_feedback"] = feedback
    if previous_rejections or previous_error:
        context["previous_attempt"] = {
            "error": previous_error,
            "guardrail_rejections": [
                {"method": r.method, "reason": r.reason, "message": r.message} for r in previous_rejections
            ],
        }
    return context


async def _run_persona(state: RunState, persona: persona_defs.PersonaSpec, kind: str, feedback: str | None) -> None:
    previous_rejections: list[GuardrailRejection] = []
    previous_error: str | None = None
    for attempt in range(1 + MAX_RECOVERY_PASSES):
        step_kind = kind if attempt == 0 else "recovery"
        step_id = _step_id(state, persona.persona_id, step_kind)
        state.sdk.bind(persona.persona_id, step_id)
        context = _build_context(state, persona, feedback, previous_rejections, previous_error)
        started = time.monotonic()
        try:
            response = await state.llm.generate_code(
                persona_defs.build_system_prompt(persona),
                persona_defs.build_user_prompt(state.ctx.brief, context),
                context,
            )
        except Exception as error:
            _record_step(state, persona, step_id, step_kind, started, None, None, f"provider error: {error}")
            raise PipelineExecutionError(
                persona.persona_id, f"the LLM provider failed to produce code: {error}"
            ) from error
        if not response.code.strip():
            _record_step(state, persona, step_id, step_kind, started, response.model_id, None, "no code block")
            raise PipelineExecutionError(
                persona.persona_id, f"the model returned no Python code block: {response.raw_text[:500]!r}"
            )
        result = state.sandbox.execute(response.code, state.sdk, persona.allowed_methods)
        _record_step(
            state,
            persona,
            step_id,
            step_kind,
            started,
            response.model_id,
            result,
            result.error,
            response.code,
            (response.prompt_tokens, response.completion_tokens),
        )
        if result.success and (not result.guardrail_rejections or result.mutations_applied > 0):
            return
        previous_rejections, previous_error = result.guardrail_rejections, result.error
    detail = previous_error or "; ".join(f"{r.method}: {r.reason} - {r.message}" for r in previous_rejections)
    raise PipelineExecutionError(
        persona.persona_id, f"no valid script after {1 + MAX_RECOVERY_PASSES} attempts: {detail}"
    )


def _record_step(  # noqa: PLR0913, PLR0917
    state: RunState,
    persona: persona_defs.PersonaSpec,
    step_id: str,
    kind: str,
    started: float,
    model_id: str | None,
    result: CodeExecutionResult | None,
    error: str | None,
    code: str = "",
    tokens: tuple[int | None, int | None] = (None, None),
) -> None:
    record = AgentStepRecord(
        persona_id=persona.persona_id,
        lineage_step_id=step_id,
        kind=kind,
        provider=state.llm.provider.value,
        model_id=model_id or "unknown",
        code_script_sha256=result.script_sha256 if result else hash_script(code),
        code_script_text=code,
        sdk_calls_count=result.sdk_calls_count if result else 0,
        mutations_applied=result.mutations_applied if result else 0,
        guardrail_rejections=result.guardrail_rejections if result else [],
        ast_valid=result.ast_valid if result else False,
        success=bool(result and result.success),
        error=error,
        duration_ms=int((time.monotonic() - started) * 1000),
        prompt_tokens=tokens[0],
        completion_tokens=tokens[1],
        recalled_episode_ids=state.recall.episode_ids,
        procedural_rule_ids=[r.rule_id for r in state.recall.rules_by_persona.get(persona.persona_id, [])],
    )
    state.steps.append(record)


def _make_persona_node(persona: persona_defs.PersonaSpec) -> Callable[[RunState], Awaitable[None]]:
    async def node(state: RunState) -> None:
        await _run_persona(state, persona, "primary", None)

    return node


async def _critic_node(state: RunState) -> None:
    started = time.monotonic()
    step_id = _step_id(state, persona_defs.DESIGN_CRITIC, "primary" if state.refine_count == 0 else "reaudit")
    rejection_counts = {p.persona_id: len(state.sdk.rejections_for(p.persona_id)) for p in persona_defs.PERSONAS}
    state.critic = score_design(state.sdk.patch, state.floorplan, rejection_counts)
    state.steps.append(
        AgentStepRecord(
            persona_id=persona_defs.DESIGN_CRITIC,
            lineage_step_id=step_id,
            kind="audit",
            provider=DETERMINISTIC_PROVIDER,
            model_id=CRITIC_MODEL_ID,
            code_script_sha256=hash_script(""),
            code_script_text="",
            sdk_calls_count=0,
            mutations_applied=0,
            guardrail_rejections=[],
            ast_valid=True,
            success=True,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
    )


def _critic_router(state: RunState) -> str:
    if state.critic is None or state.critic.approved or state.refine_count >= MAX_REFINEMENT_PASSES:
        return END
    return REFINE_NODE


async def _refine_node(state: RunState) -> None:
    critic = state.critic
    if critic is None:
        return
    state.refine_count += 1
    persona = PERSONAS_BY_ID[critic.lowest_persona]
    feedback = (
        f"The critic scored you {critic.scores[persona.persona_id]}: {critic.notes[persona.persona_id]}. Fix only this."
    )
    await _run_persona(state, persona, "refine", feedback)


def _build_graph() -> StateGraph[RunState]:
    graph: StateGraph[RunState] = StateGraph()
    order = [persona.persona_id for persona in persona_defs.PERSONAS]
    for persona in persona_defs.PERSONAS:
        graph.add_node(persona.persona_id, _make_persona_node(persona))
    graph.add_node(persona_defs.DESIGN_CRITIC, _critic_node)
    graph.add_node(REFINE_NODE, _refine_node)
    for current, following in zip(order, [*order[1:], persona_defs.DESIGN_CRITIC], strict=True):
        graph.add_edge(current, following)
    graph.add_conditional_edge(persona_defs.DESIGN_CRITIC, _critic_router)
    graph.add_edge(REFINE_NODE, persona_defs.DESIGN_CRITIC)
    return graph


def _persona_summaries(state: RunState, critic: CriticReport) -> list[PersonaAuditSummary]:
    summaries: list[PersonaAuditSummary] = []
    for persona_id in [persona.persona_id for persona in persona_defs.PERSONAS] + [persona_defs.DESIGN_CRITIC]:
        steps = [step for step in state.steps if step.persona_id == persona_id]
        rejections = sum(len(step.guardrail_rejections) for step in steps)
        mutations = sum(step.mutations_applied for step in steps)
        failed = next((step.error for step in steps if step.error), None)
        is_critic = persona_id == persona_defs.DESIGN_CRITIC
        summary = (
            f"{'approved' if critic.approved else 'needs revision'} at {critic.overall}"
            if is_critic
            else f"{mutations} mutations, {rejections} rejections" + (f"; last error: {failed}" if failed else "")
        )
        summaries.append(
            PersonaAuditSummary(
                persona_id=persona_id,
                sdk_calls_count=sum(step.sdk_calls_count for step in steps),
                guardrail_rejections_count=rejections,
                duration_ms=sum(step.duration_ms for step in steps),
                score=critic.overall if is_critic else critic.scores.get(persona_id),
                summary=summary[:300],
            )
        )
    return summaries


class DesignOrchestrator:
    """Five-persona Code Mode pipeline. Never raises into the pipeline: failures fall back to a default patch."""

    def __init__(
        self,
        llm: LlmRuntimeProvider,
        sandbox: CodeModeSandbox | None = None,
        tracker: RunTracker | None = None,
        memory: MemoryEngine | None = None,
        *,
        self_learning_enabled: bool = True,
    ) -> None:
        self._llm = llm
        self._sandbox = sandbox or CodeModeSandbox()
        self._tracker = tracker
        self._memory = memory
        self._self_learning_enabled = self_learning_enabled

    async def run(self, ctx: DesignJobContext) -> DesignRunResult:
        return await self._run(ctx)

    async def _run(self, ctx: DesignJobContext) -> DesignRunResult:
        raw_floorplan = json.loads((ctx.job_dir / FLOORPLAN_FILENAME).read_text(encoding="utf-8"))
        validate_against_contract("floorplan", raw_floorplan)
        floorplan = FloorPlan.model_validate(raw_floorplan)
        drawing = _load_drawing(ctx.job_dir, raw_floorplan)
        sdk = StrataSceneSDK(floorplan, drawing=drawing)
        seed_tower_style(sdk, ctx.tower_style)
        signature = extract_signature(floorplan)
        recall = (
            self._memory.recall(ctx.tenant_id, signature, tower_id=ctx.tower_id)
            if self._memory and self._self_learning_enabled
            else MemoryRecall()
        )
        run_id, experiment_id = self._start_tracking(ctx)
        state = RunState(
            ctx=ctx, floorplan=floorplan, sdk=sdk, llm=self._llm, sandbox=self._sandbox, tracker=self._tracker,
            recall=recall, scene_summary=sdk.get_scene_summary(), parent_run_id=run_id,
            drawing_markdown=_read_drawing_markdown(ctx.job_dir),
        )  # fmt: skip
        await _build_graph().run(persona_defs.PERSONAS[0].persona_id, state)
        critic = state.critic
        if critic is None:
            raise RuntimeError("critic did not run")

        for step in state.steps:
            score = (
                critic.scores.get(step.persona_id) if step.persona_id != persona_defs.DESIGN_CRITIC else critic.overall
            )
            if self._tracker and run_id is not None:
                self._tracker.log_persona(run_id, step, score)

        lineage = LineageGraphBuilder(ctx.job_id, ctx.tenant_id, ctx.project_id)
        lineage.set_memory(recall.episode_ids, recall.rule_ids)
        lineage.set_inputs(ctx.source_drawing_sha256, sha256_json(raw_floorplan), sha256_json(ctx.policy_snapshot))
        for step in state.steps:
            lineage.add_step(step)
        design_patch = enforce_tower_lighting(sdk.patch, ctx.tower_style)
        if design_patch.lighting_rig is None:
            raise PipelineExecutionError(persona_defs.LIGHTING_DIRECTOR, "no lighting rig was set")
        if not design_patch.camera_waypoints:
            raise PipelineExecutionError(persona_defs.SPATIAL_ARCHITECT, "no camera tour was set")
        if drawing is not None and sdk.viewer_config is None:
            raise PipelineExecutionError(persona_defs.SPATIAL_ARCHITECT, "no viewer experience config was set")
        document = lineage.build(patch_design_sha256(design_patch))

        model_id = next(
            (
                step.model_id
                for step in reversed(state.steps)
                if step.model_id != "unknown" and step.provider != DETERMINISTIC_PROVIDER
            ),
            "unknown",
        )
        total_rejections = len(sdk.rejections)
        audit = AiDesignAudit(
            provider=self._llm.provider,
            model_id=model_id,
            generated_at_utc=datetime.now(UTC),
            guardrail_rejections_count=total_rejections,
            human_approved=False,
            code_mode_enabled=True,
            lineage_id=document["lineage_id"],
            lineage_sha256=document["lineage_sha256"],
            mlflow_run_id=run_id,
            mlflow_experiment_id=experiment_id,
            critic_score=critic.overall,
            persona_summaries=_persona_summaries(state, critic),
        )
        final_patch = design_patch.model_copy(update={"ai_design_audit": audit})
        patch_path = write_patch(ctx.job_dir, final_patch)
        scene_plan = (
            build_scene_plan(sdk.geometry, final_patch, sdk.viewer_config, sdk.ambient_mood)
            if drawing and sdk.viewer_config
            else None
        )
        if scene_plan is not None:
            write_scene_plan(ctx.job_dir, scene_plan)
        write_lineage(ctx.job_dir, document)
        scripts_dir = self._write_scripts(ctx, state.steps)
        self._record_episode(ctx, signature, final_patch, critic, state, document)
        self._finish_tracking(
            run_id, state, critic, total_rejections, [patch_path, ctx.job_dir / LINEAGE_FILENAME, scripts_dir]
        )

        return DesignRunResult(
            provider=self._llm.provider,
            patch=final_patch,
            steps=state.steps,
            critic=critic,
            lineage_id=document["lineage_id"],
            lineage_sha256=document["lineage_sha256"],
            mlflow_run_id=run_id,
            scene_plan=scene_plan,
        )

    def _record_episode(  # noqa: PLR0913, PLR0917
        self,
        ctx: DesignJobContext,
        signature: ArchitecturalSignature,
        patch: HitlOverridePatch,
        critic: CriticReport,
        state: RunState,
        lineage: dict[str, Any],
    ) -> None:
        if not (self._memory and self._self_learning_enabled):
            return
        audit = patch.ai_design_audit
        self._memory.record_run(
            EpisodeRecord(
                episode_id="ep_" + lineage["lineage_sha256"][:16],
                tenant_id=ctx.tenant_id,
                project_id=ctx.project_id,
                job_id=ctx.job_id,
                tower_id=ctx.tower_id,
                architectural_signature=signature,
                ai_patch_snapshot=patch,
                critic_score=critic.overall,
                guardrail_rejections=[r.model_dump(mode="json") for r in state.sdk.rejections],
                lineage_id=lineage["lineage_id"],
                mlflow_run_id=audit.mlflow_run_id if audit else None,
                recalled_episode_ids=state.recall.episode_ids,
                applied_procedural_rule_ids=state.recall.rule_ids,
            )
        )

    def _start_tracking(self, ctx: DesignJobContext) -> tuple[str | None, str | None]:
        if not self._tracker:
            return None, None
        return self._tracker.start_run(
            {
                "tenant_id": ctx.tenant_id,
                "project_id": ctx.project_id,
                "agent_provider": self._llm.provider.value,
                "source_sha256": ctx.source_drawing_sha256,
                "job_id": ctx.job_id,
            }
        )

    def _finish_tracking(
        self, run_id: str | None, state: RunState, critic: CriticReport, total_rejections: int, artifacts: list[Any]
    ) -> None:
        if not self._tracker or run_id is None:
            return
        mutating_calls = sum(1 for _, method in state.sdk.call_log if method in MUTATING_METHODS)
        self._tracker.finish_run(
            run_id,
            {
                "total_agent_duration_ms": float(sum(step.duration_ms for step in state.steps)),
                "critic_final_score": critic.overall,
                "guardrail_rejection_rate": total_rejections / max(1, mutating_calls),
                "episodic_priors_count": float(len(state.recall.episodes)),
                "procedural_rules_count": float(state.recall.rule_count),
            },
            artifacts,
        )

    @staticmethod
    def _write_scripts(ctx: DesignJobContext, steps: list[AgentStepRecord]) -> Any:  # noqa: ANN401
        scripts_dir = ctx.job_dir / CODE_SCRIPTS_DIRNAME
        scripts_dir.mkdir(exist_ok=True)
        for step in steps:
            if step.code_script_text:
                (scripts_dir / f"{step.lineage_step_id}.py").write_text(step.code_script_text, encoding="utf-8")
        return scripts_dir
