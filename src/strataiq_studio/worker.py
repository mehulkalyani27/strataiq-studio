import json
import logging

import redis.asyncio as redis

from strataiq_studio.agents.defaults import ensure_default_patch
from strataiq_studio.agents.models import AiDesignStatus, DesignJobContext, DesignRunResult
from strataiq_studio.agents.orchestrator import DesignOrchestrator
from strataiq_studio.config import Settings
from strataiq_studio.constants import FEEDBACK_QUEUE_NAME
from strataiq_studio.llm.factory import get_llm_provider
from strataiq_studio.memory.enrichment import enrich_active_rules
from strataiq_studio.memory.feedback import HitlFeedbackMessage, memory_engine_for, process_feedback
from strataiq_studio.models import PipelineStage
from strataiq_studio.observability.mlflow_tracker import MlflowRunTracker
from strataiq_studio.tower.callback import post_completion
from strataiq_studio.tower.ingest import run_floor_ingest
from strataiq_studio.tower.models import FloorIngestJob, TemplateCompletion

logger = logging.getLogger(__name__)

STAGE_ORDER: tuple[PipelineStage, ...] = (
    PipelineStage.PARSING,
    PipelineStage.RECONSTRUCTING,
    PipelineStage.BAKING,
    PipelineStage.COMPRESSING,
    PipelineStage.READY,
)

AI_DESIGN_SUBSTEP_PARENT: PipelineStage = PipelineStage.RECONSTRUCTING


async def run_design_step(ctx: DesignJobContext, settings: Settings) -> DesignRunResult | None:
    """Optional, fail-safe step reported under RECONSTRUCTING; never raises into the pipeline."""
    try:
        llm = get_llm_provider(settings)
        if llm is None:
            return None
        orchestrator = DesignOrchestrator(
            llm,
            tracker=MlflowRunTracker(settings.mlflow_tracking_uri, settings.mlflow_experiment_name, ctx.job_dir),
            memory=memory_engine_for(settings),
            self_learning_enabled=settings.self_learning_enabled,
        )
        return await orchestrator.run(ctx)
    except Exception as error:  # noqa: BLE001
        logger.warning("design step failed, using default patch: %s", error)
        ensure_default_patch(ctx.job_dir)
        return DesignRunResult(
            status=AiDesignStatus.FALLBACK_DEFAULTS, provider=settings.agent_provider, error=str(error)
        )


BLOCKING_POP_TIMEOUT_SECS = 5
SOCKET_TIMEOUT_MARGIN_SECS = 5


async def handle_feedback_payload(payload: str, settings: Settings) -> None:
    try:
        message = HitlFeedbackMessage.model_validate_json(payload)
        outcome = process_feedback(message, settings)
    except ValueError as error:
        logger.warning("discarding invalid HITL feedback message: %s", error)
        return
    if outcome is None:
        logger.info("self-learning disabled; feedback ignored")
        return
    report = outcome.distillation
    logger.info(
        "recorded HITL feedback: episode=%s acceptance=%.2f rules created=%d updated=%d deactivated=%d",
        outcome.episode_id, outcome.acceptance_rate, len(report.created), len(report.updated), len(report.deactivated),
    )  # fmt: skip
    if settings.memory_llm_enrichment:
        llm = get_llm_provider(settings)
        if llm is not None:
            await enrich_active_rules(memory_engine_for(settings).procedural, message.tenant_id, llm)


async def handle_job_message(payload: str, settings: Settings) -> None:
    try:
        message = json.loads(payload)
    except json.JSONDecodeError:
        logger.warning("discarding a job message that is not JSON")
        return
    if message.get("job_type") != "FLOOR_TEMPLATE_INGEST":
        logger.warning("unknown job type: %s", message.get("job_type"))
        return
    try:
        job = FloorIngestJob.model_validate(message)
    except ValueError as error:
        logger.warning("discarding an invalid floor ingest job: %s", error)
        return
    try:
        completion = await run_floor_ingest(job, settings)
    except Exception as error:  # noqa: BLE001
        logger.warning("floor ingest %s failed: %s", job.job_id, error)
        completion = TemplateCompletion(status="FAILED", error=str(error)[:500])
    await post_completion(settings, job, completion)


async def consume_jobs(settings: Settings) -> None:
    client = redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_timeout=BLOCKING_POP_TIMEOUT_SECS + SOCKET_TIMEOUT_MARGIN_SECS,
    )
    await client.ping()
    logger.info("worker listening on %s", settings.queue_name)
    try:
        while True:
            item = await client.blpop([settings.queue_name, FEEDBACK_QUEUE_NAME], timeout=BLOCKING_POP_TIMEOUT_SECS)
            if item is None:
                continue
            queue, payload = item
            if str(queue) == FEEDBACK_QUEUE_NAME:
                await handle_feedback_payload(str(payload), settings)
                continue
            if str(payload).lstrip().startswith("{"):
                await handle_job_message(str(payload), settings)
                continue
            try:
                await process_job(str(payload), settings)
            except NotImplementedError:
                logger.warning("job %s skipped: pipeline stages are not implemented yet", payload)
    finally:
        await client.aclose()


async def process_job(job_id: str, settings: Settings) -> None:
    logger.info("processing job %s", job_id)
    raise NotImplementedError(settings.queue_name)
