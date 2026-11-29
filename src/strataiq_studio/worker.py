import logging
from pathlib import Path

from strataiq_studio.ai_design.base import AiDesignResult, AiDesignStatus
from strataiq_studio.ai_design.defaults import ensure_default_patch
from strataiq_studio.ai_design.factory import get_design_agent
from strataiq_studio.config import Settings
from strataiq_studio.models import PipelineStage

logger = logging.getLogger(__name__)

STAGE_ORDER: tuple[PipelineStage, ...] = (
    PipelineStage.PARSING,
    PipelineStage.RECONSTRUCTING,
    PipelineStage.BAKING,
    PipelineStage.COMPRESSING,
    PipelineStage.READY,
)

AI_DESIGN_SUBSTEP_PARENT: PipelineStage = PipelineStage.RECONSTRUCTING


async def run_ai_design_substep(job_dir: Path, brief: str, settings: Settings) -> AiDesignResult | None:
    """Optional, fail-safe step reported under RECONSTRUCTING; never raises into the pipeline."""
    try:
        agent = get_design_agent(settings)
        if agent is None:
            return None
        return await agent.run_design_pass(job_dir, brief)
    except Exception as error:  # noqa: BLE001
        logger.warning("AI design substep failed, using default patch: %s", error)
        ensure_default_patch(job_dir)
        return AiDesignResult(
            status=AiDesignStatus.FALLBACK_DEFAULTS,
            provider=settings.agent_provider,
            error=str(error),
        )


async def consume_jobs(settings: Settings) -> None:
    raise NotImplementedError(settings.queue_name)


async def process_job(job_id: str, settings: Settings) -> None:
    logger.info("processing job %s", job_id)
    raise NotImplementedError(settings.queue_name)
