import asyncio
import contextlib
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from strataiq_studio.ai_design.base import AiDesignResult, AiDesignStatus
from strataiq_studio.ai_design.defaults import ensure_default_patch
from strataiq_studio.ai_design.prompts import build_design_prompt
from strataiq_studio.constants import GUARDRAIL_REJECTION_PREFIX, HITL_PATCH_FILENAME, JOB_DIR_ENV_VAR
from strataiq_studio.models import AgentProvider, HitlOverridePatch

logger = logging.getLogger(__name__)

EXIT_CODE_MESSAGES: dict[int, str] = {
    1: "Gemini CLI general error",
    42: "Gemini CLI input error",
    53: "Gemini CLI turn limit exceeded",
}
DEFAULT_MODEL_ID = "gemini-cli"


class GeminiCliAdapter:
    provider = AgentProvider.GEMINI_CLI

    def __init__(self, binary: str, timeout_sec: int, working_dir: Path | None = None) -> None:
        self._binary = binary
        self._timeout_sec = timeout_sec
        self._working_dir = working_dir or Path.cwd()

    async def run_design_pass(self, job_dir: Path, brief: str) -> AiDesignResult:
        stats = _StreamStats()
        error: str | None = None
        try:
            exit_code = await asyncio.wait_for(self._execute(job_dir, brief, stats), self._timeout_sec)
            if exit_code != 0:
                error = EXIT_CODE_MESSAGES.get(exit_code, f"Gemini CLI exited with code {exit_code}")
        except TimeoutError:
            error = f"Gemini CLI timed out after {self._timeout_sec}s"
        except OSError as os_error:
            error = f"Gemini CLI could not be started: {os_error}"
        if error is None and not stats.saw_result:
            error = "Gemini CLI finished without a result event"
        if error is not None:
            logger.warning("AI design pass failed, using defaults: %s", error)
            ensure_default_patch(job_dir)
        else:
            self._stamp_audit(job_dir, stats)
        return AiDesignResult(
            status=AiDesignStatus.FALLBACK_DEFAULTS if error else AiDesignStatus.COMPLETED,
            provider=self.provider,
            model_id=stats.model_id,
            tool_call_count=stats.tool_calls,
            guardrail_rejections_count=stats.rejections,
            error=error,
        )

    async def _execute(self, job_dir: Path, brief: str, stats: "_StreamStats") -> int:
        process = await asyncio.create_subprocess_exec(  # noqa: S603
            self._binary,
            "-p",
            build_design_prompt(brief),
            "--output-format",
            "stream-json",
            cwd=self._working_dir,
            env={**os.environ, JOB_DIR_ENV_VAR: str(job_dir)},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            assert process.stdout is not None  # noqa: S101
            async for raw_line in process.stdout:
                stats.consume(raw_line.decode("utf-8", errors="replace"))
            return await process.wait()
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise

    def _stamp_audit(self, job_dir: Path, stats: "_StreamStats") -> None:
        patch_path = job_dir / HITL_PATCH_FILENAME
        patch = ensure_default_patch(job_dir)
        audit = {
            "provider": self.provider,
            "model_id": stats.model_id,
            "generated_at_utc": datetime.now(UTC),
            "guardrail_rejections_count": stats.rejections,
            "human_approved": False,
        }
        stamped = HitlOverridePatch.model_validate({**patch.model_dump(), "ai_design_audit": audit})
        patch_path.write_text(stamped.model_dump_json(indent=2), encoding="utf-8")


class _StreamStats:
    def __init__(self) -> None:
        self.model_id = DEFAULT_MODEL_ID
        self.tool_calls = 0
        self.rejections = 0
        self.saw_result = False

    def consume(self, line: str) -> None:
        event = _parse_event(line)
        if event is None:
            return
        match event.get("type"):
            case "init":
                self.model_id = str(event.get("model") or DEFAULT_MODEL_ID)
            case "tool_use":
                self.tool_calls += 1
            case "tool_result":
                if GUARDRAIL_REJECTION_PREFIX in str(event.get("output", "")):
                    self.rejections += 1
            case "result":
                self.saw_result = event.get("status", "success") == "success"


def _parse_event(line: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
