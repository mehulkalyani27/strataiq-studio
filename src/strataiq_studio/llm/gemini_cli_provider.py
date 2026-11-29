import asyncio
import contextlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.llm.base import LlmCodeResponse, extract_python_block
from strataiq_studio.models import AgentProvider

logger = logging.getLogger(__name__)

EXIT_CODE_MESSAGES: dict[int, str] = {
    1: "Gemini CLI general error",
    42: "Gemini CLI input error",
    53: "Gemini CLI turn limit exceeded",
}
DEFAULT_MODEL_ID = "gemini-cli"
STAGE = "gemini-cli"


def _token_counts(stats: object) -> tuple[int | None, int | None]:
    prompt_tokens = 0
    completion_tokens = 0
    found = False
    models = stats.get("models") if isinstance(stats, dict) else None
    if isinstance(models, dict):
        for model_stats in models.values():
            tokens = model_stats.get("tokens") if isinstance(model_stats, dict) else None
            if isinstance(tokens, dict):
                found = True
                prompt_tokens += int(tokens.get("prompt", 0) or 0)
                completion_tokens += int(tokens.get("candidates", 0) or 0)
    return (prompt_tokens, completion_tokens) if found else (None, None)


def _model_id(stats: object) -> str:
    models = stats.get("models") if isinstance(stats, dict) else None
    if isinstance(models, dict) and models:
        return str(next(iter(models)))
    return DEFAULT_MODEL_ID


class GeminiCliProvider:
    """Uses the locally authenticated `gemini` CLI in non-interactive mode; no MCP or API key required.

    Runs from an empty scratch directory so the CLI has nothing to read; the sandbox, not the CLI, executes code.
    """

    provider = AgentProvider.GEMINI_CLI

    def __init__(self, binary: str, timeout_sec: int, working_dir: Path | None = None) -> None:
        self._binary = binary
        self._timeout_sec = timeout_sec
        self._working_dir = working_dir

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        started = time.monotonic()
        prompt = f"{system_prompt}\n\n{user_prompt}"
        try:
            with tempfile.TemporaryDirectory(prefix="strataiq-gemini-") as scratch_dir:
                cwd = self._working_dir or Path(scratch_dir)
                stdout, stderr, exit_code = await asyncio.wait_for(self._run(prompt, cwd), self._timeout_sec)
        except TimeoutError as error:
            raise PipelineExecutionError(STAGE, f"timed out after {self._timeout_sec}s ({self._binary})") from error
        except OSError as error:
            raise PipelineExecutionError(STAGE, f"could not be started ({self._binary}): {error}") from error
        if exit_code != 0:
            raise PipelineExecutionError(
                STAGE, EXIT_CODE_MESSAGES.get(exit_code, "Gemini CLI failed"), exit_code=exit_code, stderr=stderr
            )

        text, stats = self._parse_output(stdout)
        prompt_tokens, completion_tokens = _token_counts(stats)
        return LlmCodeResponse(
            code=extract_python_block(text),
            model_id=_model_id(stats),
            latency_ms=int((time.monotonic() - started) * 1000),
            raw_text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            metadata={"exit_code": exit_code},
        )

    async def _run(self, prompt: str, cwd: Path) -> tuple[str, str, int]:
        process = await asyncio.create_subprocess_exec(  # noqa: S603
            self._binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            cwd=cwd,
            env=os.environ.copy(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, stderr = await process.communicate()
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise
        return (
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace"),
            process.returncode or 0,
        )

    @staticmethod
    def _parse_output(stdout: str) -> tuple[str, object]:
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as error:
            raise PipelineExecutionError(STAGE, f"output was not JSON: {stdout[:500]!r}") from error
        if not isinstance(payload, dict):
            raise PipelineExecutionError(STAGE, f"output was not a JSON object: {stdout[:500]!r}")
        if payload.get("error"):
            raise PipelineExecutionError(STAGE, f"reported an error: {payload['error']}")
        return str(payload.get("response", "")), payload.get("stats")
