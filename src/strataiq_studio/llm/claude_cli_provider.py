import asyncio
import contextlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.llm.base import LlmCodeResponse, extract_python_block
from strataiq_studio.models import AgentProvider

STAGE = "claude-cli"
DEFAULT_MODEL_ID = "claude-cli"

# No tools, no user/project settings, no slash commands or MCP servers, nothing written to disk: the CLI is used as a
# plain text-completion engine. `--bare` is deliberately not used because it skips the login the CLI relies on.
ISOLATION_FLAGS: tuple[str, ...] = (
    "--output-format", "json",
    "--tools", "",
    "--setting-sources", "",
    "--no-session-persistence",
    "--disable-slash-commands",
    "--strict-mcp-config",
)  # fmt: skip


def _parse_payload(stdout: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _token_counts(usage: object) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None
    prompt = sum(
        int(usage.get(key) or 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return prompt, int(usage.get("output_tokens") or 0)


def _model_id(model_usage: object) -> str:
    return str(next(iter(model_usage))) if isinstance(model_usage, dict) and model_usage else DEFAULT_MODEL_ID


class ClaudeCliProvider:
    """Uses the locally logged-in `claude` CLI in headless mode; the persona prompt is the system prompt.

    The design context (which includes the drawing) goes through stdin rather than argv so it never appears in the
    process list, and the CLI runs from an empty scratch directory with every tool disabled.
    """

    provider = AgentProvider.CLAUDE_CLI

    def __init__(
        self, binary: str, timeout_sec: int, model: str | None = None, working_dir: Path | None = None
    ) -> None:
        self._binary = binary
        self._timeout_sec = timeout_sec
        self._model = model
        self._working_dir = working_dir

    def _command(self, system_prompt: str) -> list[str]:
        command = [self._binary, "-p", *ISOLATION_FLAGS, "--system-prompt", system_prompt]
        if self._model:
            command += ["--model", self._model]
        return command

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="strataiq-claude-") as scratch_dir:
                cwd = self._working_dir or Path(scratch_dir)
                stdout, stderr, exit_code = await asyncio.wait_for(
                    self._run(self._command(system_prompt), user_prompt, cwd), self._timeout_sec
                )
        except TimeoutError as error:
            raise PipelineExecutionError(STAGE, f"timed out after {self._timeout_sec}s ({self._binary})") from error
        except OSError as error:
            raise PipelineExecutionError(STAGE, f"could not be started ({self._binary}): {error}") from error

        payload = _parse_payload(stdout)
        if exit_code != 0 or (payload is not None and payload.get("is_error")):
            reason = str(payload.get("result")) if payload and payload.get("result") else stdout[:500].strip()
            raise PipelineExecutionError(
                STAGE, f"Claude CLI failed: {reason or 'no output'}", exit_code=exit_code, stderr=stderr
            )
        if payload is None:
            raise PipelineExecutionError(STAGE, f"output was not a JSON object: {stdout[:500]!r}", stderr=stderr)

        text = str(payload.get("result", ""))
        prompt_tokens, completion_tokens = _token_counts(payload.get("usage"))
        return LlmCodeResponse(
            code=extract_python_block(text),
            model_id=_model_id(payload.get("modelUsage")),
            latency_ms=int((time.monotonic() - started) * 1000),
            raw_text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            metadata={"exit_code": exit_code, "total_cost_usd": payload.get("total_cost_usd")},
        )

    async def _run(self, command: list[str], prompt: str, cwd: Path) -> tuple[str, str, int]:
        process = await asyncio.create_subprocess_exec(  # noqa: S603
            *command,
            cwd=cwd,
            env=os.environ.copy(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await process.communicate(prompt.encode("utf-8"))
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
