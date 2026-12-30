from collections.abc import Sequence
from dataclasses import dataclass


class PipelineError(Exception):
    code = "PIPELINE_ERROR"


class PreflightFailedError(PipelineError):
    code = "PREFLIGHT_FAILED"


class ContractValidationError(PipelineError):
    code = "CONTRACT_VALIDATION_FAILED"


class GuardrailViolationError(PipelineError):
    code = "GUARDRAIL_REJECTED"

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class AiDesignError(PipelineError):
    code = "AI_DESIGN_FAILED"


class PipelineExecutionError(PipelineError):
    """A required pipeline stage could not run; carries the exact external failure so it is never swallowed."""

    code = "PIPELINE_EXECUTION_FAILED"

    def __init__(self, stage: str, message: str, *, exit_code: int | None = None, stderr: str = "") -> None:
        detail = f"[{stage}] {message}"
        if exit_code is not None:
            detail += f" (exit code {exit_code})"
        if stderr.strip():
            detail += f"\nstderr: {stderr.strip()[-2000:]}"
        super().__init__(detail)
        self.stage = stage
        self.exit_code = exit_code
        self.stderr = stderr


class SourceValidationError(PipelineExecutionError):
    """The upload is not an approved standard file (ISO 16739-1 IFC, DWG, DXF) or its header is malformed."""

    code = "SOURCE_VALIDATION_FAILED"

    def __init__(self, message: str) -> None:
        super().__init__("source-validation", message)


@dataclass(frozen=True)
class Violation:
    rule: str
    message: str
    location: str = ""

    def render(self) -> str:
        suffix = f" ({self.location})" if self.location else ""
        return f"[{self.rule}] {self.message}{suffix}"


class ConformanceError(PipelineError):
    """A well-formed source that does not meet the StrataIQ conformance profile for its format."""

    code = "CONFORMANCE_FAILED"
    MAX_LISTED = 20

    def __init__(self, profile: str, violations: Sequence[Violation]) -> None:
        listed = [violation.render() for violation in violations[: self.MAX_LISTED]]
        hidden = len(violations) - len(listed)
        if hidden > 0:
            listed.append(f"... and {hidden} more")
        super().__init__(
            f"does not meet the StrataIQ conformance profile '{profile}' ({len(violations)} violation(s)):\n"
            + "\n".join(f"- {line}" for line in listed)
        )
        self.profile = profile
        self.violations = list(violations)


class QuantityTakeoffError(PipelineError):
    """A geometric or unit invariant failed while taking off quantities; names every offending element."""

    code = "QUANTITY_TAKEOFF_FAILED"
    MAX_LISTED = 20

    def __init__(self, failures: Sequence[Violation]) -> None:
        listed = [failure.render() for failure in failures[: self.MAX_LISTED]]
        hidden = len(failures) - len(listed)
        if hidden > 0:
            listed.append(f"... and {hidden} more")
        super().__init__(
            f"quantity take-off refused ({len(failures)} failure(s)):\n" + "\n".join(f"- {line}" for line in listed)
        )
        self.failures = list(failures)


class SandboxViolationError(PipelineError):
    code = "SANDBOX_VIOLATION"


class SandboxLimitError(BaseException):  # noqa: N818
    """Raised from the trace hook; deliberately not an Exception so scripts cannot swallow it."""


class StoragePathError(PipelineError):
    code = "STORAGE_PATH_REJECTED"


class DrawingParseError(PipelineError):
    code = "DRAWING_PARSE_FAILED"
