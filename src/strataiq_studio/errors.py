class PipelineError(Exception):
    code = "PIPELINE_ERROR"


class UnsupportedSourceFormatError(PipelineError):
    code = "UNSUPPORTED_SOURCE_FORMAT"


class PreflightFailedError(PipelineError):
    code = "PREFLIGHT_FAILED"


class ContractValidationError(PipelineError):
    code = "CONTRACT_VALIDATION_FAILED"


class BudgetExceededError(PipelineError):
    code = "BUDGET_EXCEEDED"


class GuardrailViolationError(PipelineError):
    code = "GUARDRAIL_REJECTED"

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


class AiDesignError(PipelineError):
    code = "AI_DESIGN_FAILED"


class SandboxViolationError(PipelineError):
    code = "SANDBOX_VIOLATION"


class SandboxLimitError(BaseException):  # noqa: N818
    """Raised from the trace hook; deliberately not an Exception so scripts cannot swallow it."""


class StoragePathError(PipelineError):
    code = "STORAGE_PATH_REJECTED"


class DrawingParseError(PipelineError):
    code = "DRAWING_PARSE_FAILED"
