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


class SandboxLimitError(PipelineError):
    code = "SANDBOX_LIMIT_EXCEEDED"


class GuardrailViolationError(PipelineError):
    code = "GUARDRAIL_REJECTED"


class AiDesignError(PipelineError):
    code = "AI_DESIGN_FAILED"
