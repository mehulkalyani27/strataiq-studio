import ast
import builtins
import hashlib
import math
import sys
import time
from collections.abc import Callable
from types import FrameType
from typing import Any

from strataiq_studio.code_mode.results import CodeExecutionResult
from strataiq_studio.code_mode.sdk import SDK_METHODS, StrataSceneSDK
from strataiq_studio.constants import (
    CODE_MODE_MAX_TRACE_EVENTS,
    CODE_MODE_TIMEOUT_SECS,
    MAX_INT_LITERAL,
    MAX_SCRIPT_CHARS,
)
from strataiq_studio.errors import SandboxLimitError, SandboxViolationError

MAX_LOG_LINES = 200
MAX_LOG_CHARS = 500
MAX_STRING_LITERAL = 2000

SAFE_BUILTINS: dict[str, Any] = {
    name: getattr(builtins, name)
    for name in (
        "len",
        "range",
        "min",
        "max",
        "round",
        "enumerate",
        "zip",
        "dict",
        "list",
        "str",
        "int",
        "float",
        "bool",
        "abs",
        "sum",
        "sorted",
        "any",
        "all",
        "tuple",
        "set",
    )  # fmt: skip
}
BANNED_NAMES = frozenset(
    {
        "eval", "exec", "open", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
        "type", "object", "input", "breakpoint", "__import__", "__builtins__", "super", "memoryview", "bytearray",
    }
)  # fmt: skip
BANNED_ATTRIBUTES = frozenset({"format", "format_map", "mro"})
ALLOWED_CALL_NAMES = frozenset(SAFE_BUILTINS) | {"print"}

ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Pass, ast.Break, ast.Continue,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice, ast.IfExp, ast.ListComp,
    ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.comprehension, ast.JoinedStr, ast.FormattedValue, ast.Starred,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)  # fmt: skip

_REJECTION_HINTS: dict[type[ast.AST], str] = {
    ast.Import: "imports are not allowed",
    ast.ImportFrom: "imports are not allowed",
    ast.With: "'with' is not allowed",
    ast.AsyncWith: "'with' is not allowed",
    ast.Try: "'try' is not allowed",
    ast.AsyncFunctionDef: "async functions are not allowed",
    ast.FunctionDef: "function definitions are not allowed",
    ast.Lambda: "lambda is not allowed",
    ast.ClassDef: "class definitions are not allowed",
    ast.Await: "await is not allowed",
    ast.Pow: "the '**' operator is not allowed",
    ast.LShift: "the '<<' operator is not allowed",
    ast.Global: "global is not allowed",
    ast.Nonlocal: "nonlocal is not allowed",
    ast.Delete: "del is not allowed",
    ast.Raise: "raise is not allowed",
    ast.Assert: "assert is not allowed",
}


def hash_script(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def validate_script(code: str) -> ast.Module:
    if len(code) > MAX_SCRIPT_CHARS:
        raise SandboxViolationError(f"script exceeds {MAX_SCRIPT_CHARS} characters")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as error:
        raise SandboxViolationError(f"syntax error: {error.msg}") from error
    for node in ast.walk(tree):
        _check_node(node)
    return tree


def _check_node(node: ast.AST) -> None:
    if not isinstance(node, ALLOWED_NODES):
        hint = _REJECTION_HINTS.get(type(node), f"'{type(node).__name__}' is not allowed")
        raise SandboxViolationError(hint)
    if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("_")):
        raise SandboxViolationError(f"name '{node.id}' is not allowed")
    if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in BANNED_ATTRIBUTES):
        raise SandboxViolationError(f"attribute '{node.attr}' is not allowed")
    if isinstance(node, ast.Constant):
        _check_constant(node)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in ALLOWED_CALL_NAMES:
        raise SandboxViolationError(f"call to '{node.func.id}' is not allowed")


def _check_constant(node: ast.Constant) -> None:
    value = node.value
    if isinstance(value, bool):
        return
    if isinstance(value, int) and abs(value) > MAX_INT_LITERAL:
        raise SandboxViolationError(f"integer literal exceeds {MAX_INT_LITERAL}")
    if isinstance(value, str) and len(value) > MAX_STRING_LITERAL:
        raise SandboxViolationError("string literal is too long")
    if isinstance(value, bytes | complex):
        raise SandboxViolationError("bytes and complex literals are not allowed")


class _RestrictedSdk:
    """Exposes only the SDK methods a persona is entitled to call."""

    def __init__(self, sdk: StrataSceneSDK, allowed: frozenset[str]) -> None:
        self._sdk = sdk
        self._allowed = allowed

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name not in self._allowed:
            raise SandboxViolationError(f"sdk.{name} is not available to this persona")
        method: Callable[..., Any] = getattr(self._sdk, name)
        return method


def _make_tracer(deadline: float, max_events: int) -> Callable[[FrameType, str, Any], Any]:
    events = 0

    def tracer(frame: FrameType, event: str, arg: Any) -> Any:  # noqa: ANN401
        nonlocal events
        events += 1
        if events > max_events:
            raise SandboxLimitError("instruction cap exceeded")
        if time.monotonic() > deadline:
            raise SandboxLimitError("execution timeout")
        return tracer

    return tracer


class CodeModeSandbox:
    """AST-validated, zero-import, zero-filesystem, zero-network executor for LLM-written scene scripts."""

    def __init__(
        self,
        timeout_secs: float = CODE_MODE_TIMEOUT_SECS,
        max_trace_events: int = CODE_MODE_MAX_TRACE_EVENTS,
    ) -> None:
        self._timeout_secs = timeout_secs
        self._max_trace_events = max_trace_events

    def execute(
        self, code: str, sdk: StrataSceneSDK, allowed_methods: frozenset[str] = frozenset(SDK_METHODS)
    ) -> CodeExecutionResult:
        started = time.monotonic()
        script_sha256 = hash_script(code)
        try:
            tree = validate_script(code)
        except SandboxViolationError as error:
            return CodeExecutionResult(
                success=False, ast_valid=False, script_sha256=script_sha256, error=str(error), duration_ms=0
            )

        logs: list[str] = []

        def captured_print(*args: object) -> None:
            if len(logs) < MAX_LOG_LINES:
                logs.append(" ".join(str(arg) for arg in args)[:MAX_LOG_CHARS])

        namespace: dict[str, Any] = {
            "__builtins__": {**SAFE_BUILTINS, "print": captured_print},
            "sdk": _RestrictedSdk(sdk, allowed_methods),
            "math": math,
        }
        calls_before = len(sdk.call_log)
        mutations_before = sdk.mutation_count
        rejections_before = len(sdk.rejections)
        failure: str | None = None
        compiled = compile(tree, "<code_mode>", "exec")
        tracer = _make_tracer(started + self._timeout_secs, self._max_trace_events)
        previous_trace = sys.gettrace()
        sys.settrace(tracer)
        try:
            exec(compiled, namespace)  # noqa: S102
        except SandboxLimitError as limit:
            failure = f"sandbox limit: {limit}"
        except SandboxViolationError as violation:
            failure = str(violation)
        except Exception as runtime_error:  # noqa: BLE001
            failure = f"{type(runtime_error).__name__}: {runtime_error}"
        finally:
            sys.settrace(previous_trace)

        return CodeExecutionResult(
            success=failure is None,
            ast_valid=True,
            stdout_logs=logs,
            mutations_applied=sdk.mutation_count - mutations_before,
            sdk_calls_count=len(sdk.call_log) - calls_before,
            guardrail_rejections=sdk.rejections[rejections_before:],
            script_sha256=script_sha256,
            error=failure,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
