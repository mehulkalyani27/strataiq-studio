import asyncio
import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from strataiq_studio.agents.orchestrator import DesignOrchestrator
from strataiq_studio.config import Settings
from strataiq_studio.errors import AiDesignError, PipelineExecutionError
from strataiq_studio.llm.base import LlmCodeResponse, extract_python_block
from strataiq_studio.llm.claude_cli_provider import ISOLATION_FLAGS, ClaudeCliProvider
from strataiq_studio.llm.factory import get_llm_provider
from strataiq_studio.models import AgentProvider, HitlOverridePatch
from strataiq_studio.observability.mlflow_tracker import MlflowRunTracker
from support import GOOD_SCRIPTS, ScriptedLlm
from test_multi_persona_lineage import make_ctx, run


def test_mlflow_parent_child_runs_metrics_and_artifacts(
    job_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    from mlflow.tracking import MlflowClient  # noqa: PLC0415

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    tracker = MlflowRunTracker(uri, "strataiq-test")
    result = run(DesignOrchestrator(ScriptedLlm(GOOD_SCRIPTS), tracker=tracker), make_ctx(job_dir))

    assert result.mlflow_run_id
    client = MlflowClient(tracking_uri=uri)
    parent = client.get_run(result.mlflow_run_id)
    assert parent.data.tags["tenant_id"] == "tenant-a"
    assert parent.data.tags["project_id"] == "proj-1"
    assert parent.data.tags["agent_provider"] == "CLAUDE_CLI"
    assert parent.data.tags["source_sha256"] == "a" * 64
    assert parent.data.metrics["critic_final_score"] == 1.0
    assert parent.data.metrics["guardrail_rejection_rate"] == 0.0
    assert parent.data.metrics["total_agent_duration_ms"] >= 0
    assert parent.info.status == "FINISHED"

    children = client.search_runs(
        [parent.info.experiment_id], filter_string=f"tags.`mlflow.parentRunId` = '{result.mlflow_run_id}'"
    )
    assert len(children) == len(result.steps) == 5
    for child in children:
        assert {"duration_ms", "ast_valid", "guardrail_rejections", "critic_score"} <= set(child.data.metrics)

    artifacts = {a.path for a in client.list_artifacts(result.mlflow_run_id, "strataiq")}
    assert {"strataiq/hitl_override_patch.json", "strataiq/lineage.json", "strataiq/code_mode_scripts"} <= artifacts

    patch = HitlOverridePatch.model_validate_json((job_dir / "hitl_override_patch.json").read_text())
    assert patch.ai_design_audit is not None
    assert patch.ai_design_audit.mlflow_run_id == result.mlflow_run_id

    tracker.log_human_feedback(result.mlflow_run_id, {"human_acceptance_rate": 0.75, "human_override_rate": 0.25})
    metrics = client.get_run(result.mlflow_run_id).data.metrics
    assert (metrics["human_acceptance_rate"], metrics["human_override_rate"]) == (0.75, 0.25)


def test_unreachable_mlflow_fails_loudly_with_the_tracking_uri(job_dir: Path) -> None:
    tracker = MlflowRunTracker("http://127.0.0.1:9", "strataiq-test")
    with pytest.raises(PipelineExecutionError, match=r"MLFLOW_TRACKING_URI=http://127\.0\.0\.1:9"):
        run(DesignOrchestrator(ScriptedLlm(GOOD_SCRIPTS), tracker=tracker), make_ctx(job_dir))


def _fake_claude(directory: Path, body: str) -> str:
    script = directory / "fake_claude.py"
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _generate(provider: ClaudeCliProvider, system: str = "system", user: str = "user") -> LlmCodeResponse:
    return asyncio.run(provider.generate_code(system, user, {}))


OK_BODY = """
import json, sys
text = "Here you go:\\n```python\\nsdk.set_lighting('studio_soft', 45, 180, 3500, 1.0)\\n```\\ndone"
usage = {"input_tokens": 100, "cache_creation_input_tokens": 15, "cache_read_input_tokens": 5, "output_tokens": 30}
print(json.dumps({"type": "result", "is_error": False, "result": text, "usage": usage,
                  "modelUsage": {"claude-sonnet-5-5": {}}, "total_cost_usd": 0.01}))
"""


def test_claude_cli_provider_extracts_code_model_tokens_and_cost(tmp_path: Path) -> None:
    response = _generate(ClaudeCliProvider(_fake_claude(tmp_path, OK_BODY), 10))
    assert response.code == "sdk.set_lighting('studio_soft', 45, 180, 3500, 1.0)"
    assert response.model_id == "claude-sonnet-5-5"
    assert (response.prompt_tokens, response.completion_tokens) == (120, 30)
    assert response.metadata["total_cost_usd"] == 0.01


def test_claude_cli_is_isolated_and_the_context_travels_on_stdin(tmp_path: Path) -> None:
    binary = _fake_claude(
        tmp_path,
        """
        import json, os, sys
        stdin = sys.stdin.read()
        report = {"argv": sys.argv[1:], "stdin": stdin, "entries": len(os.listdir("."))}
        print(json.dumps({"is_error": False, "result": "```python\\nprint(%r)\\n```" % json.dumps(report)}))
        """,
    )
    code = _generate(
        ClaudeCliProvider(binary, 10, model="claude-opus-5-5"), "PERSONA RULES", "SECRET DRAWING CONTEXT"
    ).code
    report = json.loads(eval(code.removeprefix("print(").removesuffix(")")))  # noqa: S307
    assert report["stdin"] == "SECRET DRAWING CONTEXT" and "SECRET DRAWING CONTEXT" not in report["argv"]
    assert report["argv"][report["argv"].index("--system-prompt") + 1] == "PERSONA RULES"
    assert report["argv"][report["argv"].index("--model") + 1] == "claude-opus-5-5"
    for flag in (
        "--tools",
        "--setting-sources",
        "--no-session-persistence",
        "--disable-slash-commands",
        "--strict-mcp-config",
    ):
        assert flag in report["argv"] and flag in ISOLATION_FLAGS
    assert "--bare" not in report["argv"]
    assert report["entries"] == 0


def test_claude_cli_failures_report_the_reason_exit_code_and_stderr(tmp_path: Path) -> None:
    failing = _fake_claude(
        tmp_path,
        """
        import json, sys
        print(json.dumps({"is_error": True, "result": "Not logged in · Please run /login"}))
        sys.stderr.write("auth required")
        sys.exit(1)
        """,
    )
    with pytest.raises(PipelineExecutionError, match="Not logged in") as raised:
        _generate(ClaudeCliProvider(failing, 10))
    assert raised.value.exit_code == 1 and "auth required" in str(raised.value)
    soft = _fake_claude(tmp_path, 'import json\nprint(json.dumps({"is_error": True, "result": "overloaded"}))\n')
    with pytest.raises(PipelineExecutionError, match="overloaded"):
        _generate(ClaudeCliProvider(soft, 10))


def test_claude_cli_provider_timeout_missing_binary_and_bad_output(tmp_path: Path) -> None:
    slow = _fake_claude(tmp_path, "import time\ntime.sleep(30)\n")
    with pytest.raises(PipelineExecutionError, match="timed out"):
        _generate(ClaudeCliProvider(slow, 1))
    with pytest.raises(PipelineExecutionError, match="could not be started"):
        _generate(ClaudeCliProvider("/nonexistent/claude", 5))
    plain = _fake_claude(tmp_path, 'print("not json")\n')
    with pytest.raises(PipelineExecutionError, match="not a JSON object"):
        _generate(ClaudeCliProvider(plain, 5))


def test_extract_python_block_rules() -> None:
    assert extract_python_block("x\n```python\nprint(1)\n```\ny\n```python\nprint(2)\n```") == "print(1)"
    assert extract_python_block("```py\nprint(3)\n```") == "print(3)"
    assert extract_python_block("```bash\nrm -rf /\n```") == ""
    assert extract_python_block("print(4)") == "print(4)"


def test_provider_factory_selects_by_agent_provider(tmp_path: Path) -> None:
    assert get_llm_provider(Settings(agent_provider=AgentProvider.DISABLED)) is None
    assert get_llm_provider(Settings(agent_provider=AgentProvider.CLAUDE_CLI)).provider is AgentProvider.CLAUDE_CLI  # type: ignore[union-attr]
    with pytest.raises(AiDesignError):
        get_llm_provider(Settings(agent_provider=AgentProvider.LOCAL_VLLM, local_vllm_base_url=""))
    vllm = get_llm_provider(Settings(agent_provider=AgentProvider.LOCAL_VLLM, local_vllm_base_url="http://vllm:8000"))
    assert vllm is not None and vllm.provider is AgentProvider.LOCAL_VLLM
