import asyncio
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from strataiq_studio.agents.orchestrator import DesignOrchestrator
from strataiq_studio.config import Settings
from strataiq_studio.errors import AiDesignError, PipelineExecutionError
from strataiq_studio.llm.base import LlmCodeResponse, extract_python_block
from strataiq_studio.llm.factory import get_llm_provider
from strataiq_studio.llm.gemini_cli_provider import GeminiCliProvider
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
    assert parent.data.tags["agent_provider"] == "GEMINI_CLI"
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


def _fake_gemini(directory: Path, body: str) -> str:
    script = directory / "fake_gemini.py"
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _generate(provider: GeminiCliProvider) -> LlmCodeResponse:
    return asyncio.run(provider.generate_code("system", "user", {}))


def test_gemini_cli_provider_extracts_code_model_and_tokens(tmp_path: Path) -> None:
    binary = _fake_gemini(
        tmp_path,
        """
        import json
        text = "Here you go:\\n```python\\nsdk.set_lighting('studio_soft', 45, 180, 3500, 1.0)\\n```\\ndone"
        stats = {"models": {"gemini-2.5-pro": {"tokens": {"prompt": 120, "candidates": 30}}}}
        print(json.dumps({"response": text, "stats": stats}))
        """,
    )
    response = _generate(GeminiCliProvider(binary, 10))
    assert response.code == "sdk.set_lighting('studio_soft', 45, 180, 3500, 1.0)"
    assert response.model_id == "gemini-2.5-pro"
    assert (response.prompt_tokens, response.completion_tokens) == (120, 30)


def test_gemini_cli_provider_runs_in_an_empty_scratch_directory(tmp_path: Path) -> None:
    binary = _fake_gemini(
        tmp_path,
        """
        import json, os
        print(json.dumps({"response": "```python\\nprint(%r)\\n```" % str(len(os.listdir(".")))}))
        """,
    )
    assert _generate(GeminiCliProvider(binary, 10)).code == "print('0')"


@pytest.mark.parametrize(("code", "message"), [(1, "general error"), (42, "input error"), (53, "turn limit")])
def test_gemini_cli_provider_exit_codes_and_stderr_are_reported(tmp_path: Path, code: int, message: str) -> None:
    binary = _fake_gemini(tmp_path, f"import sys\nsys.stderr.write('quota exhausted')\nsys.exit({code})\n")
    with pytest.raises(PipelineExecutionError, match=message) as raised:
        _generate(GeminiCliProvider(binary, 10))
    assert raised.value.exit_code == code and "quota exhausted" in str(raised.value)


def test_gemini_cli_provider_timeout_missing_binary_and_cli_error(tmp_path: Path) -> None:
    slow = _fake_gemini(tmp_path, "import time\ntime.sleep(30)\n")
    with pytest.raises(PipelineExecutionError, match="timed out"):
        _generate(GeminiCliProvider(slow, 1))
    with pytest.raises(PipelineExecutionError, match="could not be started"):
        _generate(GeminiCliProvider("/nonexistent/gemini", 5))
    erroring = _fake_gemini(tmp_path, 'import json\nprint(json.dumps({"error": {"message": "quota"}}))\n')
    with pytest.raises(PipelineExecutionError, match="reported an error"):
        _generate(GeminiCliProvider(erroring, 5))
    plain = _fake_gemini(tmp_path, 'print("not json")\n')
    with pytest.raises(PipelineExecutionError, match="not JSON"):
        _generate(GeminiCliProvider(plain, 5))


def test_extract_python_block_rules() -> None:
    assert extract_python_block("x\n```python\nprint(1)\n```\ny\n```python\nprint(2)\n```") == "print(1)"
    assert extract_python_block("```py\nprint(3)\n```") == "print(3)"
    assert extract_python_block("```bash\nrm -rf /\n```") == ""
    assert extract_python_block("print(4)") == "print(4)"


def test_provider_factory_selects_by_agent_provider(tmp_path: Path) -> None:
    assert get_llm_provider(Settings(agent_provider=AgentProvider.DISABLED)) is None
    assert get_llm_provider(Settings(agent_provider=AgentProvider.GEMINI_CLI)).provider is AgentProvider.GEMINI_CLI  # type: ignore[union-attr]
    assert get_llm_provider(Settings(agent_provider=AgentProvider.API_LITELLM)).provider is AgentProvider.API_LITELLM  # type: ignore[union-attr]
    with pytest.raises(AiDesignError):
        get_llm_provider(Settings(agent_provider=AgentProvider.LOCAL_VLLM, local_vllm_base_url=""))
    vllm = get_llm_provider(Settings(agent_provider=AgentProvider.LOCAL_VLLM, local_vllm_base_url="http://vllm:8000"))
    assert vllm is not None and vllm.provider is AgentProvider.LOCAL_VLLM
