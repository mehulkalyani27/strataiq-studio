from pathlib import Path

import ezdxf
import pytest

from strataiq_studio import cli
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from support import DRAWING_SCRIPTS, ScriptedLlm


@pytest.fixture
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "storage"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_STORAGE_ROOT", str(root))
    monkeypatch.setattr("strataiq_studio.tower.ingest.get_llm_provider", lambda _settings: ScriptedLlm(DRAWING_SCRIPTS))
    return root


def test_build_showcase_runs_the_whole_pipeline_without_a_database(
    storage: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    drawing = build_sample_floor_dxf(tmp_path / "flat.dxf", variant="2bhk")
    assert cli.main(["build-showcase", str(drawing), "--floors", "1-3", "--local-tracking"]) == 0
    out = capsys.readouterr().out
    page = Path(next(line for line in out.splitlines() if "walkable page" in line).split(": ", 1)[1])
    assert page.is_file() and page.name == "walkable_showcase.html"
    assert {"scene.glb", "template_manifest.json", "drawing_spec.md"} <= {p.name for p in page.parent.iterdir()}
    assert (storage / "mlflow" / "mlflow.db").is_file()


@pytest.mark.parametrize("floors", ["0", "3-2", "x", "2-y"])
def test_floor_ranges_are_validated(floors: str, tmp_path: Path) -> None:
    drawing = build_sample_floor_dxf(tmp_path / "flat.dxf", variant="2bhk")
    with pytest.raises(SystemExit):
        cli.main(["build-showcase", str(drawing), "--floors", floors])


def test_failures_are_reported_loudly_with_exit_code_one(
    storage: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["build-showcase", str(tmp_path / "missing.dxf"), "--local-tracking"]) == 1
    assert "Drawing not found" in capsys.readouterr().err
    bare = tmp_path / "bare.dxf"
    document = ezdxf.new("R2010")
    document.modelspace().add_line((0, 0), (5, 0))
    document.saveas(str(bare))
    assert cli.main(["build-showcase", str(bare), "--local-tracking"]) == 1
    assert "enclosed rooms" in capsys.readouterr().err
