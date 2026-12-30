import json
from pathlib import Path

import ezdxf
import pytest

from strataiq_studio import cli
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.ingestion.sample_ifc import build_sample_building_ifc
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
    assert cli.main(["build-showcase", str(drawing), "--local-tracking"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("READY (1 floor(s))")
    page = Path(next(line for line in out.splitlines() if "walkable page" in line).split(": ", 1)[1])
    assert page.is_file() and page.name == "walkable_showcase.html"
    assert {"scene.glb", "template_manifest.json", "drawing_spec.md"} <= {p.name for p in page.parent.iterdir()}
    assert (storage / "mlflow" / "mlflow.db").is_file()


def test_an_ifc_model_builds_with_no_configuration(
    storage: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = build_sample_building_ifc(tmp_path / "tower.ifc")
    assert cli.main(["build-showcase", str(model), "--local-tracking"]) == 0
    assert capsys.readouterr().out.startswith("READY (2 floor(s))")


@pytest.mark.parametrize("flag", ["--floors", "--vibe", "--unit-prefix", "--floor-height", "--tower-id"])
def test_configuration_flags_no_longer_exist(flag: str, tmp_path: Path) -> None:
    drawing = build_sample_floor_dxf(tmp_path / "flat.dxf", variant="2bhk")
    with pytest.raises(SystemExit):
        cli.main(["build-showcase", str(drawing), flag, "1"])


def test_drawing_to_spec_reads_ifc_and_rejects_spoofed_files(
    storage: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = build_sample_building_ifc(tmp_path / "b.ifc")
    assert cli.main(["drawing-to-spec", str(model), "--workspace", str(tmp_path / "ws")]) == 0
    assert (tmp_path / "ws" / "drawing_spec.md").is_file()
    spoof = tmp_path / "spoof.dwg"
    spoof.write_bytes(model.read_bytes())
    assert cli.main(["drawing-to-spec", str(spoof)]) == 1
    assert "content is a IFC file" in capsys.readouterr().err


def test_failures_are_reported_loudly_with_exit_code_one(
    storage: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["build-showcase", str(tmp_path / "missing.dxf"), "--local-tracking"]) == 1
    assert "Source file not found" in capsys.readouterr().err
    bare = tmp_path / "bare.dxf"
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 6
    document.modelspace().add_line((0, 0), (5, 0), dxfattribs={"layer": "A-WALL"})
    document.saveas(str(bare))
    assert cli.main(["build-showcase", str(bare), "--local-tracking"]) == 1
    assert "enclosed rooms" in capsys.readouterr().err


def test_check_conformance_reports_json_and_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = build_sample_floor_dxf(tmp_path / "good.dxf")
    assert cli.main(["check-conformance", str(good)]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"profile": "ncs-v1", "violations": []}
    bad = build_sample_floor_dxf(tmp_path / "bad.dxf", scrambled_layers=True)
    assert cli.main(["check-conformance", str(bad)]) == cli.EXIT_NONCONFORMING
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["profile"].startswith("ncs-v1 (closest of") and {v["rule"] for v in report["violations"]} >= {
        "DXF-LAYER-NAME"
    }
    missing = tmp_path / "x.obj"
    missing.write_text("o")
    assert cli.main(["check-conformance", str(missing)]) == 1
    assert "not an approved source format" in capsys.readouterr().err
