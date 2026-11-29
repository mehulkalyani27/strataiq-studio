import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from strataiq_studio.constants import FLOORPLAN_FILENAME  # noqa: E402
from strataiq_studio.models import FloorPlan  # noqa: E402

FLOORPLAN_DICT = {
    "units": "meters",
    "origin_rebased": True,
    "levels": [
        {
            "id": "L0",
            "elevation": 0.0,
            "walls": [
                {"start": [0, 0], "end": [5, 0], "thickness": 0.2, "height": 2.8},
                {"start": [5, 0], "end": [5, 4], "thickness": 0.2, "height": 2.8},
                {"start": [5, 4], "end": [0, 4], "thickness": 0.2, "height": 2.8},
                {"start": [0, 4], "end": [0, 0], "thickness": 0.2, "height": 2.8},
            ],
            "openings": [{"id": "D1", "kind": "DOOR", "position": [4.5, 0], "width": 0.9}],
            "rooms": [{"id": "living", "name": "Living", "polygon": [[0, 0], [5, 0], [5, 4], [0, 4]]}],
        }
    ],
}


@pytest.fixture
def floorplan() -> FloorPlan:
    return FloorPlan.model_validate(FLOORPLAN_DICT)


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "job"
    directory.mkdir()
    (directory / FLOORPLAN_FILENAME).write_text(json.dumps(FLOORPLAN_DICT))
    return directory


FAKE_BLENDER = """\
import sys

import numpy as np
import trimesh

source, target = sys.argv[sys.argv.index("--") + 1 :][:2]
scene = trimesh.load(source, file_type="glb")
for name, geometry in scene.geometry.items():
    if name.startswith(("wall_", "floor_", "ceiling_", "furn_")):
        colours = np.tile([200, 190, 170, 255], (len(geometry.vertices), 1)).astype(np.uint8)
        geometry.visual = trimesh.visual.ColorVisuals(geometry, vertex_colors=colours)
scene.export(target, file_type="glb")
"""


@pytest.fixture
def fake_blender(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in `blender` that vertex-colours the model; real Cycles baking is not run in tests."""
    import stat  # noqa: PLC0415
    import sys  # noqa: PLC0415

    script = tmp_path / "fake_blender.py"
    script.write_text(f"#!{sys.executable}\n{FAKE_BLENDER}")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("BLENDER_BIN", str(script))
    return script


@pytest.fixture
def mlflow_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("TEST_MLFLOW_URI", uri)
    return uri


@pytest.fixture
def pipeline_env(fake_blender: Path, mlflow_uri: str) -> None:
    """Everything a floor ingest needs from the outside world: Blender and an MLflow backend."""
