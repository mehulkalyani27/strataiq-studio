import json
import os
from collections.abc import Iterator
from pathlib import Path

import ifcopenshell.api.owner.settings as ifc_owner_settings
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


@pytest.fixture(autouse=True)
def reset_ifc_owner_settings() -> Iterator[None]:
    yield
    ifc_owner_settings.factory_reset()  # type: ignore[no-untyped-call]


@pytest.fixture
def floorplan() -> FloorPlan:
    return FloorPlan.model_validate(FLOORPLAN_DICT)


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "job"
    directory.mkdir()
    (directory / FLOORPLAN_FILENAME).write_text(json.dumps(FLOORPLAN_DICT))
    return directory


@pytest.fixture
def mlflow_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("TEST_MLFLOW_URI", uri)
    return uri


@pytest.fixture
def pipeline_env(mlflow_uri: str) -> None:
    """Everything a floor ingest needs from the outside world: an MLflow backend."""
