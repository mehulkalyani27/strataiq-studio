from pathlib import Path

import pytest

from strataiq_studio import cli
from strataiq_studio.ai_tagging.classifier import Tag, passes_gate
from strataiq_studio.contracts import load_schema
from strataiq_studio.errors import UnsupportedSourceFormatError
from strataiq_studio.ingestion.source_format import SourceFormat, detect_source_format
from strataiq_studio.models import BundleManifest, PipelineStage
from strataiq_studio.optimization.optimize_glb import BundleBudget


@pytest.mark.parametrize("schema_name", ["floorplan", "manifest"])
def test_schemas_load(schema_name: str) -> None:
    assert load_schema(schema_name)["type"] == "object"


def test_pipeline_stages() -> None:
    assert [stage.value for stage in PipelineStage] == [
        "QUEUED", "PARSING", "RECONSTRUCTING", "BAKING", "COMPRESSING", "READY", "FAILED",
    ]


def test_manifest_model_matches_schema_keys() -> None:
    assert set(BundleManifest.model_fields) == set(load_schema("manifest")["required"])


def test_confidence_gate() -> None:
    ontology = frozenset({"wall"})
    assert passes_gate(Tag("wall", 0.85), ontology)
    assert not passes_gate(Tag("wall", 0.84), ontology)
    assert not passes_gate(Tag("door", 0.99), ontology)


def test_source_format_detection() -> None:
    assert detect_source_format(Path("plan.DXF")) is SourceFormat.DXF
    with pytest.raises(UnsupportedSourceFormatError):
        detect_source_format(Path("plan.pdf"))


def test_budget_violations() -> None:
    assert BundleBudget(1, 121, 1).violations() == ["draw_calls"]


def test_cli_without_command_prints_help() -> None:
    assert cli.main([]) == 0
