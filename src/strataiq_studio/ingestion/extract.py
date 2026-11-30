import json
from dataclasses import dataclass
from pathlib import Path

from strataiq_studio.constants import DRAWING_SPEC_FILENAME, FLOORPLAN_FILENAME
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.ingestion.datum import RebasedDrawing, rebase_to_datum
from strataiq_studio.ingestion.drawing_spec import build_drawing_spec, render_markdown
from strataiq_studio.ingestion.dwg_converter import convert_dwg_to_dxf
from strataiq_studio.ingestion.dxf_parser import parse_dxf
from strataiq_studio.ingestion.ifc_parser import parse_ifc
from strataiq_studio.ingestion.parsed import ParsedDrawing
from strataiq_studio.ingestion.preflight import validate_drawing
from strataiq_studio.ingestion.source_format import SourceFormat, SourceSignature, validate_source
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.lineage.tracker import sha256_file, sha256_json
from strataiq_studio.storage.atomic import atomic_write_text


@dataclass
class SpecArtifacts:
    spec: DrawingSpec
    markdown_path: Path
    floorplan_path: Path
    parsed: ParsedDrawing
    rebased: RebasedDrawing
    signature: SourceSignature


def spec_twin_sha256(spec: DrawingSpec) -> str:
    return sha256_json(spec.as_dict())


def _parse(source: Path, signature: SourceSignature, workspace: Path) -> tuple[ParsedDrawing, str | None]:
    if signature.format is SourceFormat.IFC:
        return parse_ifc(source), None
    if signature.format is SourceFormat.DWG:
        return parse_dxf(convert_dwg_to_dxf(source, workspace / "converted")), source.name
    return parse_dxf(source), None


def extract_drawing_spec(source: Path, workspace: Path) -> SpecArtifacts:
    """Stage 1, pure code: validated .ifc/.dwg/.dxf -> `drawing_spec.md` + `floorplan.json` (its machine twin)."""
    signature = validate_source(source)
    workspace.mkdir(parents=True, exist_ok=True)
    parsed, converted_from = _parse(source, signature, workspace)
    validate_drawing(parsed)
    rebased = rebase_to_datum(parsed)
    spec = build_drawing_spec(
        parsed,
        rebased,
        filename=source.name,
        sha256=sha256_file(source),
        signature=signature,
        converted_from=converted_from,
    )
    payload = {**rebased.plan.model_dump(mode="json"), "drawing_spec": spec.as_dict()}
    validate_against_contract("floorplan", payload)
    floorplan_path = workspace / FLOORPLAN_FILENAME
    atomic_write_text(floorplan_path, json.dumps(payload, indent=2))
    markdown_path = workspace / DRAWING_SPEC_FILENAME
    atomic_write_text(markdown_path, render_markdown(spec, spec_twin_sha256(spec)))
    return SpecArtifacts(spec, markdown_path, floorplan_path, parsed, rebased, signature)
