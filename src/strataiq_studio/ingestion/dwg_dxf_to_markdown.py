import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from strataiq_studio.constants import FLOORPLAN_FILENAME
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.errors import DrawingParseError, UnsupportedSourceFormatError
from strataiq_studio.ingestion.drawing_spec import build_drawing_spec, render_markdown
from strataiq_studio.ingestion.dxf_parser import ParsedDrawing, parse_dxf
from strataiq_studio.ingestion.preflight import validate_drawing
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.lineage.tracker import sha256_file, sha256_json
from strataiq_studio.models import FloorPlan
from strataiq_studio.storage.atomic import atomic_write_text
from strataiq_studio.tower.geometry import RebasedDrawing, rebase_to_datum

DRAWING_SPEC_FILENAME = "drawing_spec.md"
ODA_ENV_VAR = "ODA_FILE_CONVERTER"
ODA_TIMEOUT_SECS = 120
ODA_MACOS_PATHS = (
    "/Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter",
    "/Applications/ODA File Converter.app/Contents/MacOS/ODAFileConverter",
)


@dataclass
class SpecArtifacts:
    spec: DrawingSpec
    markdown_path: Path
    floorplan_path: Path
    parsed: ParsedDrawing
    rebased: RebasedDrawing
    working_dxf: Path


def find_oda_converter() -> str | None:
    configured = os.environ.get(ODA_ENV_VAR)
    candidates: list[str | None] = [configured] if configured else []
    candidates += [shutil.which("ODAFileConverter"), *ODA_MACOS_PATHS]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def convert_dwg_to_dxf(dwg_path: Path, out_dir: Path) -> Path:
    """Convert a DWG to DXF with the ODA File Converter; clear error when it is not installed."""
    converter = find_oda_converter()
    if converter is None:
        raise UnsupportedSourceFormatError(
            "Reading .dwg needs the free ODA File Converter (set ODA_FILE_CONVERTER), or upload a .dxf export"
        )
    with tempfile.TemporaryDirectory(prefix="strataiq-oda-in-") as source_dir:
        shutil.copy2(dwg_path, Path(source_dir) / dwg_path.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        command = [converter, source_dir, str(out_dir), "ACAD2018", "DXF", "0", "1", dwg_path.name]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=ODA_TIMEOUT_SECS)  # noqa: S603
        except (subprocess.SubprocessError, OSError) as error:
            raise DrawingParseError(f"ODA File Converter failed: {error}") from error
    produced = out_dir / f"{dwg_path.stem}.dxf"
    if not produced.is_file():
        raise DrawingParseError("ODA File Converter produced no DXF")
    return produced


def convert_drawing_to_spec(
    drawing_path: Path, workspace: Path, *, ceiling_height_m: float = 2.7, overall_length_m: float | None = None
) -> SpecArtifacts:
    """Stage 1, pure code: .dwg/.dxf -> `drawing_spec.md` + `floorplan.json` (its machine-readable twin)."""
    suffix = drawing_path.suffix.lower()
    if suffix not in {".dwg", ".dxf"}:
        raise UnsupportedSourceFormatError(f"unsupported drawing format: {drawing_path.suffix}")
    workspace.mkdir(parents=True, exist_ok=True)
    source_sha = sha256_file(drawing_path)
    converted_from: str | None = None
    working = drawing_path
    if suffix == ".dwg":
        working = convert_dwg_to_dxf(drawing_path, workspace / "converted")
        converted_from = drawing_path.name

    parsed = parse_dxf(working, ceiling_height_m=ceiling_height_m, overall_length_m=overall_length_m)
    validate_drawing(parsed)
    rebased = rebase_to_datum(parsed)
    spec = build_drawing_spec(
        parsed, rebased, filename=drawing_path.name, sha256=source_sha, file_format="DXF", converted_from=converted_from
    )

    plan = FloorPlan(units="meters", origin_rebased=True, levels=rebased.plan.levels)
    payload = {**plan.model_dump(mode="json"), "drawing_spec": spec.as_dict()}
    validate_against_contract("floorplan", payload)
    floorplan_path = workspace / FLOORPLAN_FILENAME
    atomic_write_text(floorplan_path, json.dumps(payload, indent=2))
    markdown = render_markdown(spec, spec_twin_sha256(spec))
    markdown_path = workspace / DRAWING_SPEC_FILENAME
    atomic_write_text(markdown_path, markdown)
    return SpecArtifacts(spec, markdown_path, floorplan_path, parsed, rebased, working)


def spec_twin_sha256(spec: DrawingSpec) -> str:
    return sha256_json(spec.as_dict())
