import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from strataiq_studio.errors import DrawingParseError, PipelineExecutionError

ODA_ENV_VAR = "ODA_FILE_CONVERTER"
CONVERTER_TIMEOUT_SECS = 180
LIBREDWG_ENV_VAR = "LIBREDWG_DWG2DXF"
LIBREDWG_PATHS = ("/opt/homebrew/bin/dwg2dxf", "/usr/local/bin/dwg2dxf", "/usr/bin/dwg2dxf")
ODA_MACOS_PATHS = (
    "/Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter",
    "/Applications/ODA File Converter.app/Contents/MacOS/ODAFileConverter",
)


def find_oda_converter() -> str | None:
    configured = os.environ.get(ODA_ENV_VAR)
    candidates: list[str | None] = [configured] if configured else []
    candidates += [shutil.which("ODAFileConverter"), *ODA_MACOS_PATHS]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def find_libredwg_converter() -> str | None:
    configured = os.environ.get(LIBREDWG_ENV_VAR)
    candidates: list[str | None] = [configured] if configured else []
    candidates += [shutil.which("dwg2dxf"), *LIBREDWG_PATHS]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def _run_oda(converter: str, dwg_path: Path, out_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="strataiq-oda-in-") as source_dir:
        shutil.copy2(dwg_path, Path(source_dir) / dwg_path.name)
        command = [converter, source_dir, str(out_dir), "ACAD2018", "DXF", "0", "1", dwg_path.name]
        subprocess.run(command, check=True, capture_output=True, timeout=CONVERTER_TIMEOUT_SECS)  # noqa: S603


def convert_dwg_to_dxf(dwg_path: Path, out_dir: Path) -> Path:
    """DWG -> DXF with a local converter (ODA File Converter, else LibreDWG's dwg2dxf); never touches the source."""
    oda = find_oda_converter()
    libredwg = find_libredwg_converter()
    if oda is None and libredwg is None:
        raise PipelineExecutionError(
            "dwg-conversion",
            "Reading .dwg needs a local converter and none was found. "
            "Install LibreDWG (macOS: `brew install libredwg`, "
            f"then dwg2dxf is on PATH or set {LIBREDWG_ENV_VAR}) or the free ODA File Converter "
            f"(set {ODA_ENV_VAR}); alternatively upload a .dxf export of the drawing"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    produced = out_dir / f"{dwg_path.stem}.dxf"
    try:
        if oda is not None:
            _run_oda(oda, dwg_path, out_dir)
        else:
            command = [str(libredwg), "-y", "-o", str(produced), str(dwg_path)]
            result = subprocess.run(  # noqa: S603
                command, check=False, capture_output=True, timeout=CONVERTER_TIMEOUT_SECS, text=True
            )
            if not produced.is_file() or produced.stat().st_size == 0:
                raise DrawingParseError(f"dwg2dxf produced no DXF (exit {result.returncode}): {result.stderr[-400:]}")
    except (subprocess.SubprocessError, OSError) as error:
        raise DrawingParseError(f"the DWG converter failed: {error}") from error
    if not produced.is_file():
        raise DrawingParseError("the DWG converter produced no DXF")
    return produced
