import tempfile
from pathlib import Path

from strataiq_studio.conformance.cad import load_layer_profiles, match_dxf
from strataiq_studio.conformance.ifc import PROFILE_ID as IFC_PROFILE_ID
from strataiq_studio.conformance.ifc import check_ifc
from strataiq_studio.errors import ConformanceError, Violation
from strataiq_studio.ingestion.dwg_converter import convert_dwg_to_dxf
from strataiq_studio.ingestion.source_format import SourceFormat, validate_source


def evaluate(source_format: SourceFormat, path: Path) -> tuple[str, list[Violation]]:
    """The profile the file matched, or when it fails, the name of the closest one with its violations."""
    if source_format is SourceFormat.IFC:
        return IFC_PROFILE_ID, check_ifc(path)
    profile, violations = match_dxf(path)
    if not violations:
        return profile.id, violations
    accepted = ", ".join(candidate.id for candidate in load_layer_profiles())
    return f"{profile.id} (closest of the accepted layer standards: {accepted})", violations


def check_conformance(source_format: SourceFormat, path: Path) -> str:
    """Raises ConformanceError unless the file meets a StrataIQ profile for its format (DWG: pass its DXF).

    Returns the id of the profile it matched.
    """
    profile, violations = evaluate(source_format, path)
    if violations:
        raise ConformanceError(profile, violations)
    return profile


def evaluate_source(source: Path) -> tuple[str, list[Violation]]:
    """Format gate, then the profile check; a DWG is converted to DXF in a scratch directory first."""
    signature = validate_source(source)
    if signature.format is not SourceFormat.DWG:
        return evaluate(signature.format, source)
    with tempfile.TemporaryDirectory(prefix="strataiq-conformance-") as scratch:
        return evaluate(SourceFormat.DXF, convert_dwg_to_dxf(source, Path(scratch)))
