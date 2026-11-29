from strataiq_studio.errors import PreflightFailedError
from strataiq_studio.ingestion.dxf_parser import LAYER_KEYWORDS, ParsedDrawing
from strataiq_studio.models import OpeningKind


def _expected(kind: str) -> str:
    return f"a layer whose name contains one of {list(LAYER_KEYWORDS[kind])}"


def validate_drawing(parsed: ParsedDrawing) -> None:
    """Rejects drawings the walkable model cannot be built from, naming exactly what is missing."""
    level = parsed.plan.levels[0]
    missing: list[str] = []
    if not level.walls:
        missing.append(f"wall geometry: expected {_expected('wall')}")
    if not level.rooms:
        missing.append(f"closed room boundaries: expected {_expected('room')}")
    if not parsed.unit_polygons:
        missing.append(f"a closed unit outline: expected {_expected('unit')}")
    if not any(opening.kind is OpeningKind.DOOR for opening in level.openings):
        missing.append(f"at least one door: expected door blocks on {_expected('door')}")
    if missing:
        found = ", ".join(f"{layer['name']} ({layer['kind']})" for layer in parsed.layers) or "none"
        raise PreflightFailedError(
            "The drawing is incomplete. Missing " + "; ".join(missing) + f". Layers found: {found}."
        )
