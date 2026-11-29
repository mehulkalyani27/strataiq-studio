from strataiq_studio.errors import PreflightFailedError
from strataiq_studio.ingestion.dxf_parser import ParsedDrawing
from strataiq_studio.models import OpeningKind


def validate_drawing(parsed: ParsedDrawing) -> None:
    """Rejects drawings the walkable model cannot be built from, naming what geometry was not found."""
    level = parsed.plan.levels[0]
    missing: list[str] = []
    if not level.walls:
        missing.append("wall geometry: no parallel line pairs 6-45 cm apart and no long single lines were found")
    if not level.rooms:
        missing.append(
            "enclosed rooms: the wall lines never close into a loop; check for large gaps in the walls "
            "or explode/clean the drawing so wall faces are continuous"
        )
    if not parsed.unit_polygons:
        missing.append("a dwelling outline: no group of rooms joined by doors could be formed")
    if not any(opening.kind is OpeningKind.DOOR for opening in level.openings):
        missing.append("at least one door: no door-swing arc with a leaf line and no wall gap was found")
    if missing:
        counts = ", ".join(f"{layer['name']} ({sum(layer['entities'].values())})" for layer in parsed.layers) or "none"
        raise PreflightFailedError(
            "The drawing is incomplete. Missing "
            + "; ".join(missing)
            + f". Scale {parsed.scale.factor_to_m} m per unit ({parsed.scale.method.value}); "
            + f"{len(level.walls)} walls, {len(level.rooms)} rooms found. Entities per layer: {counts}."
        )
