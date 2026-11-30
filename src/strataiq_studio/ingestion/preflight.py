from strataiq_studio.errors import PreflightFailedError
from strataiq_studio.ingestion.parsed import ParsedDrawing
from strataiq_studio.models import OpeningKind


def validate_drawing(parsed: ParsedDrawing) -> None:
    """Rejects sources the walkable model cannot be built from, naming what geometry was not found."""
    levels = parsed.plan.levels
    walls = sum(len(level.walls) for level in levels)
    rooms = sum(len(level.rooms) for level in levels)
    missing: list[str] = []
    if not walls:
        missing.append(
            "wall geometry: no IfcWall bodies"
            if parsed.source_format == "IFC"
            else "wall geometry: no parallel line pairs 6-45 cm apart and no long single lines were found"
        )
    if not rooms:
        missing.append(
            "enclosed rooms: no IfcSpace with a usable footprint"
            if parsed.source_format == "IFC"
            else "enclosed rooms: the wall lines never close into a loop; check for large gaps in the walls "
            "or explode/clean the drawing so wall faces are continuous"
        )
    if not parsed.unit_polygons:
        missing.append("a dwelling outline: no group of rooms joined by doors could be formed")
    if not any(o.kind is OpeningKind.DOOR for level in levels for o in level.openings):
        missing.append(
            "at least one door: no IfcDoor on a walkable storey"
            if parsed.source_format == "IFC"
            else "at least one door: no door-swing arc with a leaf line and no wall gap was found"
        )
    if missing:
        counts = ", ".join(f"{layer['name']} ({sum(layer['entities'].values())})" for layer in parsed.layers) or "none"
        raise PreflightFailedError(
            f"The {parsed.source_format} source is incomplete. Missing "
            + "; ".join(missing)
            + f". Scale {parsed.scale.factor_to_m} m per unit ({parsed.scale.method.value}); "
            + f"{len(levels)} walkable storeys, {walls} walls, {rooms} rooms found. Layers: {counts}."
        )
