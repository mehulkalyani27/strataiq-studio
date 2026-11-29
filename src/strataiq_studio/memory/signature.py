import statistics

from shapely.geometry import Polygon

from strataiq_studio.code_mode.catalog import room_type_of
from strataiq_studio.constants import COMPACT_AREA_SQM, HIGH_CEILING_M, STANDARD_AREA_SQM
from strataiq_studio.memory.models import ArchitecturalSignature
from strataiq_studio.models import FloorPlan, OpeningKind


def extract_signature(floorplan: FloorPlan) -> ArchitecturalSignature:
    rooms = [room for level in floorplan.levels for room in level.rooms]
    polygons = [Polygon(room.polygon) for room in rooms]
    heights = [wall.height for level in floorplan.levels for wall in level.walls]
    bounds = [polygon.bounds for polygon in polygons if not polygon.is_empty]
    aspect = 1.0
    if bounds:
        width = max(b[2] for b in bounds) - min(b[0] for b in bounds)
        depth = max(b[3] for b in bounds) - min(b[1] for b in bounds)
        short, long_side = sorted((width, depth))
        aspect = round(long_side / short, 3) if short > 0 else 1.0
    return ArchitecturalSignature(
        room_count=len(rooms),
        total_area_sqm=round(sum(polygon.area for polygon in polygons), 2),
        ceiling_height_m=round(statistics.median(heights), 2) if heights else 0.0,
        room_types=sorted({room_type_of(room.name) for room in rooms}),
        window_count=sum(1 for level in floorplan.levels for o in level.openings if o.kind is OpeningKind.WINDOW),
        aspect_ratio=aspect,
    )


def signature_tags(signature: ArchitecturalSignature, tower_id: str | None = None) -> list[str]:
    area = signature.total_area_sqm
    size = "compact" if area < COMPACT_AREA_SQM else "standard" if area < STANDARD_AREA_SQM else "large"
    tags = [f"room_type:{room_type}" for room_type in signature.room_types] + [f"size:{size}"]
    if signature.ceiling_height_m >= HIGH_CEILING_M:
        tags.append("ceiling:high")
    if tower_id:
        tags.append(f"tower:{tower_id}")
    return sorted(tags)
