import math
from dataclasses import dataclass

from shapely.geometry import Polygon

from strataiq_studio.ingestion.dxf_parser import ParsedDrawing, UnitPolygon
from strataiq_studio.models import FloorPlan, Level, Opening, OpeningKind, Room, Wall

Point2 = tuple[float, float]
CORE_KEYWORDS = ("lift", "elevator", "stair", "core", "shaft")


def is_core_name(name: str) -> bool:
    lowered = name.lower()
    return any(key in lowered for key in CORE_KEYWORDS)


def _all_points(plan: FloorPlan) -> list[Point2]:
    level = plan.levels[0]
    points = [p for wall in level.walls for p in (wall.start, wall.end)]
    points += [p for room in level.rooms for p in room.polygon]
    return points


def bbox_center(plan: FloorPlan) -> Point2:
    points = _all_points(plan)
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    return ((min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2)


def core_centroid(plan: FloorPlan) -> Point2 | None:
    cores = [Polygon(room.polygon) for room in plan.levels[0].rooms if is_core_name(room.name)]
    total = sum(core.area for core in cores)
    if not cores or total <= 0:
        return None
    return (sum(c.centroid.x * c.area for c in cores) / total, sum(c.centroid.y * c.area for c in cores) / total)


DOOR_ON_WALL_TOLERANCE_M = 0.3
MIN_WALL_PIECE_M = 0.05


def split_walls_at_doors(walls: list[Wall], openings: list[Opening]) -> list[Wall]:
    """Cut a doorway-wide gap into every wall a door sits on, so colliders and geometry leave the door walkable."""
    doors = [o for o in openings if o.kind is OpeningKind.DOOR]
    result: list[Wall] = []
    for wall in walls:
        dx, dz = wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]
        length = math.hypot(dx, dz)
        cuts: list[tuple[float, float]] = []
        for door in doors:
            px, pz = door.position[0] - wall.start[0], door.position[1] - wall.start[1]
            along = (px * dx + pz * dz) / length if length else 0.0
            across = abs(px * dz - pz * dx) / length if length else math.inf
            if across <= DOOR_ON_WALL_TOLERANCE_M and 0.0 <= along <= length:
                cuts.append((max(0.0, along - door.width / 2), min(length, along + door.width / 2)))
        if not cuts:
            result.append(wall)
            continue
        cursor = 0.0
        for start, end in sorted(cuts):
            if start - cursor > MIN_WALL_PIECE_M:
                result.append(_piece(wall, dx / length, dz / length, cursor, start))
            cursor = max(cursor, end)
        if length - cursor > MIN_WALL_PIECE_M:
            result.append(_piece(wall, dx / length, dz / length, cursor, length))
    return result


def _piece(wall: Wall, ux: float, uz: float, start: float, end: float) -> Wall:
    return Wall(
        start=(round(wall.start[0] + ux * start, 4), round(wall.start[1] + uz * start, 4)),
        end=(round(wall.start[0] + ux * end, 4), round(wall.start[1] + uz * end, 4)),
        thickness=wall.thickness,
        height=wall.height,
    )


def _shift(point: Point2, datum: Point2) -> Point2:
    return (point[0] - datum[0], point[1] - datum[1])


@dataclass
class RebasedDrawing:
    plan: FloorPlan
    unit_polygons: list[UnitPolygon]
    datum_xy: Point2
    datum_source: str
    core_local: Point2 | None


def rebase_to_datum(drawing: ParsedDrawing) -> RebasedDrawing:
    """Move the drawing into a local frame whose origin is the structural core (or the bbox centre)."""
    core = core_centroid(drawing.plan)
    datum = core if core is not None else bbox_center(drawing.plan)
    level = drawing.plan.levels[0]
    local_level = Level(
        id=level.id,
        elevation=0.0,
        walls=[
            Wall(start=_shift(w.start, datum), end=_shift(w.end, datum), thickness=w.thickness, height=w.height)
            for w in level.walls
        ],
        rooms=[Room(id=r.id, name=r.name, polygon=[_shift(p, datum) for p in r.polygon]) for r in level.rooms],
        openings=[
            Opening(id=o.id, kind=o.kind, position=_shift(o.position, datum), width=o.width) for o in level.openings
        ],
    )
    return RebasedDrawing(
        plan=FloorPlan(units="meters", origin_rebased=True, levels=[local_level]),
        unit_polygons=[UnitPolygon(u.name, [_shift(p, datum) for p in u.polygon]) for u in drawing.unit_polygons],
        datum_xy=datum,
        datum_source="CORE" if core is not None else "BBOX",
        core_local=(0.0, 0.0) if core is not None else None,
    )
