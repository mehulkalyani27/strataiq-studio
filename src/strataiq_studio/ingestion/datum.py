import math
from dataclasses import dataclass, replace

from shapely.geometry import Polygon

from strataiq_studio.ingestion.parsed import ElementInfo, ParsedDrawing, SlabInfo, UnitPolygon
from strataiq_studio.models import FloorPlan, Level, Opening, OpeningKind, Room, Wall

Point2 = tuple[float, float]
CORE_KEYWORDS = ("lift", "elevator", "stair", "core", "shaft")


def is_core_name(name: str) -> bool:
    lowered = name.lower()
    return any(key in lowered for key in CORE_KEYWORDS)


def _all_points(plan: FloorPlan) -> list[Point2]:
    points = [p for level in plan.levels for wall in level.walls for p in (wall.start, wall.end)]
    points += [p for level in plan.levels for room in level.rooms for p in room.polygon]
    return points


def bbox_center(plan: FloorPlan) -> Point2:
    points = _all_points(plan)
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    return ((min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2)


def core_centroid(plan: FloorPlan) -> Point2 | None:
    cores = [Polygon(room.polygon) for level in plan.levels for room in level.rooms if is_core_name(room.name)]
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


def _shift_all(points: list[Point2], datum: Point2) -> list[Point2]:
    return [_shift(p, datum) for p in points]


@dataclass
class RebasedDrawing:
    """The drawing in its local frame: plan coordinates relative to `datum_xy`, elevations to `datum_elevation_m`."""

    plan: FloorPlan
    unit_polygons: list[UnitPolygon]
    slabs: list[SlabInfo]
    elements: list[ElementInfo]
    datum_xy: Point2
    datum_elevation_m: float
    datum_source: str
    core_local: Point2 | None


def _local_level(level: Level, datum: Point2, datum_elevation: float) -> Level:
    return Level(
        id=level.id,
        elevation=round(level.elevation - datum_elevation, 6),
        walls=[
            Wall(start=_shift(w.start, datum), end=_shift(w.end, datum), thickness=w.thickness, height=w.height)
            for w in level.walls
        ],
        rooms=[Room(id=r.id, name=r.name, polygon=_shift_all(r.polygon, datum)) for r in level.rooms],
        openings=[
            Opening(id=o.id, kind=o.kind, position=_shift(o.position, datum), width=o.width) for o in level.openings
        ],
    )


def rebase_to_datum(drawing: ParsedDrawing) -> RebasedDrawing:
    """Normalise to a local datum (0, 0, 0): the core (or bbox centre) in plan, the lowest floor in height."""
    core = core_centroid(drawing.plan)
    datum = core if core is not None else bbox_center(drawing.plan)
    datum_elevation = min(level.elevation for level in drawing.plan.levels)
    return RebasedDrawing(
        plan=FloorPlan(
            units="meters",
            origin_rebased=True,
            levels=[_local_level(level, datum, datum_elevation) for level in drawing.plan.levels],
        ),
        unit_polygons=[replace(u, polygon=_shift_all(u.polygon, datum)) for u in drawing.unit_polygons],
        slabs=[replace(s, polygon=_shift_all(s.polygon, datum)) for s in drawing.slabs],
        elements=[replace(e, footprint=_shift_all(e.footprint, datum)) for e in drawing.elements],
        datum_xy=datum,
        datum_elevation_m=datum_elevation,
        datum_source="CORE" if core is not None else "BBOX",
        core_local=(0.0, 0.0) if core is not None else None,
    )
