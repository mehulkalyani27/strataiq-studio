import math
from dataclasses import dataclass

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from strataiq_studio.errors import PreflightFailedError
from strataiq_studio.ingestion.datum import is_core_name
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.models import Level, OpeningKind, Room
from strataiq_studio.tower.models import TourStop, UnitShell

Point2 = tuple[float, float]
EYE_HEIGHT_M = 1.6
MIN_LOOK_DISTANCE_M = 0.5
MIN_TOUR_ROOM_SQM = 3.0
MAX_TOUR_STOPS = 6
SPAWN_INSET_M = 1.2
CIRCULATION_KEYS = ("corridor", "lobby", "passage", "landing")


@dataclass
class PlayableLevel:
    unit_shells: list[UnitShell]
    spawn_position: tuple[float, float, float]
    spawn_yaw_deg: float
    tour: list[TourStop]


def _eligible(room: Room) -> bool:
    lowered = room.name.lower()
    return not is_core_name(room.name) and not any(key in lowered for key in CIRCULATION_KEYS)


def unit_shells(spec: DrawingSpec, storey_id: str) -> list[UnitShell]:
    """Pick shells are the spec's units, so the GLB, the manifest and the inventory share one id per unit."""
    return [
        UnitShell(
            local_id=unit.id,
            name=unit.name,
            polygon=unit.polygon,
            centroid=unit.centroid,
            area_sqm=round(unit.area_sqm, 2),
            room_ids=unit.room_ids,
        )
        for unit in spec.units_detected
        if unit.storey_id == storey_id
    ]


def _inside_a_room(point: Point, rooms: list[Room]) -> Polygon | None:
    return next((poly for poly in (Polygon(r.polygon) for r in rooms) if poly.contains(point)), None)


def _spawn(level: Level) -> tuple[Point2, Point2]:
    """Just inside the door nearest the outline (the entrance); a storey without doors starts in its largest room."""
    rooms = [r for r in level.rooms if r.polygon]
    pool = [r for r in rooms if _eligible(r)] or rooms
    if not pool:
        raise PreflightFailedError(f"storey {level.id} has no room to place the spawn in")
    doors = [o for o in level.openings if o.kind is OpeningKind.DOOR]
    if not doors:
        largest = max((Polygon(r.polygon) for r in pool), key=lambda p: p.area)
        spot = largest.representative_point()
        return (spot.x, spot.y), (largest.centroid.x + 1.0, largest.centroid.y)
    outline = unary_union([Polygon(r.polygon) for r in rooms]).convex_hull
    door = min(doors, key=lambda o: Point(o.position).distance(outline.exterior))
    nearest = min((Polygon(r.polygon) for r in pool), key=lambda p: p.distance(Point(door.position)))
    direction = (nearest.centroid.x - door.position[0], nearest.centroid.y - door.position[1])
    length = math.hypot(*direction) or 1.0
    candidate = Point(
        door.position[0] + direction[0] / length * SPAWN_INSET_M,
        door.position[1] + direction[1] / length * SPAWN_INSET_M,
    )
    host = _inside_a_room(candidate, pool)
    if host is not None:
        return (candidate.x, candidate.y), (host.centroid.x, host.centroid.y)
    spot = nearest.representative_point()
    return (spot.x, spot.y), (nearest.centroid.x, nearest.centroid.y)


def _tour(rooms: list[Room], start: Point2, storey_id: str) -> list[TourStop]:
    remaining = [r for r in rooms if _eligible(r) and Polygon(r.polygon).area >= MIN_TOUR_ROOM_SQM]
    stops: list[tuple[Room, Point2]] = []
    here = start
    while remaining and len(stops) < MAX_TOUR_STOPS:
        nearest = min(remaining, key=lambda r: Point(here).distance(Polygon(r.polygon).centroid))
        spot = Polygon(nearest.polygon).representative_point()
        stops.append((nearest, (spot.x, spot.y)))
        remaining.remove(nearest)
        here = (spot.x, spot.y)
    result = []
    for index, (room, position) in enumerate(stops):
        target = (
            stops[index + 1][1]
            if index + 1 < len(stops)
            else (Polygon(room.polygon).centroid.x, Polygon(room.polygon).centroid.y)
        )
        if math.dist(target, position) < MIN_LOOK_DISTANCE_M:
            target = (position[0] + 1.0, position[1])
        result.append(
            TourStop(
                id=f"{storey_id}_stop_{index + 1:02d}",
                label=room.name,
                position_xyz=(round(position[0], 3), EYE_HEIGHT_M, round(position[1], 3)),
                look_at_xyz=(round(target[0], 3), EYE_HEIGHT_M, round(target[1], 3)),
            )
        )
    return result


def build_playable(level: Level, spec: DrawingSpec) -> PlayableLevel:
    """Unit shells, spawn and tour of one storey, taken from its geometry; incomplete sources are rejected earlier."""
    spawn, look = _spawn(level)
    yaw = math.degrees(math.atan2(look[0] - spawn[0], -(look[1] - spawn[1])))
    return PlayableLevel(
        unit_shells=unit_shells(spec, level.id),
        spawn_position=(round(spawn[0], 3), EYE_HEIGHT_M, round(spawn[1], 3)),
        spawn_yaw_deg=round(yaw, 1),
        tour=_tour(list(level.rooms), spawn, level.id),
    )
