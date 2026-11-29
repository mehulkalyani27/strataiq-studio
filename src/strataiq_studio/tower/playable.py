import math
from dataclasses import dataclass

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from strataiq_studio.errors import PreflightFailedError
from strataiq_studio.ingestion.dxf_parser import UnitPolygon
from strataiq_studio.models import FloorPlan, OpeningKind, Room
from strataiq_studio.tower.geometry import is_core_name
from strataiq_studio.tower.models import TourStop, UnitShell

Point2 = tuple[float, float]
EYE_HEIGHT_M = 1.6
MIN_LOOK_DISTANCE_M = 0.5
MIN_ROOM_AREA_SQM = 2.0
MIN_TOUR_ROOM_SQM = 3.0
MAX_TOUR_STOPS = 6
SPAWN_INSET_M = 1.2
CIRCULATION_KEYS = ("corridor", "lobby", "passage", "landing")


@dataclass
class PlayableGeometry:
    rooms: list[Room]
    unit_shells: list[UnitShell]
    spawn_position: tuple[float, float, float]
    spawn_yaw_deg: float
    tour: list[TourStop]


def _eligible(room: Room) -> bool:
    lowered = room.name.lower()
    return not is_core_name(room.name) and not any(key in lowered for key in CIRCULATION_KEYS)


def _unit_id(index: int) -> str:
    return f"U{index:02d}"


def _shell(local_index: int, name: str, polygon: Polygon, rooms: list[Room]) -> UnitShell:
    centroid = polygon.centroid
    return UnitShell(
        local_id=_unit_id(local_index),
        name=name,
        polygon=[(round(x, 3), round(z, 3)) for x, z in list(polygon.exterior.coords)[:-1]],
        centroid=(round(centroid.x, 3), round(centroid.y, 3)),
        area_sqm=round(polygon.area, 2),
        room_ids=[r.id for r in rooms],
    )


def _rooms_inside(polygon: Polygon, rooms: list[Room]) -> list[Room]:
    return [r for r in rooms if polygon.contains(Polygon(r.polygon).representative_point())]


def build_unit_shells(rooms: list[Room], unit_polygons: list[UnitPolygon]) -> list[UnitShell]:
    candidates = [(unit.name, Polygon(unit.polygon)) for unit in unit_polygons]
    candidates.sort(key=lambda item: (round(item[1].centroid.x, 1), item[1].centroid.y))
    return [
        _shell(index, name, polygon, _rooms_inside(polygon, rooms))
        for index, (name, polygon) in enumerate(candidates, start=1)
    ]


def _inside_a_room(point: Point, rooms: list[Room]) -> Polygon | None:
    return next((poly for poly in (Polygon(r.polygon) for r in rooms) if poly.contains(point)), None)


def _entry_spawn(plan: FloorPlan, rooms: list[Room]) -> tuple[Point2, Point2]:
    shapes = [Polygon(r.polygon) for r in rooms if r.polygon]
    outline = unary_union(shapes).convex_hull
    doors = [o for o in plan.levels[0].openings if o.kind is OpeningKind.DOOR]
    pool = [r for r in rooms if _eligible(r)]
    if not pool or not doors:
        raise PreflightFailedError(
            "The drawing needs at least one habitable room and one door to place the entry spawn"
        )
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


def _tour(rooms: list[Room], start: Point2) -> list[TourStop]:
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
                id=f"stop_{index + 1:02d}",
                label=room.name,
                position_xyz=(round(position[0], 3), EYE_HEIGHT_M, round(position[1], 3)),
                look_at_xyz=(round(target[0], 3), EYE_HEIGHT_M, round(target[1], 3)),
            )
        )
    return result


def build_playable(plan: FloorPlan, unit_polygons: list[UnitPolygon]) -> PlayableGeometry:
    """Rooms, unit shells, spawn and tour taken from the drawing; incomplete drawings are rejected earlier."""
    rooms = list(plan.levels[0].rooms)
    shells = build_unit_shells(rooms, unit_polygons)
    spawn, look = _entry_spawn(plan, rooms)
    tour = _tour(rooms, spawn)
    yaw = math.degrees(math.atan2(look[0] - spawn[0], -(look[1] - spawn[1])))
    return PlayableGeometry(rooms, shells, (round(spawn[0], 3), EYE_HEIGHT_M, round(spawn[1], 3)), round(yaw, 1), tour)
