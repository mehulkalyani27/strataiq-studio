import math
from dataclasses import dataclass, field

from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import polygonize, unary_union

from strataiq_studio.errors import DrawingParseError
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
TARGET_UNIT_AREA_SQM = 80.0
MAX_SYNTHETIC_UNITS = 8
SPAWN_INSET_M = 1.2
CIRCULATION_KEYS = ("corridor", "lobby", "passage", "landing")

SYNTHETIC_ROOMS = "SYNTHETIC_ROOMS"
SYNTHETIC_UNITS = "SYNTHETIC_UNITS"
SPAWN_FROM_ROOM = "SPAWN_FROM_ROOM"
AUTO_TOUR = "AUTO_TOUR"


@dataclass
class PlayableGeometry:
    rooms: list[Room]
    unit_shells: list[UnitShell]
    spawn_position: tuple[float, float, float]
    spawn_yaw_deg: float
    tour: list[TourStop]
    fallbacks: list[str] = field(default_factory=list)


def _polygonize_walls(plan: FloorPlan) -> list[Polygon]:
    lines = [LineString([w.start, w.end]) for w in plan.levels[0].walls]
    if not lines:
        return []
    return [p for p in polygonize(unary_union(lines)) if p.area >= MIN_ROOM_AREA_SQM]


def ensure_rooms(plan: FloorPlan, fallbacks: list[str]) -> list[Room]:
    rooms = list(plan.levels[0].rooms)
    if rooms:
        return rooms
    fallbacks.append(SYNTHETIC_ROOMS)
    faces = _polygonize_walls(plan)
    if not faces:
        points = [p for w in plan.levels[0].walls for p in (w.start, w.end)]
        if not points:
            raise DrawingParseError("the drawing has no usable geometry")
        xs, zs = [p[0] for p in points], [p[1] for p in points]
        faces = [Polygon([(min(xs), min(zs)), (max(xs), min(zs)), (max(xs), max(zs)), (min(xs), max(zs))])]
    return [
        Room(id=f"room_{i:02d}", name=f"Space {i}", polygon=[(x, z) for x, z in list(face.exterior.coords)[:-1]])
        for i, face in enumerate(sorted(faces, key=lambda f: (f.centroid.x, f.centroid.y)), start=1)
    ]


def _eligible(room: Room) -> bool:
    lowered = room.name.lower()
    return not is_core_name(room.name) and not any(key in lowered for key in CIRCULATION_KEYS)


def _unit_id(index: int) -> str:
    return f"U{index:02d}"


def _shell(local_index: int, name: str, polygon: Polygon, rooms: list[Room], *, synthetic: bool) -> UnitShell:
    centroid = polygon.centroid
    return UnitShell(
        local_id=_unit_id(local_index),
        name=name,
        polygon=[(round(x, 3), round(z, 3)) for x, z in list(polygon.exterior.coords)[:-1]],
        centroid=(round(centroid.x, 3), round(centroid.y, 3)),
        area_sqm=round(polygon.area, 2),
        synthetic=synthetic,
        room_ids=[r.id for r in rooms],
    )


def _rooms_inside(polygon: Polygon, rooms: list[Room]) -> list[Room]:
    return [r for r in rooms if polygon.contains(Polygon(r.polygon).representative_point())]


def _synthetic_units(rooms: list[Room], plan: FloorPlan) -> list[tuple[str, Polygon, list[Room]]]:
    pool = [r for r in rooms if _eligible(r)] or rooms
    shapes = {r.id: Polygon(r.polygon) for r in pool}
    total_area = sum(s.area for s in shapes.values())
    count = max(1, min(MAX_SYNTHETIC_UNITS, round(total_area / TARGET_UNIT_AREA_SQM), len(pool)))
    centroids = [shapes[r.id].centroid for r in pool]
    spread_x = max(c.x for c in centroids) - min(c.x for c in centroids)
    spread_z = max(c.y for c in centroids) - min(c.y for c in centroids)
    axis = 0 if spread_x >= spread_z else 1
    ordered = sorted(
        pool,
        key=lambda r: (
            (shapes[r.id].centroid.x, shapes[r.id].centroid.y)
            if axis == 0
            else (shapes[r.id].centroid.y, shapes[r.id].centroid.x)
        ),
    )
    chunks = [ordered[i * len(ordered) // count : (i + 1) * len(ordered) // count] for i in range(count)]
    units = []
    for chunk in (c for c in chunks if c):
        hull = MultiPoint([pt for r in chunk for pt in shapes[r.id].exterior.coords]).convex_hull
        units.append(
            (
                "Unit",
                hull if isinstance(hull, Polygon) else unary_union([shapes[r.id] for r in chunk]).convex_hull,
                chunk,
            )
        )
    return units


def build_unit_shells(
    rooms: list[Room], unit_polygons: list[UnitPolygon], plan: FloorPlan, fallbacks: list[str]
) -> list[UnitShell]:
    candidates: list[tuple[str, Polygon, list[Room], bool]] = []
    if unit_polygons:
        for unit in unit_polygons:
            polygon = Polygon(unit.polygon)
            candidates.append((unit.name, polygon, _rooms_inside(polygon, rooms), False))
    else:
        fallbacks.append(SYNTHETIC_UNITS)
        candidates = [(name, polygon, members, True) for name, polygon, members in _synthetic_units(rooms, plan)]
    candidates.sort(key=lambda item: (round(item[1].centroid.x, 1), item[1].centroid.y))
    return [
        _shell(index, name if not synthetic else f"Unit {index}", polygon, members, synthetic=synthetic)
        for index, (name, polygon, members, synthetic) in enumerate(candidates, start=1)
    ]


def _inside_a_room(point: Point, rooms: list[Room]) -> Polygon | None:
    return next((poly for poly in (Polygon(r.polygon) for r in rooms) if poly.contains(point)), None)


def _entry_spawn(plan: FloorPlan, rooms: list[Room], fallbacks: list[str]) -> tuple[Point2, Point2]:
    shapes = [Polygon(r.polygon) for r in rooms if r.polygon]
    outline = unary_union(shapes).convex_hull
    doors = [o for o in plan.levels[0].openings if o.kind is OpeningKind.DOOR]
    pool = [r for r in rooms if _eligible(r)] or rooms
    target = max((Polygon(r.polygon) for r in pool), key=lambda p: p.area)
    if doors:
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
        return (nearest.representative_point().x, nearest.representative_point().y), (
            nearest.centroid.x,
            nearest.centroid.y,
        )
    fallbacks.append(SPAWN_FROM_ROOM)
    spot = target.representative_point()
    return (spot.x, spot.y), (target.centroid.x, target.centroid.y)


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
    """Everything the runtime needs to be walkable even from a thin drawing: rooms, unit shells, spawn, tour."""
    fallbacks: list[str] = []
    rooms = ensure_rooms(plan, fallbacks)
    shells = build_unit_shells(rooms, unit_polygons, plan, fallbacks)
    spawn, look = _entry_spawn(plan, rooms, fallbacks)
    tour = _tour(rooms, spawn)
    if tour:
        fallbacks.append(AUTO_TOUR)
    yaw = math.degrees(math.atan2(look[0] - spawn[0], -(look[1] - spawn[1])))
    return PlayableGeometry(
        rooms, shells, (round(spawn[0], 3), EYE_HEIGHT_M, round(spawn[1], 3)), round(yaw, 1), tour, fallbacks
    )
