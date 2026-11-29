import math
import re
from dataclasses import dataclass

from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from strataiq_studio.ingestion.cad_primitives import DoorSwing, Label, Point2, Seg
from strataiq_studio.ingestion.walls import WallPiece
from strataiq_studio.models import OpeningKind

MIN_ROOM_AREA_SQM = 1.5
MIN_GAP_M = 0.4
MAX_DWELLING_SQM = 150.0
MAX_DOOR_WIDTH_M = 1.8
PASSAGE_SOURCE = "PASSAGE_CLOSURE"
TIP_ON_WALL_M = 0.1
MIN_HALL_HALF_WIDTH_M = 0.4
GLAZING_THICKNESS_RATIO = 1.25
MAX_GAP_M = 4.0
GAP_ANGLE_TOLERANCE_DEG = 3.0
GAP_OFFSET_TOLERANCE_M = 0.12
FREE_END_TOLERANCE_M = 0.06
COVERED_FRACTION = 0.7
GLAZING_OFFSET_M = 0.3
GLAZING_SPAN_FRACTION = 0.6
OPENING_DEDUPE_FRACTION = 0.5
ROOM_SIMPLIFY_M = 0.02
CLOSING_M = 0.06
UNIT_OUTLINE_BUFFER_M = 0.15
MIN_NAME_LETTERS = 3
LETTERS = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass(frozen=True)
class FoundOpening:
    kind: OpeningKind
    position: Point2
    width: float
    source: str
    direction: Point2


@dataclass(frozen=True)
class FoundRoom:
    polygon: list[Point2]
    name: str | None


def _unit(a: Point2, b: Point2) -> Point2:
    length = math.dist(a, b) or 1.0
    return ((b[0] - a[0]) / length, (b[1] - a[1]) / length)


def _covered(line: LineString, walls: BaseGeometry) -> float:
    return line.intersection(walls).length / line.length if line.length else 1.0


def _spans_gap(hinge: Point2, end: Point2, pieces: list[WallPiece]) -> bool:
    """The closed leaf runs along a wall: the hinge sits on one wall end, the leaf tip on another, in line with both."""
    axis = _unit(hinge, end)
    inline = [
        p
        for p in pieces
        if abs(p.direction[0] * axis[1] - p.direction[1] * axis[0]) <= math.sin(math.radians(GAP_ANGLE_TOLERANCE_DEG))
    ]
    at_hinge = any(p.quad().distance(Point(hinge)) <= p.thickness / 2 + FREE_END_TOLERANCE_M for p in inline)
    at_tip = any(p.quad().distance(Point(end)) <= p.thickness / 2 + FREE_END_TOLERANCE_M for p in inline)
    return at_hinge and at_tip


def _door_openings(swings: list[DoorSwing], pieces: list[WallPiece]) -> tuple[list[FoundOpening], list[WallPiece]]:
    walls = unary_union([p.quad() for p in pieces]) if pieces else Polygon()
    openings: list[FoundOpening] = []
    bridges: list[WallPiece] = []
    for swing in swings:
        ends = (swing.closed_end, swing.open_end)
        end = min(
            ends,
            key=lambda e: (
                Point(e).distance(walls) > TIP_ON_WALL_M,
                _covered(LineString([swing.hinge, e]), walls),
                Point(e).distance(walls),
            ),
        )
        line = LineString([swing.hinge, end])
        centre = ((swing.hinge[0] + end[0]) / 2, (swing.hinge[1] + end[1]) / 2)
        openings.append(FoundOpening(OpeningKind.DOOR, centre, swing.radius, "DOOR_SWING", _unit(swing.hinge, end)))
        if _covered(line, walls) < COVERED_FRACTION:
            bridges.append(WallPiece(swing.hinge, end, 0.0, swing.layer, "OPENING_BRIDGE"))
    return openings, bridges


def _free_ends(pieces: list[WallPiece]) -> list[tuple[int, Point2, Point2]]:
    quads = [p.quad().buffer(FREE_END_TOLERANCE_M) for p in pieces]
    found: list[tuple[int, Point2, Point2]] = []
    for index, piece in enumerate(pieces):
        ux, uy = piece.direction
        for point, outward in ((piece.start, (-ux, -uy)), (piece.end, (ux, uy))):
            if not any(i != index and quads[i].contains(Point(point)) for i in range(len(pieces))):
                found.append((index, point, outward))
    return found


def _gap_openings(
    pieces: list[WallPiece], leftovers: list[Seg], rejected: list[WallPiece], existing: list[FoundOpening]
) -> tuple[list[FoundOpening], list[WallPiece]]:
    ends = _free_ends(pieces)
    used: set[int] = set()
    candidates: list[tuple[float, int, int]] = []
    for i, (piece_i, point_i, out_i) in enumerate(ends):
        for j in range(i + 1, len(ends)):
            piece_j, point_j, out_j = ends[j]
            if piece_i == piece_j:
                continue
            gap = math.dist(point_i, point_j)
            if not MIN_GAP_M <= gap <= MAX_GAP_M:
                continue
            axis = _unit(point_i, point_j)
            facing = out_i[0] * axis[0] + out_i[1] * axis[1] > math.cos(math.radians(GAP_ANGLE_TOLERANCE_DEG))
            facing_back = out_j[0] * axis[0] + out_j[1] * axis[1] < -math.cos(math.radians(GAP_ANGLE_TOLERANCE_DEG))
            if facing and facing_back:
                candidates.append((gap, i, j))
    openings: list[FoundOpening] = []
    bridges: list[WallPiece] = []
    for gap, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        used.update({i, j})
        a, b = ends[i][1], ends[j][1]
        centre = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if any(math.dist(centre, o.position) < OPENING_DEDUPE_FRACTION * max(gap, o.width) for o in existing):
            continue
        thickness = (pieces[ends[i][0]].thickness + pieces[ends[j][0]].thickness) / 2
        kind = OpeningKind.WINDOW if _has_glazing(a, b, leftovers, rejected) else OpeningKind.DOOR
        if kind is OpeningKind.DOOR and gap > MAX_DOOR_WIDTH_M:
            bridges.append(WallPiece(a, b, thickness, pieces[ends[i][0]].layer, PASSAGE_SOURCE))
            continue
        source = "GAP_GLAZING" if kind is OpeningKind.WINDOW else "GAP_DOORWAY"
        openings.append(FoundOpening(kind, centre, gap, source, _unit(a, b)))
        bridges.append(WallPiece(a, b, thickness, pieces[ends[i][0]].layer, "OPENING_BRIDGE"))
    return openings, bridges


def _has_glazing(a: Point2, b: Point2, leftovers: list[Seg], rejected: list[WallPiece]) -> bool:
    axis = LineString([a, b])
    zone = axis.buffer(GLAZING_OFFSET_M, cap_style="flat")
    parallel = 0
    for seg in leftovers:
        line = LineString([seg.a, seg.b])
        if line.length and line.intersection(zone).length >= GLAZING_SPAN_FRACTION * axis.length:
            parallel += 1
    for piece in rejected:
        line = LineString([piece.start, piece.end])
        if line.length and line.intersection(zone).length >= GLAZING_SPAN_FRACTION * axis.length:
            parallel += 2
    return parallel >= 2  # noqa: PLR2004


def _touches_end(piece: WallPiece, end: Point2, other: WallPiece) -> bool:
    ux, uy = piece.direction
    ox, oy = other.direction
    parallel = abs(ux * oy - uy * ox) <= math.sin(math.radians(GAP_ANGLE_TOLERANCE_DEG))
    reach = other.thickness / 2 + FREE_END_TOLERANCE_M
    return parallel and other.quad().distance(Point(end)) <= reach


def split_glazing(pieces: list[WallPiece]) -> tuple[list[WallPiece], list[FoundOpening], list[WallPiece]]:
    """A thin pair of lines spanning the gap between two thicker collinear walls is a window, not a wall."""
    walls: list[WallPiece] = []
    windows: list[FoundOpening] = []
    bridges: list[WallPiece] = []
    for piece in pieces:
        thick = [o for o in pieces if o is not piece and o.thickness >= GLAZING_THICKNESS_RATIO * piece.thickness]
        ends_ok = (
            any(_touches_end(piece, piece.start, o) for o in thick)
            and any(_touches_end(piece, piece.end, o) for o in thick)
            and MIN_GAP_M <= piece.length <= MAX_GAP_M
        )
        if not ends_ok:
            walls.append(piece)
            continue
        host = max(thick, key=lambda o: o.thickness)
        centre = ((piece.start[0] + piece.end[0]) / 2, (piece.start[1] + piece.end[1]) / 2)
        windows.append(FoundOpening(OpeningKind.WINDOW, centre, piece.length, "GLAZING_LINES", piece.direction))
        bridges.append(WallPiece(piece.start, piece.end, host.thickness, piece.layer, "OPENING_BRIDGE"))
    return walls, windows, bridges


def find_openings(
    pieces: list[WallPiece], swings: list[DoorSwing], leftovers: list[Seg], rejected: list[WallPiece]
) -> tuple[list[WallPiece], list[FoundOpening], list[WallPiece]]:
    """Walls without glazing strips, the openings found (swings, glazing, gaps) and the strips closing each gap."""
    walls, windows, glazing_bridges = split_glazing(pieces)
    typical = sorted(p.thickness for p in walls)[len(walls) // 2] if walls else 0.0
    doors, door_bridges = _door_openings(swings, walls)
    gaps, gap_bridges = _gap_openings(walls, leftovers, rejected, doors + windows)
    closing = [
        WallPiece(b.start, b.end, b.thickness or typical, b.layer, b.source)
        for b in glazing_bridges + door_bridges + gap_bridges
    ]
    return walls, doors + windows + gaps, closing


def _polygons(geometry: BaseGeometry) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    return []


def find_rooms(pieces: list[WallPiece]) -> list[Polygon]:
    """Enclosed spaces are the holes of the union of all wall bodies."""
    if not pieces:
        return []
    union = unary_union([p.body().buffer(CLOSING_M, join_style="mitre") for p in pieces])
    rooms = [
        Polygon(ring).buffer(CLOSING_M, join_style="mitre").simplify(ROOM_SIMPLIFY_M)
        for poly in _polygons(union)
        for ring in poly.interiors
    ]
    return [r for r in rooms if isinstance(r, Polygon) and r.area >= MIN_ROOM_AREA_SQM]


def _letters(text: str) -> int:
    return len(LETTERS.findall(text))


def name_rooms(rooms: list[Polygon], labels: list[Label]) -> list[str | None]:
    """A room is named by the most word-like text inside it; numbers and dimension strings never name a room."""
    words = [label for label in labels if _letters(label.text) >= MIN_NAME_LETTERS]
    names: list[str | None] = []
    for room in rooms:
        inside = [label for label in words if room.contains(Point(label.position))]
        if not inside:
            names.append(None)
            continue
        best = max(inside, key=lambda label: (_letters(label.text), -Point(label.position).distance(room.centroid)))
        names.append(" ".join(best.text.split()).title())
    return names


def _circulation(rooms: list[Polygon], pieces: list[WallPiece]) -> list[Polygon]:
    """Interior floor that is not an enclosed room: halls and open-plan space inside the building outline."""
    if not pieces:
        return []
    bodies = unary_union([p.body() for p in pieces])
    free = bodies.convex_hull.difference(bodies).difference(unary_union([r.buffer(0.1) for r in rooms]))
    return [p for p in _polygons(free) if p.area >= MIN_ROOM_AREA_SQM and not p.buffer(-MIN_HALL_HALF_WIDTH_M).is_empty]


def group_units(rooms: list[Polygon], openings: list[FoundOpening], pieces: list[WallPiece]) -> list[list[int]]:
    """Rooms joined by a door form a dwelling; dwellings sharing a hall merge while still dwelling-sized."""
    if not rooms:
        return []
    thickness = sorted(p.thickness for p in pieces)[len(pieces) // 2] if pieces else 0.0
    reach = thickness + 0.3
    parent = list(range(len(rooms)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    halls = _circulation(rooms, pieces)
    hall_doors: dict[int, set[int]] = {}
    for opening in openings:
        point = Point(opening.position)
        near = [i for i, room in enumerate(rooms) if room.distance(point) <= reach]
        for other in near[1:]:
            parent[find(other)] = find(near[0])
        if len(near) == 1:
            for h, hall in enumerate(halls):
                if hall.distance(point) <= reach:
                    hall_doors.setdefault(h, set()).add(near[0])

    def area(root: int) -> float:
        return float(sum(rooms[i].area for i in range(len(rooms)) if find(i) == root))

    for members in hall_doors.values():
        for other in sorted(members, key=lambda i: area(find(i))):
            first = next(iter(sorted(members)))
            ra, rb = find(first), find(other)
            if ra != rb and area(ra) + area(rb) <= MAX_DWELLING_SQM:
                parent[rb] = ra
    groups: dict[int, list[int]] = {}
    for index in range(len(rooms)):
        groups.setdefault(find(index), []).append(index)
    return sorted(
        groups.values(),
        key=lambda g: (round(min(rooms[i].centroid.x for i in g), 1), min(rooms[i].centroid.y for i in g)),
    )


def unit_outline(rooms: list[Polygon], members: list[int]) -> list[Point2]:
    shape = unary_union([rooms[i].buffer(UNIT_OUTLINE_BUFFER_M) for i in members])
    largest = max(_polygons(shape), key=lambda p: p.area)
    return [(float(x), float(y)) for x, y in Polygon(largest.exterior).simplify(ROOM_SIMPLIFY_M).exterior.coords][:-1]
