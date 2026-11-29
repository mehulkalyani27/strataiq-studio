import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from strataiq_studio.ingestion.cad_primitives import Point2, Seg

MIN_SEGMENT_M = 0.15
MIN_WALL_THICKNESS_M = 0.06
MAX_WALL_THICKNESS_M = 0.45
MIN_PAIR_OVERLAP_M = 0.25
MIN_PAIR_OVERLAP_RATIO = 0.6
WIDER_PARTNER_OVERLAP_RATIO = 0.85
ANGLE_TOLERANCE_DEG = 1.0
MIN_WALL_LENGTH_M = 0.6
MERGE_GAP_M = 0.1
MERGE_THICKNESS_DELTA_M = 0.04
TOUCH_TOLERANCE_M = 0.03
SEED_LENGTH_M = 2.0
OPENING_REACH_M = 1.3
THICKNESS_BAND = (0.4, 3.0)
MIN_SINGLE_LINE_WALL_M = 0.8
DEFAULT_SINGLE_LINE_THICKNESS_M = 0.2


@dataclass
class WallPiece:
    start: Point2
    end: Point2
    thickness: float
    layer: str
    source: str

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)

    @property
    def direction(self) -> Point2:
        length = self.length or 1.0
        return ((self.end[0] - self.start[0]) / length, (self.end[1] - self.start[1]) / length)

    def quad(self) -> BaseGeometry:
        return LineString([self.start, self.end]).buffer(self.thickness / 2, cap_style="flat")

    def body(self) -> BaseGeometry:
        """The wall with square end caps, so walls meeting at a corner close without a notch."""
        return LineString([self.start, self.end]).buffer(self.thickness / 2, cap_style="square")


@dataclass
class _Rec:
    index: int
    seg: Seg
    length: float
    ux: float
    uy: float
    theta: float
    offset: float
    t0: float
    t1: float


def _record(index: int, seg: Seg) -> _Rec:
    (ax, ay), (bx, by) = seg.a, seg.b
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    if ux < 0 or (ux == 0 and uy < 0):
        ux, uy = -ux, -uy
    theta = math.degrees(math.atan2(uy, ux)) % 180.0
    ta, tb = ux * ax + uy * ay, ux * bx + uy * by
    return _Rec(index, seg, length, ux, uy, theta, -uy * ax + ux * ay, min(ta, tb), max(ta, tb))


def _angle_gap(a: float, b: float) -> float:
    gap = abs(a - b) % 180.0
    return min(gap, 180.0 - gap)


def _centreline(first: _Rec, second: _Rec) -> tuple[Point2, Point2, float]:
    t0, t1 = min(first.t0, second.t0), max(first.t1, second.t1)
    ux, uy = first.ux, first.uy
    mid = (first.offset + second.offset) / 2
    start = (ux * t0 - uy * mid, uy * t0 + ux * mid)
    end = (ux * t1 - uy * mid, uy * t1 + ux * mid)
    return start, end, abs(first.offset - second.offset)


AXIS_SYMMETRY_TOLERANCE_M = 0.02
AXIS_MIN_OVERLAP_RATIO = 0.6


def _partners(
    record: _Rec, keyed: dict[int, list[_Rec]], offsets: dict[int, list[float]]
) -> list[tuple[float, float, _Rec]]:
    """Every parallel, overlapping line a wall-thickness away: (overlap, signed offset, other)."""
    found: list[tuple[float, float, _Rec]] = []
    for key in {(int(record.theta) + shift) % 180 for shift in (-1, 0, 1)}:
        items = keyed.get(key)
        if not items:
            continue
        low = bisect_left(offsets[key], record.offset - MAX_WALL_THICKNESS_M)
        high = bisect_right(offsets[key], record.offset + MAX_WALL_THICKNESS_M)
        for other in items[low:high]:
            gap = abs(other.offset - record.offset)
            if other.index == record.index or not MIN_WALL_THICKNESS_M <= gap <= MAX_WALL_THICKNESS_M:
                continue
            if _angle_gap(record.theta, other.theta) > ANGLE_TOLERANCE_DEG:
                continue
            overlap = min(record.t1, other.t1) - max(record.t0, other.t0)
            if overlap < MIN_PAIR_OVERLAP_M or overlap < MIN_PAIR_OVERLAP_RATIO * min(record.length, other.length):
                continue
            found.append((overlap, other.offset - record.offset, other))
    return found


def _is_axis(record: _Rec, partners: list[tuple[float, float, _Rec]]) -> bool:
    """A grid or centre line sits midway inside a wall: long partners at the same distance on both sides."""
    long_enough = [p for p in partners if p[0] >= AXIS_MIN_OVERLAP_RATIO * record.length]
    left = [abs(signed) for _, signed, _ in long_enough if signed < 0]
    right = [signed for _, signed, _ in long_enough if signed > 0]
    return any(abs(a - b) <= AXIS_SYMMETRY_TOLERANCE_M for a in left for b in right)


def pair_parallel_lines(segments: list[Seg]) -> tuple[list[WallPiece], list[Seg]]:
    """Two parallel lines a wall-thickness apart that overlap along their length are one wall drawn with both faces."""
    records = [_record(i, s) for i, s in enumerate(segments) if not s.dashed and math.dist(s.a, s.b) >= MIN_SEGMENT_M]
    buckets: dict[int, list[_Rec]] = defaultdict(list)
    for record in records:
        buckets[int(record.theta) % 180].append(record)
    keyed = {key: sorted(items, key=lambda r: r.offset) for key, items in buckets.items()}
    offsets = {key: [r.offset for r in items] for key, items in keyed.items()}
    by_index = {record.index: record for record in records}
    partners = {record.index: _partners(record, keyed, offsets) for record in records}
    axes = {index for index, found in partners.items() if _is_axis(by_index[index], found)}
    used: set[int] = set(axes)
    pieces: list[WallPiece] = []
    for record in sorted(records, key=lambda r: -r.length):
        if record.index in used:
            continue
        candidates = [c for c in partners[record.index] if c[2].index not in used]
        if not candidates:
            continue
        best_overlap = max(overlap for overlap, _, _ in candidates)
        comparable = [c for c in candidates if c[0] >= WIDER_PARTNER_OVERLAP_RATIO * best_overlap]
        partner = max(comparable, key=lambda c: abs(c[1]))[2]
        start, end, thickness = _centreline(record, partner)
        pieces.append(WallPiece(start, end, thickness, record.seg.layer, "DOUBLE_LINE"))
        used.update({record.index, partner.index})
    leftovers = [s for i, s in enumerate(segments) if i not in used or i in axes]
    return pieces, leftovers


def merge_collinear(pieces: list[WallPiece]) -> list[WallPiece]:
    """Wall faces drawn in fragments produce several pieces on one line; join those that nearly touch."""
    groups: dict[tuple[int, int], list[tuple[float, float, WallPiece]]] = defaultdict(list)
    for original in pieces:
        ux, uy = original.direction
        flip = ux < 0 or (ux == 0 and uy < 0)
        piece = (
            WallPiece(original.end, original.start, original.thickness, original.layer, original.source)
            if flip
            else original
        )
        ux, uy = piece.direction
        theta = math.degrees(math.atan2(uy, ux)) % 180.0
        offset = -uy * piece.start[0] + ux * piece.start[1]
        along = ux * piece.start[0] + uy * piece.start[1]
        groups[(int(round(theta)) % 180, round(offset / MERGE_GAP_M))].append((along, offset, piece))
    merged: list[WallPiece] = []
    for items in groups.values():
        items.sort(key=lambda item: item[0])
        run = [items[0]]
        for item in items[1:]:
            previous_end = run[-1][0] + run[-1][2].length
            same_thickness = abs(item[2].thickness - run[-1][2].thickness) <= MERGE_THICKNESS_DELTA_M
            if item[0] - previous_end <= MERGE_GAP_M and same_thickness:
                run.append(item)
            else:
                merged.append(_join(run))
                run = [item]
        merged.append(_join(run))
    return merged


def _join(run: list[tuple[float, float, WallPiece]]) -> WallPiece:
    first, last = run[0][2], run[-1][2]
    weight = sum(p.length for _, _, p in run) or 1.0
    thickness = sum(p.thickness * p.length for _, _, p in run) / weight
    longest = max((p for _, _, p in run), key=lambda p: p.length)
    return WallPiece(first.start, last.end, thickness, longest.layer, first.source)


def single_line_walls(segments: list[Seg]) -> list[WallPiece]:
    """For drawings with no double-line walls: long straight lines become walls of a default thickness."""
    return [
        WallPiece(s.a, s.b, DEFAULT_SINGLE_LINE_THICKNESS_M, s.layer, "LINE")
        for s in segments
        if math.dist(s.a, s.b) >= MIN_SINGLE_LINE_WALL_M
    ]


def _median_thickness(pieces: list[WallPiece]) -> float:
    ordered = sorted(pieces, key=lambda p: p.thickness)
    half = sum(p.length for p in ordered) / 2
    running = 0.0
    for piece in ordered:
        running += piece.length
        if running >= half:
            return piece.thickness
    return ordered[-1].thickness


def _reach(piece: WallPiece) -> BaseGeometry:
    """The wall extended along its own axis by a door's width, so a wall continues across an opening."""
    ux, uy = piece.direction
    start = (piece.start[0] - ux * OPENING_REACH_M, piece.start[1] - uy * OPENING_REACH_M)
    end = (piece.end[0] + ux * OPENING_REACH_M, piece.end[1] + uy * OPENING_REACH_M)
    return LineString([start, end]).buffer(piece.thickness / 2 + TOUCH_TOLERANCE_M, cap_style="flat")


def keep_structure(pieces: list[WallPiece]) -> tuple[list[WallPiece], list[WallPiece]]:
    """Grow the wall network from the long pieces: neighbours must touch it and share its typical thickness.

    Furniture, site and dimension pairs differ in thickness or never connect, so no layer names are consulted.
    """
    long_pieces = [p for p in pieces if p.length >= MIN_WALL_LENGTH_M]
    seeds = [p for p in long_pieces if p.length >= SEED_LENGTH_M]
    if not seeds:
        return [], pieces
    typical = _median_thickness(seeds)
    low, high = typical * THICKNESS_BAND[0], typical * THICKNESS_BAND[1]
    grown = [p.quad().buffer(TOUCH_TOLERANCE_M) for p in long_pieces]
    reach = [_reach(p) for p in long_pieces]
    tree = STRtree(grown)
    kept = {i for i, p in enumerate(long_pieces) if p.length >= SEED_LENGTH_M and low <= p.thickness <= high}
    frontier = list(kept)
    while frontier:
        current = frontier.pop()
        for hit in tree.query(reach[current]):
            j = int(hit)
            if j in kept or not low <= long_pieces[j].thickness <= high:
                continue
            if reach[current].intersects(grown[j]):
                kept.add(j)
                frontier.append(j)
    walls = [p for i, p in enumerate(long_pieces) if i in kept]
    rest = [p for i, p in enumerate(long_pieces) if i not in kept] + [p for p in pieces if p.length < MIN_WALL_LENGTH_M]
    return walls, rest
