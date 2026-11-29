import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ezdxf
from ezdxf import bbox as dxf_bbox
from shapely.geometry import Point, Polygon

from strataiq_studio.errors import DrawingParseError, UnsupportedSourceFormatError
from strataiq_studio.models import FloorPlan, Level, Opening, OpeningKind, Room, Wall
from strataiq_studio.tower.models import ScaleInfo, ScaleMethod

Point2 = tuple[float, float]
Segment = tuple[Point2, Point2, str]

DEFAULT_WALL_THICKNESS_M = 0.2
MAX_WALL_THICKNESS_M = 0.6
MIN_WALL_THICKNESS_M = 0.05
DEFAULT_DOOR_WIDTH_M = 0.9
DEFAULT_WINDOW_WIDTH_M = 1.2
OPENING_WIDTH_RANGE_M = (0.4, 3.5)
MIN_ROOM_AREA_SQM = 2.0
PLAUSIBLE_EXTENT_M = (6.0, 150.0)
INSUNITS_TO_METERS: dict[int, float] = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
INFERENCE_ORDER: tuple[float, ...] = (0.001, 1.0, 0.01, 0.3048, 0.0254)
HEADER_PLAUSIBLE_EXTENT_M = (3.0, 400.0)
PAIRING_ANGLE_TOLERANCE_DEG = 1.0
PAIRING_MIN_OVERLAP_RATIO = 0.7
PAIRING_SEGMENT_LIMIT = 1500
RECTANGLE_FILL_RATIO = 0.88
MIN_WALL_ASPECT = 2.0

_LAYER_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("unit", ("unit", "flat", "apt", "apartment")),
    ("room", ("room", "space", "area")),
    ("door", ("door",)),
    ("window", ("wind", "glaz")),
    ("wall", ("wall",)),
    ("annotation", ("text", "anno", "dim", "hatch", "furn", "grid", "defpoints")),
)
UNIT_NAME_KEYS = ("flat", "apt", "unit", "penthouse", "suite")
_MTEXT_CODES = re.compile(r"\\P|\\[A-Za-z0-9.]+;")


@dataclass(frozen=True)
class UnitPolygon:
    name: str
    polygon: list[Point2]


@dataclass
class ParsedDrawing:
    plan: FloorPlan
    unit_polygons: list[UnitPolygon]
    scale: ScaleInfo
    extent_m: float
    notes: list[str] = field(default_factory=list)
    wall_meta: list[dict[str, Any]] = field(default_factory=list)
    opening_meta: list[dict[str, Any]] = field(default_factory=list)
    room_meta: list[dict[str, Any]] = field(default_factory=list)
    annotations: list[tuple[Point2, str, str]] = field(default_factory=list)
    layers: list[dict[str, Any]] = field(default_factory=list)
    header_units: int = 0
    warnings: list[str] = field(default_factory=list)


LAYER_KEYWORDS: dict[str, tuple[str, ...]] = dict(_LAYER_KEYS)


def layer_kind(layer: str) -> str | None:
    lowered = layer.lower()
    return next((kind for kind, keys in _LAYER_KEYS if any(key in lowered for key in keys)), None)


def _segments(points: list[Point2], closed: bool, layer: str) -> list[Segment]:
    pairs = [(a, b, layer) for a, b in zip(points, points[1:], strict=False)]
    if closed and len(points) > 2:  # noqa: PLR2004
        pairs.append((points[-1], points[0], layer))
    return pairs


def _polyline_points(entity: Any) -> tuple[list[Point2], bool]:  # noqa: ANN401
    if entity.dxftype() == "LWPOLYLINE":
        return [(float(x), float(y)) for x, y in entity.get_points("xy")], bool(entity.closed)
    if entity.dxftype() == "POLYLINE" and entity.is_2d_polyline:
        return [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices], bool(entity.is_closed)
    return [], False


@dataclass
class _Insert:
    position: Point2
    kind: OpeningKind
    block_name: str
    layer: str
    width_units: float | None


@dataclass
class _Raw:
    wall_segments: list[Segment] = field(default_factory=list)
    wall_polygons: list[tuple[list[Point2], str]] = field(default_factory=list)
    loose_segments: list[Segment] = field(default_factory=list)
    room_polygons: list[tuple[list[Point2], str]] = field(default_factory=list)
    unit_polygons: list[tuple[list[Point2], str]] = field(default_factory=list)
    texts: list[tuple[Point2, str, str]] = field(default_factory=list)
    inserts: list[_Insert] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))


def _block_width(document: Any, name: str, x_scale: float) -> float | None:  # noqa: ANN401
    try:
        extents = dxf_bbox.extents(document.blocks.get(name))
    except (ezdxf.DXFError, KeyError, ValueError):
        return None
    if not extents.has_data:
        return None
    return float(max(extents.size.x, extents.size.y) * abs(x_scale or 1.0))


def _collect(document: Any) -> _Raw:  # noqa: ANN401, C901, PLR0912
    raw = _Raw()
    for entity in document.modelspace():
        layer = entity.dxf.layer
        kind = layer_kind(layer)
        entity_type = entity.dxftype()
        raw.counts[layer][entity_type] += 1
        if entity_type in {"TEXT", "MTEXT"}:
            text = entity.dxf.text if entity_type == "TEXT" else entity.text
            location = entity.dxf.insert
            if text and text.strip():
                cleaned = _MTEXT_CODES.sub(" ", text).strip()
                raw.texts.append(((float(location.x), float(location.y)), cleaned, layer))
        elif entity_type == "INSERT":
            name = entity.dxf.name
            lowered = name.lower()
            opening = (
                OpeningKind.DOOR
                if "door" in lowered or kind == "door"
                else OpeningKind.WINDOW
                if "wind" in lowered or "win" in lowered or kind == "window"
                else None
            )
            if opening:
                location = entity.dxf.insert
                width = _block_width(document, name, float(getattr(entity.dxf, "xscale", 1.0)))
                raw.inserts.append(_Insert((float(location.x), float(location.y)), opening, name, layer, width))
        elif entity_type in {"LINE", "LWPOLYLINE", "POLYLINE"}:
            if entity_type == "LINE":
                start = (float(entity.dxf.start.x), float(entity.dxf.start.y))
                end = (float(entity.dxf.end.x), float(entity.dxf.end.y))
                points, closed = [start, end], False
            else:
                points, closed = _polyline_points(entity)
            if len(points) < 2:  # noqa: PLR2004
                continue
            if kind == "unit" and closed:
                raw.unit_polygons.append((points, layer))
            elif kind == "room" and closed:
                raw.room_polygons.append((points, layer))
            elif kind == "wall" and closed:
                raw.wall_polygons.append((points, layer))
            elif kind == "wall":
                raw.wall_segments.extend(_segments(points, closed, layer))
            elif kind is None:
                raw.loose_segments.extend(_segments(points, closed, layer))
    return raw


def _all_points(raw: _Raw) -> list[Point2]:
    segments = raw.wall_segments or raw.loose_segments
    points = [p for a, b, _ in segments for p in (a, b)]
    points += [p for polygon, _ in raw.wall_polygons + raw.room_polygons + raw.unit_polygons for p in polygon]
    return points


def _extent(points: list[Point2]) -> float:
    if not points:
        return 0.0
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def detect_scale(header_units: int, extent_units: float, overall_length_m: float | None) -> ScaleInfo:
    if overall_length_m and extent_units > 0:
        return ScaleInfo(
            factor_to_m=overall_length_m / extent_units,
            method=ScaleMethod.USER_LENGTH,
            confidence=1.0,
            needs_confirmation=False,
        )
    if header_units in INSUNITS_TO_METERS:
        factor = INSUNITS_TO_METERS[header_units]
        plausible = HEADER_PLAUSIBLE_EXTENT_M[0] <= extent_units * factor <= HEADER_PLAUSIBLE_EXTENT_M[1]
        return ScaleInfo(
            factor_to_m=factor,
            method=ScaleMethod.HEADER,
            confidence=0.95 if plausible else 0.4,
            needs_confirmation=not plausible,
        )
    plausible_factors = [
        f for f in INFERENCE_ORDER if PLAUSIBLE_EXTENT_M[0] <= extent_units * f <= PLAUSIBLE_EXTENT_M[1]
    ]
    if len(plausible_factors) == 1:
        return ScaleInfo(
            factor_to_m=plausible_factors[0], method=ScaleMethod.INFERRED, confidence=0.8, needs_confirmation=False
        )
    if plausible_factors:
        return ScaleInfo(
            factor_to_m=plausible_factors[0], method=ScaleMethod.INFERRED, confidence=0.45, needs_confirmation=True
        )
    return ScaleInfo(factor_to_m=1.0, method=ScaleMethod.ASSUMED, confidence=0.1, needs_confirmation=True)


def _scaled(points: list[Point2], factor: float) -> list[Point2]:
    return [(x * factor, y * factor) for x, y in points]


@dataclass
class _WallDraft:
    start: Point2
    end: Point2
    thickness: float
    source: str
    layer: str


def _thin_polygon_wall(points: list[Point2], layer: str) -> _WallDraft | None:
    """A closed thin-rectangle wall outline is one wall: centreline on its long axis, thickness its short side."""
    shape = Polygon(points)
    if not shape.is_valid or shape.area <= 0:
        return None
    rectangle = shape.minimum_rotated_rectangle
    corners = list(rectangle.exterior.coords)[:4]
    side_a = math.dist(corners[0], corners[1])
    side_b = math.dist(corners[1], corners[2])
    long_side, short_side = max(side_a, side_b), min(side_a, side_b)
    if not (MIN_WALL_THICKNESS_M <= short_side <= MAX_WALL_THICKNESS_M) or long_side / short_side < MIN_WALL_ASPECT:
        return None
    if shape.area / rectangle.area < RECTANGLE_FILL_RATIO:
        return None
    if side_a >= side_b:
        start = ((corners[0][0] + corners[3][0]) / 2, (corners[0][1] + corners[3][1]) / 2)
        end = ((corners[1][0] + corners[2][0]) / 2, (corners[1][1] + corners[2][1]) / 2)
    else:
        start = ((corners[0][0] + corners[1][0]) / 2, (corners[0][1] + corners[1][1]) / 2)
        end = ((corners[3][0] + corners[2][0]) / 2, (corners[3][1] + corners[2][1]) / 2)
    return _WallDraft(start, end, short_side, "CLOSED_POLYGON", layer)


def _pair_double_lines(segments: list[Segment]) -> tuple[list[_WallDraft], list[Segment]]:
    """Two parallel, overlapping lines closer than a wall thickness are one wall drawn with both faces."""
    if len(segments) > PAIRING_SEGMENT_LIMIT:
        return [], segments
    order = sorted(range(len(segments)), key=lambda i: -math.dist(segments[i][0], segments[i][1]))
    used: set[int] = set()
    paired: list[_WallDraft] = []
    for i in order:
        if i in used:
            continue
        ax, ay = segments[i][0]
        bx, by = segments[i][1]
        length = math.dist((ax, ay), (bx, by))
        if length == 0:
            continue
        ux, uy = (bx - ax) / length, (by - ay) / length
        for j in order:
            if j == i or j in used:
                continue
            (cx, cy), (dx, dy), _ = segments[j]
            other = math.dist((cx, cy), (dx, dy))
            if other == 0 or abs(ux * (dy - cy) - uy * (dx - cx)) / other > math.sin(
                math.radians(PAIRING_ANGLE_TOLERANCE_DEG)
            ):
                continue
            offset = (cx - ax) * -uy + (cy - ay) * ux
            if not (MIN_WALL_THICKNESS_M <= abs(offset) <= MAX_WALL_THICKNESS_M):
                continue
            t0, t1 = sorted(((cx - ax) * ux + (cy - ay) * uy, (dx - ax) * ux + (dy - ay) * uy))
            overlap = min(length, t1) - max(0.0, t0)
            if overlap < PAIRING_MIN_OVERLAP_RATIO * min(length, other):
                continue
            lo, hi = min(0.0, t0), max(length, t1)
            mid = offset / 2
            start = (ax + ux * lo - uy * mid, ay + uy * lo + ux * mid)
            end = (ax + ux * hi - uy * mid, ay + uy * hi + ux * mid)
            paired.append(_WallDraft(start, end, abs(offset), "DOUBLE_LINE", segments[i][2]))
            used.update({i, j})
            break
    return paired, [segment for index, segment in enumerate(segments) if index not in used]


def _texts_inside(polygon: list[Point2], texts: list[tuple[Point2, str, str]]) -> list[tuple[float, str]]:
    shape = Polygon(polygon)
    return [
        (Point(position).distance(shape.centroid), text)
        for position, text, _ in texts
        if shape.contains(Point(position))
    ]


def _room_name(polygon: list[Point2], texts: list[tuple[Point2, str, str]], index: int) -> str:
    inside = _texts_inside(polygon, texts)
    return min(inside)[1] if inside else f"Room {index}"


def _unit_name(polygon: list[Point2], texts: list[tuple[Point2, str, str]], index: int) -> str:
    named = [
        item for item in sorted(_texts_inside(polygon, texts)) if any(key in item[1].lower() for key in UNIT_NAME_KEYS)
    ]
    return named[0][1] if named else f"Unit {index}"


def _layer_inventory(document: Any, raw: _Raw) -> list[dict[str, Any]]:  # noqa: ANN401
    names = sorted({layer.dxf.name for layer in document.layers} | set(raw.counts))
    return [
        {"name": name, "kind": layer_kind(name) or "other", "entities": dict(sorted(raw.counts.get(name, {}).items()))}
        for name in names
    ]


def parse_dxf(path: Path, *, ceiling_height_m: float = 2.7, overall_length_m: float | None = None) -> ParsedDrawing:  # noqa: C901, PLR0915
    """Read a 2D DXF into a meters-based FloorPlan (not yet rebased) plus unit polygons and extraction metadata."""
    if path.suffix.lower() == ".dwg":
        raise UnsupportedSourceFormatError("DWG must be converted first (ODA File Converter) or exported as DXF")
    try:
        document = ezdxf.readfile(str(path))
    except (OSError, ezdxf.DXFError) as error:
        raise DrawingParseError(f"could not read the DXF: {error}") from error
    raw = _collect(document)
    wall_inputs = raw.wall_segments or raw.loose_segments
    if not wall_inputs and not raw.wall_polygons and not raw.room_polygons:
        raise DrawingParseError("the drawing has no walls or room outlines on recognisable layers")

    header_units = int(document.header.get("$INSUNITS", 0))
    scale = detect_scale(header_units, _extent(_all_points(raw)), overall_length_m)
    factor = scale.factor_to_m
    notes = [] if raw.wall_segments or raw.wall_polygons else ["WALLS_FROM_UNCLASSIFIED_LINES"]
    warnings: list[str] = []

    drafts: list[_WallDraft] = []
    outline_segments: list[Segment] = []
    for points, layer in raw.wall_polygons:
        scaled = _scaled(points, factor)
        thin = _thin_polygon_wall(scaled, layer)
        if thin:
            drafts.append(thin)
        else:
            outline_segments.extend(_segments(scaled, True, layer))
    line_segments: list[Segment] = [
        ((a[0] * factor, a[1] * factor), (b[0] * factor, b[1] * factor), layer) for a, b, layer in wall_inputs
    ]
    paired, singles = _pair_double_lines(line_segments + outline_segments)
    drafts.extend(paired)
    drafts.extend(_WallDraft(a, b, DEFAULT_WALL_THICKNESS_M, "LINE", layer) for a, b, layer in singles)
    drafts = [d for d in drafts if math.dist(d.start, d.end) > 0]
    if singles and not (paired or any(d.source == "CLOSED_POLYGON" for d in drafts)):
        warnings.append(f"wall thickness not found in the drawing; assumed {DEFAULT_WALL_THICKNESS_M} m for every wall")
    walls = [Wall(start=d.start, end=d.end, thickness=d.thickness, height=ceiling_height_m) for d in drafts]
    wall_meta = [{"source": d.source, "layer": d.layer} for d in drafts]

    texts = [((position[0] * factor, position[1] * factor), text, layer) for position, text, layer in raw.texts]
    rooms: list[Room] = []
    room_meta: list[dict[str, Any]] = []
    for index, (polygon, layer) in enumerate(raw.room_polygons, start=1):
        scaled = _scaled(polygon, factor)
        if Polygon(scaled).area >= MIN_ROOM_AREA_SQM:
            rooms.append(Room(id=f"room_{len(rooms) + 1:02d}", name=_room_name(scaled, texts, index), polygon=scaled))
            room_meta.append({"layer": layer})

    openings: list[Opening] = []
    opening_meta: list[dict[str, Any]] = []
    low, high = OPENING_WIDTH_RANGE_M
    counters = {OpeningKind.DOOR: 0, OpeningKind.WINDOW: 0}
    for insert in raw.inserts:
        counters[insert.kind] += 1
        default = DEFAULT_DOOR_WIDTH_M if insert.kind is OpeningKind.DOOR else DEFAULT_WINDOW_WIDTH_M
        measured = insert.width_units * factor if insert.width_units else None
        width = measured if measured and low <= measured <= high else default
        openings.append(
            Opening(
                id=f"{'door' if insert.kind is OpeningKind.DOOR else 'window'}_{counters[insert.kind]:02d}",
                kind=insert.kind,
                position=(insert.position[0] * factor, insert.position[1] * factor),
                width=round(width, 3),
            )
        )
        opening_meta.append(
            {
                "block": insert.block_name,
                "layer": insert.layer,
                "width_source": "BLOCK" if width == measured else "DEFAULT",
            }
        )

    unit_polygons = [
        UnitPolygon(name=_unit_name(_scaled(p, factor), texts, i), polygon=_scaled(p, factor))
        for i, (p, _) in enumerate(raw.unit_polygons, start=1)
    ]
    plan = FloorPlan(
        units="meters",
        origin_rebased=False,
        levels=[Level(id="L0", elevation=0.0, walls=walls, rooms=rooms, openings=openings)],
    )
    return ParsedDrawing(
        plan=plan, unit_polygons=unit_polygons, scale=scale, extent_m=_extent(_all_points(raw)) * factor, notes=notes,
        wall_meta=wall_meta, opening_meta=opening_meta, room_meta=room_meta, annotations=texts,
        layers=_layer_inventory(document, raw), header_units=header_units, warnings=warnings,
    )  # fmt: skip
