import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ezdxf
from shapely.geometry import Point, Polygon

from strataiq_studio.errors import DrawingParseError, UnsupportedSourceFormatError
from strataiq_studio.models import FloorPlan, Level, Opening, OpeningKind, Room, Wall
from strataiq_studio.tower.models import ScaleInfo, ScaleMethod

Point2 = tuple[float, float]

WALL_THICKNESS_M = 0.2
DEFAULT_DOOR_WIDTH_M = 0.9
DEFAULT_WINDOW_WIDTH_M = 1.2
MIN_ROOM_AREA_SQM = 2.0
PLAUSIBLE_EXTENT_M = (6.0, 150.0)
INSUNITS_TO_METERS: dict[int, float] = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
INFERENCE_ORDER: tuple[float, ...] = (0.001, 1.0, 0.01, 0.3048, 0.0254)
HEADER_PLAUSIBLE_EXTENT_M = (3.0, 400.0)

_LAYER_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("unit", ("unit", "flat", "apt", "apartment")),
    ("room", ("room", "space", "area")),
    ("door", ("door",)),
    ("window", ("wind", "glaz")),
    ("wall", ("wall",)),
    ("annotation", ("text", "anno", "dim", "hatch", "furn", "grid", "defpoints")),
)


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


def layer_kind(layer: str) -> str | None:
    lowered = layer.lower()
    return next((kind for kind, keys in _LAYER_KEYS if any(key in lowered for key in keys)), None)


def _segments(points: list[Point2], closed: bool) -> list[tuple[Point2, Point2]]:
    pairs = list(zip(points, points[1:], strict=False))
    if closed and len(points) > 2:  # noqa: PLR2004
        pairs.append((points[-1], points[0]))
    return pairs


def _polyline_points(entity: Any) -> tuple[list[Point2], bool]:  # noqa: ANN401
    if entity.dxftype() == "LWPOLYLINE":
        return [(float(x), float(y)) for x, y in entity.get_points("xy")], bool(entity.closed)
    if entity.dxftype() == "POLYLINE" and entity.is_2d_polyline:
        return [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices], bool(entity.is_closed)
    return [], False


@dataclass
class _Raw:
    wall_segments: list[tuple[Point2, Point2]] = field(default_factory=list)
    loose_segments: list[tuple[Point2, Point2]] = field(default_factory=list)
    room_polygons: list[list[Point2]] = field(default_factory=list)
    unit_polygons: list[list[Point2]] = field(default_factory=list)
    texts: list[tuple[Point2, str]] = field(default_factory=list)
    inserts: list[tuple[Point2, OpeningKind]] = field(default_factory=list)


def _collect(modelspace: Any) -> _Raw:  # noqa: ANN401, C901, PLR0912
    raw = _Raw()
    for entity in modelspace:
        kind = layer_kind(entity.dxf.layer)
        kind_type = entity.dxftype()
        if kind_type in {"TEXT", "MTEXT"}:
            text = entity.dxf.text if kind_type == "TEXT" else entity.text
            location = entity.dxf.insert
            if text and text.strip():
                raw.texts.append(
                    ((float(location.x), float(location.y)), re.sub(r"\\P|\\[A-Za-z0-9.]+;", " ", text).strip())
                )
        elif kind_type == "INSERT":
            name = entity.dxf.name.lower()
            location = entity.dxf.insert
            opening = (
                OpeningKind.DOOR
                if "door" in name or kind == "door"
                else OpeningKind.WINDOW
                if "wind" in name or kind == "window"
                else None
            )
            if opening:
                raw.inserts.append(((float(location.x), float(location.y)), opening))
        elif kind_type in {"LINE", "LWPOLYLINE", "POLYLINE"}:
            if kind_type == "LINE":
                points, closed = (
                    [
                        (float(entity.dxf.start.x), float(entity.dxf.start.y)),
                        (float(entity.dxf.end.x), float(entity.dxf.end.y)),
                    ],
                    False,
                )
            else:
                points, closed = _polyline_points(entity)
            if len(points) < 2:  # noqa: PLR2004
                continue
            if kind == "unit" and closed:
                raw.unit_polygons.append(points)
            elif kind == "room" and closed:
                raw.room_polygons.append(points)
            elif kind == "wall":
                raw.wall_segments.extend(_segments(points, closed))
            elif kind is None:
                raw.loose_segments.extend(_segments(points, closed))
    return raw


def _all_points(raw: _Raw) -> list[Point2]:
    points = [p for seg in raw.wall_segments or raw.loose_segments for p in seg]
    points += [p for poly in raw.room_polygons + raw.unit_polygons for p in poly]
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


UNIT_NAME_KEYS = ("flat", "apt", "unit", "penthouse", "suite")


def _texts_inside(polygon: list[Point2], texts: list[tuple[Point2, str]]) -> list[tuple[float, str]]:
    shape = Polygon(polygon)
    return [
        (Point(position).distance(shape.centroid), text) for position, text in texts if shape.contains(Point(position))
    ]


def _room_name(polygon: list[Point2], texts: list[tuple[Point2, str]], index: int) -> str:
    inside = _texts_inside(polygon, texts)
    return min(inside)[1] if inside else f"Room {index}"


def _unit_name(polygon: list[Point2], texts: list[tuple[Point2, str]], index: int) -> str:
    named = [
        item for item in sorted(_texts_inside(polygon, texts)) if any(key in item[1].lower() for key in UNIT_NAME_KEYS)
    ]
    return named[0][1] if named else f"Unit {index}"


def parse_dxf(path: Path, *, ceiling_height_m: float = 2.7, overall_length_m: float | None = None) -> ParsedDrawing:
    """Read a 2D DXF into a meters-based FloorPlan (not yet rebased) plus any unit polygons."""
    if path.suffix.lower() == ".dwg":
        raise UnsupportedSourceFormatError("DWG cannot be read directly: export the drawing as DXF and upload that")
    try:
        document = ezdxf.readfile(str(path))
    except (OSError, ezdxf.DXFError) as error:
        raise DrawingParseError(f"could not read the DXF: {error}") from error
    raw = _collect(document.modelspace())
    wall_segments = raw.wall_segments or raw.loose_segments
    if not wall_segments and not raw.room_polygons:
        raise DrawingParseError("the drawing has no walls or room outlines on recognisable layers")

    scale = detect_scale(int(document.header.get("$INSUNITS", 0)), _extent(_all_points(raw)), overall_length_m)
    factor = scale.factor_to_m
    notes = [] if raw.wall_segments else ["WALLS_FROM_UNCLASSIFIED_LINES"]

    walls = [
        Wall(
            start=(a[0] * factor, a[1] * factor),
            end=(b[0] * factor, b[1] * factor),
            thickness=WALL_THICKNESS_M,
            height=ceiling_height_m,
        )
        for a, b in wall_segments
        if (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 > 0
    ]
    texts = [((position[0] * factor, position[1] * factor), text) for position, text in raw.texts]
    rooms: list[Room] = []
    for index, polygon in enumerate(raw.room_polygons, start=1):
        scaled = _scaled(polygon, factor)
        if Polygon(scaled).area >= MIN_ROOM_AREA_SQM:
            rooms.append(Room(id=f"room_{len(rooms) + 1:02d}", name=_room_name(scaled, texts, index), polygon=scaled))
    openings = [
        Opening(
            id=f"{'door' if kind is OpeningKind.DOOR else 'window'}_{i:02d}",
            kind=kind,
            position=(position[0] * factor, position[1] * factor),
            width=DEFAULT_DOOR_WIDTH_M if kind is OpeningKind.DOOR else DEFAULT_WINDOW_WIDTH_M,
        )
        for i, (position, kind) in enumerate(raw.inserts, start=1)
    ]
    unit_polygons = [
        UnitPolygon(name=_unit_name(_scaled(p, factor), texts, i), polygon=_scaled(p, factor))
        for i, p in enumerate(raw.unit_polygons, start=1)
    ]
    plan = FloorPlan(
        units="meters",
        origin_rebased=False,
        levels=[Level(id="L0", elevation=0.0, walls=walls, rooms=rooms, openings=openings)],
    )
    return ParsedDrawing(
        plan=plan, unit_polygons=unit_polygons, scale=scale, extent_m=_extent(_all_points(raw)) * factor, notes=notes
    )
