import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import ezdxf
from ezdxf import bbox as dxf_bbox
from ezdxf import path as dxf_path

Point2 = tuple[float, float]

MAX_BLOCK_DEPTH = 8
CURVE_TOLERANCE_FRACTION = 1e-4
MIN_SEGMENT_UNITS = 1e-9
CONTINUOUS_PATTERN_TAGS = 3
MTEXT_CODES = re.compile(r"\\P|\\[A-Za-z0-9.]+;|[{}]")


@dataclass(frozen=True)
class Seg:
    a: Point2
    b: Point2
    layer: str
    dashed: bool = False


@dataclass(frozen=True)
class ArcPrim:
    center: Point2
    radius: float
    start: Point2
    end: Point2
    sweep_deg: float
    layer: str


@dataclass(frozen=True)
class Label:
    position: Point2
    text: str
    layer: str


@dataclass
class Primitives:
    """Everything geometric in the drawing, in drawing units, with nested blocks already expanded."""

    segments: list[Seg] = field(default_factory=list)
    arcs: list[ArcPrim] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    skipped_hidden: int = 0


def restrict(prims: Primitives, keep: Callable[[str], bool]) -> Primitives:
    return Primitives(
        segments=[s for s in prims.segments if keep(s.layer)],
        arcs=[a for a in prims.arcs if keep(a.layer)],
        labels=[label for label in prims.labels if keep(label.layer)],
        counts=prims.counts,
        skipped_hidden=prims.skipped_hidden,
    )


def _hidden_layers(document: Any) -> set[str]:  # noqa: ANN401
    return {layer.dxf.name for layer in document.layers if layer.is_off() or layer.is_frozen()}


def _dashed_linetypes(document: Any) -> set[str]:  # noqa: ANN401
    """Linetypes whose definition has a dash pattern (dashed, hidden, centre, phantom...), whatever they are called."""
    return {
        lt.dxf.name.upper()
        for lt in document.linetypes
        if lt.pattern_tags is not None and len(list(lt.pattern_tags.tags)) > CONTINUOUS_PATTERN_TAGS
    }


def _is_dashed(entity: Any, layers: Any, dashed: set[str]) -> bool:  # noqa: ANN401
    name = str(entity.dxf.get("linetype", "BYLAYER")).upper()
    if name == "BYLAYER" and layers.has_entry(entity.dxf.layer):
        name = str(layers.get(entity.dxf.layer).dxf.linetype).upper()
    return name in dashed


def _expand(entities: Any, depth: int = 0) -> Iterator[Any]:  # noqa: ANN401
    for entity in entities:
        if entity.dxftype() == "INSERT":
            if depth < MAX_BLOCK_DEPTH:
                yield from _expand(entity.virtual_entities(), depth + 1)
        else:
            yield entity


def _xy(vector: Any) -> Point2:  # noqa: ANN401
    return (float(vector[0]), float(vector[1]))


def _polyline_points(entity: Any, tolerance: float) -> tuple[list[Point2], bool]:  # noqa: ANN401
    kind = entity.dxftype()
    if kind == "LWPOLYLINE":
        raw = [(float(x), float(y), float(bulge)) for x, y, _, _, bulge in entity.get_points("xyseb")]
        closed = bool(entity.closed)
    elif kind == "POLYLINE" and entity.is_2d_polyline:
        raw = [(float(v.dxf.location.x), float(v.dxf.location.y), float(v.dxf.bulge)) for v in entity.vertices]
        closed = bool(entity.is_closed)
    else:
        return [], False
    if not any(bulge for _, _, bulge in raw):
        return [(x, y) for x, y, _ in raw], closed
    path = dxf_path.make_path(entity)
    return [_xy(v) for v in path.flattening(tolerance)], closed


def _add_chain(prims: Primitives, points: list[Point2], closed: bool, layer: str, dashed: bool = False) -> None:
    pairs = list(zip(points, points[1:], strict=False))
    if closed and len(points) > 2:  # noqa: PLR2004
        pairs.append((points[-1], points[0]))
    prims.segments.extend(Seg(a, b, layer, dashed) for a, b in pairs if math.dist(a, b) > MIN_SEGMENT_UNITS)


def _add_arc(prims: Primitives, entity: Any, layer: str) -> None:  # noqa: ANN401
    path = dxf_path.make_path(entity)
    start, end = _xy(path.start), _xy(path.end)
    center = _xy(entity.ocs().to_wcs(entity.dxf.center))
    sweep = (float(entity.dxf.end_angle) - float(entity.dxf.start_angle)) % 360.0
    prims.arcs.append(ArcPrim(center, float(entity.dxf.radius), start, end, sweep, layer))


def _add_hatch(prims: Primitives, entity: Any, layer: str, tolerance: float, dashed: bool) -> None:  # noqa: ANN401
    for path in dxf_path.from_hatch(entity):
        points = [_xy(v) for v in path.flattening(tolerance)]
        if len(points) > 2:  # noqa: PLR2004
            _add_chain(prims, points, True, layer, dashed)


def _label_text(entity: Any) -> str:  # noqa: ANN401
    raw = entity.plain_text() if entity.dxftype() == "MTEXT" else entity.dxf.text
    return MTEXT_CODES.sub(" ", raw or "").strip()


def extract_primitives(document: Any) -> Primitives:  # noqa: ANN401, C901
    """Walk model space, expanding every nested block, and collect lines, arcs, hatch boundaries and text."""
    prims = Primitives()
    hidden = _hidden_layers(document)
    dashed_types = _dashed_linetypes(document)
    extents = dxf_bbox.extents(document.modelspace())
    size = max(extents.size.x, extents.size.y) if extents.has_data else 1.0
    tolerance = max(size * CURVE_TOLERANCE_FRACTION, MIN_SEGMENT_UNITS)
    for entity in _expand(document.modelspace()):
        layer = entity.dxf.layer
        kind = entity.dxftype()
        if layer in hidden or entity.dxf.get("invisible", 0):
            prims.skipped_hidden += 1
            continue
        prims.counts[layer][kind] += 1
        dashed = _is_dashed(entity, document.layers, dashed_types)
        try:
            if kind == "LINE":
                a, b = _xy(entity.dxf.start), _xy(entity.dxf.end)
                if math.dist(a, b) > MIN_SEGMENT_UNITS:
                    prims.segments.append(Seg(a, b, layer, dashed))
            elif kind in {"LWPOLYLINE", "POLYLINE"}:
                points, closed = _polyline_points(entity, tolerance)
                _add_chain(prims, points, closed, layer, dashed)
            elif kind == "ARC":
                _add_arc(prims, entity, layer)
            elif kind == "HATCH":
                _add_hatch(prims, entity, layer, tolerance, dashed)
            elif kind in {"SOLID", "TRACE"}:
                corners = [_xy(entity.dxf.get(f"vtx{i}")) for i in range(4)]
                _add_chain(prims, [corners[0], corners[1], corners[3], corners[2]], True, layer, dashed)
            elif kind in {"TEXT", "MTEXT"}:
                text = _label_text(entity)
                if text:
                    prims.labels.append(Label(_xy(entity.dxf.insert), text, layer))
        except (ezdxf.DXFError, TypeError, ValueError, AttributeError):
            prims.counts[layer]["UNREADABLE"] += 1
    return prims


def layer_inventory(document: Any, prims: Primitives) -> list[dict[str, Any]]:  # noqa: ANN401
    names = sorted({layer.dxf.name for layer in document.layers} | set(prims.counts))
    return [{"name": name, "entities": dict(sorted(prims.counts.get(name, {}).items()))} for name in names]


@dataclass(frozen=True)
class DoorSwing:
    """A quarter-turn arc whose centre is the hinge and whose radius equals a drawn leaf line."""

    hinge: Point2
    radius: float
    closed_end: Point2
    open_end: Point2
    layer: str


QUARTER_TURN_RANGE_DEG = (75.0, 105.0)
LEAF_TOLERANCE_FRACTION = 0.06


def find_door_swings(prims: Primitives) -> list[DoorSwing]:
    """Arcs of about 90 degrees with a leaf line from the centre to one end of the arc, in any units.

    Which arc end is the closed leaf (lying in the wall) is decided later, once walls are known.
    """
    import numpy as np  # noqa: PLC0415

    if not prims.segments:
        return []
    starts = np.array([s.a for s in prims.segments])
    ends = np.array([s.b for s in prims.segments])
    swings: list[DoorSwing] = []
    for arc in prims.arcs:
        if not QUARTER_TURN_RANGE_DEG[0] <= arc.sweep_deg <= QUARTER_TURN_RANGE_DEG[1] or arc.radius <= 0:
            continue
        tol = arc.radius * LEAF_TOLERANCE_FRACTION
        centre = np.array(arc.center)
        for far_end in (arc.start, arc.end):
            target = np.array(far_end)
            forward = (np.linalg.norm(starts - centre, axis=1) <= tol) & (np.linalg.norm(ends - target, axis=1) <= tol)
            backward = (np.linalg.norm(ends - centre, axis=1) <= tol) & (np.linalg.norm(starts - target, axis=1) <= tol)
            if forward.any() or backward.any():
                other = arc.end if far_end == arc.start else arc.start
                swings.append(DoorSwing(arc.center, arc.radius, far_end, other, arc.layer))
                break
    return swings
