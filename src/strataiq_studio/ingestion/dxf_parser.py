from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import ezdxf
from shapely.geometry import Point, Polygon

from strataiq_studio.constants import DEFAULT_CEILING_HEIGHT_M, DEFAULT_STOREY_HEIGHT_M, DRAWING_STOREY_ID
from strataiq_studio.errors import DrawingParseError
from strataiq_studio.ingestion import cad_primitives as cad
from strataiq_studio.ingestion import layout, walls
from strataiq_studio.ingestion.cad_primitives import Point2
from strataiq_studio.ingestion.datum import is_core_name
from strataiq_studio.ingestion.parsed import ParsedDrawing, SpatialInfo, SpatialNode, StoreyInfo, UnitPolygon
from strataiq_studio.ingestion.scale import UNIT_NAMES, detect_scale, structure_extent
from strataiq_studio.models import FloorPlan, Level, Opening, OpeningKind, Room, Wall

DOOR_RADIUS_M = (0.5, 1.5)
UNIT_NAME_KEYS = ("flat", "apt", "unit", "penthouse", "suite")
BUILDING_ROLES = frozenset({"wall", "door", "window", "opening"})
LABEL_ROLES = frozenset({"annotation", "area"})
LAYER_ROLE_NOTE = (
    "geometry was read by layer role: walls from wall layers, door swings from door layers, glazing from window layers"
)
FALLBACK_THICKNESS_NOTE = "no double-line walls were found; single lines were taken as walls of an assumed thickness"
DRAWING_STOREY_NAME = "Level 1"
DERIVED_HIERARCHY_NOTE = (
    "2D drawing: the ISO 16739-1 hierarchy is derived (one IfcBuildingStorey named after the drawing); "
    f"a 2D plan carries no heights, so the storey is {DEFAULT_STOREY_HEIGHT_M:g} m and walls use the design height"
)


def drawing_hierarchy(stem: str) -> SpatialInfo:
    """A single-storey ISO 16739-1 hierarchy for a 2D drawing; nothing here is read from IFC entities."""
    return SpatialInfo(
        project=SpatialNode(stem, None),
        site=SpatialNode(stem, None),
        building=SpatialNode(stem, None),
        storeys=[StoreyInfo(DRAWING_STOREY_ID, DRAWING_STOREY_NAME, 0.0, DEFAULT_STOREY_HEIGHT_M, None, True)],
        derived=True,
    )


def _scaled_segments(prims: cad.Primitives, factor: float) -> list[cad.Seg]:
    return [
        cad.Seg((s.a[0] * factor, s.a[1] * factor), (s.b[0] * factor, s.b[1] * factor), s.layer, s.dashed)
        for s in prims.segments
    ]


def _scaled_swings(prims: cad.Primitives, factor: float) -> list[cad.DoorSwing]:
    def move(p: Point2) -> Point2:
        return (p[0] * factor, p[1] * factor)

    swings = [
        replace(
            s, hinge=move(s.hinge), radius=s.radius * factor, closed_end=move(s.closed_end), open_end=move(s.open_end)
        )
        for s in cad.find_door_swings(prims)
    ]
    return [s for s in swings if DOOR_RADIUS_M[0] <= s.radius <= DOOR_RADIUS_M[1]]


def _extract_walls(
    segments: list[cad.Seg], notes: list[str]
) -> tuple[list[walls.WallPiece], list[cad.Seg], list[walls.WallPiece]]:
    pieces, leftovers = walls.pair_parallel_lines(segments)
    kept, rejected = walls.keep_structure(walls.merge_collinear(pieces))
    if kept:
        return kept, leftovers, rejected
    singles = walls.single_line_walls([s for s in segments if not s.dashed])
    kept, rejected = walls.keep_structure(singles)
    if kept:
        notes.append(FALLBACK_THICKNESS_NOTE)
    return kept, segments, rejected


def _is_core_group(rooms: list[Room], group: list[int]) -> bool:
    return all(is_core_name(rooms[i].name) for i in group)


def _unit_name(polygon: list[Point2], labels: list[cad.Label], index: int) -> str:
    shape = Polygon(polygon)
    named = [
        label
        for label in labels
        if shape.contains(Point(label.position)) and any(k in label.text.lower() for k in UNIT_NAME_KEYS)
    ]
    return " ".join(named[0].text.split()).title() if named else f"Unit {index}"


def _warnings(prims: cad.Primitives) -> list[str]:
    if not prims.skipped_hidden:
        return []
    return [f"{prims.skipped_hidden} entities on hidden or frozen layers were ignored"]


class _Inputs:
    """Which primitives feed which stage: everything for all stages without roles, or each layer role's own."""

    def __init__(self, prims: cad.Primitives, layer_role: Callable[[str], str | None] | None) -> None:
        self.by_role = layer_role is not None
        self.glazing = cad.Primitives()
        if layer_role is None:
            self.walls = self.doors = self.labels = self.building = prims
            return

        def only(roles: frozenset[str]) -> cad.Primitives:
            return cad.restrict(prims, lambda layer: layer_role(layer) in roles)

        self.walls = only(frozenset({"wall"}))
        self.doors = only(frozenset({"door", "opening"}))
        self.glazing = only(frozenset({"window", "opening"}))
        self.labels = only(LABEL_ROLES)
        self.building = only(BUILDING_ROLES)


def parse_dxf(
    path: Path,
    *,
    ceiling_height_m: float = DEFAULT_CEILING_HEIGHT_M,
    layer_role: Callable[[str], str | None] | None = None,
) -> ParsedDrawing:
    """Read a 2D DXF into a metres FloorPlan (not yet rebased).

    Without `layer_role` the geometry alone decides what is a wall, door or window; with it (a drawing that passed the
    layer conformance gate) each layer's role decides which geometry feeds which stage.
    """
    if path.suffix.lower() != ".dxf":
        raise DrawingParseError(f"parse_dxf reads .dxf only (got {path.name}); convert .dwg with convert_dwg_to_dxf")
    try:
        document = ezdxf.readfile(str(path))
    except (OSError, ezdxf.DXFError) as error:
        raise DrawingParseError(f"could not read the DXF: {error}") from error
    prims = cad.extract_primitives(document)
    inputs = _Inputs(prims, layer_role)
    if not inputs.walls.segments:
        raise DrawingParseError("the drawing contains no line, polyline, arc or hatch geometry in model space")
    header_units = int(document.header.get("$INSUNITS", 0))
    scale, notes = detect_scale(header_units, inputs.building)
    if inputs.by_role:
        notes.append(LAYER_ROLE_NOTE)
    factor = scale.factor_to_m
    segments = _scaled_segments(inputs.walls, factor)
    labels = [
        cad.Label((label.position[0] * factor, label.position[1] * factor), label.text, label.layer)
        for label in inputs.labels.labels
    ]
    kept, leftovers, rejected = _extract_walls(segments, notes)
    leftovers = [*leftovers, *_scaled_segments(inputs.glazing, factor)]
    kept, openings, bridges = layout.find_openings(kept, _scaled_swings(inputs.doors, factor), leftovers, rejected)
    all_pieces = kept + bridges
    built = [p for p in all_pieces if p.source != layout.PASSAGE_SOURCE]
    room_shapes = layout.find_rooms(all_pieces)
    room_shapes.sort(key=lambda r: (round(r.centroid.x, 1), r.centroid.y))
    names = layout.name_rooms(room_shapes, labels)
    rooms = [
        Room(
            id=f"room_{i:02d}",
            name=name or f"Room {i}",
            polygon=[(float(x), float(y)) for x, y in shape.exterior.coords][:-1],
        )
        for i, (shape, name) in enumerate(zip(room_shapes, names, strict=True), start=1)
    ]
    dwellings = [g for g in layout.group_units(room_shapes, openings, all_pieces) if not _is_core_group(rooms, g)]
    units = [
        UnitPolygon(_unit_name(poly := layout.unit_outline(room_shapes, group), labels, i), poly, DRAWING_STOREY_ID)
        for i, group in enumerate(dwellings, start=1)
    ]
    counters = {OpeningKind.DOOR: 0, OpeningKind.WINDOW: 0}
    plan_openings: list[Opening] = []
    for found in openings:
        counters[found.kind] += 1
        prefix = "door" if found.kind is OpeningKind.DOOR else "window"
        plan_openings.append(
            Opening(
                id=f"{prefix}_{counters[found.kind]:02d}",
                kind=found.kind,
                position=found.position,
                width=round(found.width, 3),
            )
        )
    plan = FloorPlan(
        units="meters",
        origin_rebased=False,
        levels=[
            Level(
                id=DRAWING_STOREY_ID,
                elevation=0.0,
                walls=[
                    Wall(start=p.start, end=p.end, thickness=round(p.thickness, 3), height=ceiling_height_m)
                    for p in built
                ],
                rooms=rooms,
                openings=plan_openings,
            )
        ],
    )
    return ParsedDrawing(
        plan=plan,
        unit_polygons=units,
        scale=scale,
        extent_m=structure_extent(inputs.building) * factor,
        source_format="DXF",
        spatial=drawing_hierarchy(path.stem),
        length_unit=UNIT_NAMES.get(factor, f"{factor:g} m per drawing unit"),
        notes=[*notes, DERIVED_HIERARCHY_NOTE],
        wall_meta=[{"source": p.source, "layer": p.layer} for p in built],
        opening_meta=[{"block": o.source, "layer": "-", "width_source": "MEASURED"} for o in openings],
        room_meta=[{"layer": "text-label" if name else "unnamed"} for name in names],
        annotations=[(label.position, label.text, label.layer) for label in labels],
        layers=[{**row, "kind": "geometry"} for row in cad.layer_inventory(document, prims)],
        header_units=header_units,
        warnings=_warnings(prims),
        originating_application=str(document.header.get("$ACADVER", "")) or None,
    )
