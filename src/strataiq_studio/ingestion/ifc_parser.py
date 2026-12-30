import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as ifc_element
import ifcopenshell.util.geolocation as ifc_geolocation
import ifcopenshell.util.placement as ifc_placement
import ifcopenshell.util.unit as ifc_unit
import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union

from strataiq_studio.errors import DrawingParseError
from strataiq_studio.ingestion.parsed import (
    ElementInfo,
    MaterialLayerInfo,
    ParsedDrawing,
    PropertySetInfo,
    PropertyValue,
    QuantityInfo,
    SlabInfo,
    SpatialInfo,
    SpatialNode,
    StoreyInfo,
    UnitPolygon,
)
from strataiq_studio.models import FloorPlan, Level, Opening, OpeningKind, Room, Wall
from strataiq_studio.tower.models import ScaleInfo, ScaleMethod

Point2 = tuple[float, float]
WALL_CLASSES = ("IfcWall",)
OPENING_CLASSES = {"IfcDoor": OpeningKind.DOOR, "IfcWindow": OpeningKind.WINDOW}
ELEMENT_CLASSES = ("IfcStair", "IfcColumn", "IfcCurtainWall")
SCHEDULED_CLASSES = ("IfcWall", "IfcSlab", "IfcDoor", "IfcWindow", "IfcSpace", *ELEMENT_CLASSES)
QUANTITY_UNITS: dict[str, tuple[str | None, str]] = {
    "IfcQuantityLength": ("LENGTHUNIT", "m"),
    "IfcQuantityArea": ("AREAUNIT", "m2"),
    "IfcQuantityVolume": ("VOLUMEUNIT", "m3"),
    "IfcQuantityCount": (None, "count"),
}
MIN_AREA_SQM = 0.05
MIN_TRIANGLE_AREA_SQM = 1e-9
MIN_THICKNESS_M = 0.01
MIN_UPWARD_NZ = 0.01
UNIT_MERGE_GAP_M = 0.35
DECIMALS = 4


@dataclass(frozen=True)
class _Shape:
    points: np.ndarray
    triangles: np.ndarray

    @property
    def z_range(self) -> tuple[float, float]:
        return float(self.points[:, 2].min()), float(self.points[:, 2].max())

    @property
    def xy(self) -> list[Point2]:
        return [(float(x), float(y)) for x, y in self.points[:, :2]]


@dataclass
class _Context:
    model: Any
    settings: Any
    length_scale: float
    warnings: list[str]
    skipped: dict[str, int]


def _r(value: float) -> float:
    return round(value, DECIMALS)


def _shape(ctx: _Context, element: Any) -> _Shape | None:  # noqa: ANN401
    """World-coordinate triangulation in metres; aggregates without their own body use their parts' geometry."""
    parts = [element] if element.Representation else sorted(ifc_element.get_parts(element), key=lambda p: p.id())
    points: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    for part in parts:
        if not part.Representation:
            continue
        try:
            shape: Any = ifcopenshell.geom.create_shape(ctx.settings, part)
        except RuntimeError as error:
            ctx.warnings.append(f"{part.is_a()} {part.GlobalId} has geometry IfcOpenShell cannot evaluate: {error}")
            continue
        verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
        faces = np.array(shape.geometry.faces, dtype=int).reshape(-1, 3)
        triangles.append(verts[faces])
        points.append(verts)
    if not points:
        return None
    return _Shape(np.vstack(points), np.vstack(triangles))


def _footprints(shape: _Shape) -> list[Polygon]:
    """Plan outline(s) of a solid: the union of its triangles projected onto the ground plane."""
    pieces = [Polygon(tri[:, :2]) for tri in shape.triangles]
    union = unary_union([p for p in pieces if p.is_valid and p.area > MIN_TRIANGLE_AREA_SQM]).buffer(0)
    polygons = [union] if isinstance(union, Polygon) else list(getattr(union, "geoms", []))
    return [p.simplify(0.002) for p in polygons if isinstance(p, Polygon) and p.area >= MIN_AREA_SQM]


def _footprint(shape: _Shape) -> Polygon | None:
    return max(_footprints(shape), key=lambda p: p.area, default=None)


def _ring(polygon: Polygon) -> list[Point2]:
    return [(_r(x), _r(y)) for x, y in list(polygon.exterior.coords)[:-1]]


def _oriented_box(shape: _Shape) -> tuple[Polygon, float, float, Point2, Point2] | None:
    """Minimum rotated rectangle of the plan projection: (box, length, thickness, axis start, axis end)."""
    box = MultiPoint(shape.xy).minimum_rotated_rectangle
    if not isinstance(box, Polygon):
        return None
    c = list(box.exterior.coords)[:4]
    side_a, side_b = math.dist(c[0], c[1]), math.dist(c[1], c[2])
    if side_a >= side_b:
        start = ((c[0][0] + c[3][0]) / 2, (c[0][1] + c[3][1]) / 2)
        end = ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2)
        return box, side_a, side_b, start, end
    start = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2)
    end = ((c[3][0] + c[2][0]) / 2, (c[3][1] + c[2][1]) / 2)
    return box, side_b, side_a, start, end


def _storey_of(element: Any) -> Any:  # noqa: ANN401
    container = ifc_element.get_container(element, ifc_class="IfcBuildingStorey")
    if container is not None:
        return container
    parent = ifc_element.get_aggregate(element)
    while parent is not None and not parent.is_a("IfcBuildingStorey"):
        parent = ifc_element.get_aggregate(parent)
    return parent


def _node(entity: Any, fallback: str) -> SpatialNode:  # noqa: ANN401
    return SpatialNode(
        str(entity.Name or entity.LongName or fallback) if entity else fallback, entity.GlobalId if entity else None
    )


def _scalar(value: Any) -> PropertyValue:  # noqa: ANN401
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return _r(value)
    return str(value)


def _quantities(ctx: _Context, element: Any) -> list[QuantityInfo]:  # noqa: ANN401
    found: list[QuantityInfo] = []
    for rel in element.IsDefinedBy or []:
        definition = rel.RelatingPropertyDefinition if rel.is_a("IfcRelDefinesByProperties") else None
        if definition is None or not definition.is_a("IfcElementQuantity"):
            continue
        for quantity in definition.Quantities:
            kind = quantity.is_a()
            if kind not in QUANTITY_UNITS:
                continue
            unit_type, label = QUANTITY_UNITS[kind]
            raw = float(quantity[3])
            if quantity.Unit is not None:
                value, label = raw, ifc_unit.get_full_unit_name(quantity.Unit).lower()
            else:
                value = raw * (ifc_unit.calculate_unit_scale(ctx.model, unit_type) if unit_type else 1.0)
            found.append(
                QuantityInfo(element.GlobalId, element.is_a(), definition.Name, quantity.Name, _r(value), label)
            )
    return found


def _property_sets(element: Any) -> list[PropertySetInfo]:  # noqa: ANN401
    psets = ifc_element.get_psets(element, psets_only=True)
    return [
        PropertySetInfo(
            element.GlobalId,
            element.is_a(),
            name,
            {key: _scalar(value) for key, value in sorted(values.items()) if key != "id"},
        )
        for name, values in sorted(psets.items())
    ]


def _building(model: Any) -> Any:  # noqa: ANN401
    buildings = [b for b in model.by_type("IfcBuilding") if any(s.is_a("IfcBuildingStorey") for s in _children(b))]
    if not buildings:
        raise DrawingParseError("the IFC model has no IfcBuilding with IfcBuildingStorey children")
    if len(buildings) > 1:
        names = ", ".join(str(b.Name or b.GlobalId) for b in buildings)
        raise DrawingParseError(f"the IFC model contains {len(buildings)} buildings ({names}); upload one per file")
    return buildings[0]


def _children(entity: Any) -> list[Any]:  # noqa: ANN401
    return [child for rel in entity.IsDecomposedBy or [] for child in rel.RelatedObjects]


def _storey_elevation(ctx: _Context, storey: Any) -> float:  # noqa: ANN401
    if storey.ObjectPlacement is not None:
        return float(ifc_placement.get_local_placement(storey.ObjectPlacement)[2, 3]) * ctx.length_scale
    return float(storey.Elevation or 0.0) * ctx.length_scale


@dataclass
class _Level:
    storey: Any
    id: str
    name: str
    elevation: float
    walls: list[tuple[Wall, dict[str, Any]]]
    openings: list[tuple[Opening, dict[str, Any]]]
    rooms: list[tuple[Polygon, dict[str, Any]]]
    top_z: float


def _collect(ctx: _Context, levels: dict[int, _Level], ifc_class: str) -> list[tuple[Any, _Level, _Shape]]:
    found = []
    for element in sorted(ctx.model.by_type(ifc_class), key=lambda e: e.GlobalId):
        storey = _storey_of(element)
        level = levels.get(storey.id()) if storey is not None else None
        if level is None:
            ctx.skipped[ifc_class] += 1
            continue
        shape = _shape(ctx, element)
        if shape is None:
            ctx.skipped[ifc_class] += 1
            continue
        level.top_z = max(level.top_z, shape.z_range[1])
        found.append((element, level, shape))
    return found


def _walls(ctx: _Context, levels: dict[int, _Level]) -> dict[str, tuple[Wall, _Level]]:
    by_guid: dict[str, tuple[Wall, _Level]] = {}
    for element, level, shape in _collect(ctx, levels, "IfcWall"):
        box = _oriented_box(shape)
        if box is None or box[2] < MIN_THICKNESS_M:
            ctx.skipped["IfcWall"] += 1
            continue
        _, _, thickness, start, end = box
        low, high = shape.z_range
        wall = Wall(
            start=(_r(start[0]), _r(start[1])),
            end=(_r(end[0]), _r(end[1])),
            thickness=_r(thickness),
            height=_r(high - low),
        )
        meta = {
            "source": "IFC_BODY",
            "layer": element.is_a(),
            "global_id": element.GlobalId,
            "ifc_class": element.is_a(),
            "name": element.Name,
            "height_m": _r(high - low),
            "base_m": _r(low - level.elevation),
        }
        level.walls.append((wall, meta))
        by_guid[element.GlobalId] = (wall, level)
    return by_guid


def _host_wall(element: Any) -> str | None:  # noqa: ANN401
    for rel in getattr(element, "FillsVoids", None) or []:
        voided = rel.RelatingOpeningElement.VoidsElements
        if voided:
            return str(voided[0].RelatingBuildingElement.GlobalId)
    return None


def _on_axis(point: Point2, wall: Wall) -> Point2:
    axis = LineString([wall.start, wall.end])
    projected = axis.interpolate(axis.project(Point(point)))
    return (_r(projected.x), _r(projected.y))


def _openings(ctx: _Context, levels: dict[int, _Level], walls: dict[str, tuple[Wall, _Level]]) -> None:
    for ifc_class, kind in OPENING_CLASSES.items():
        for element, level, shape in _collect(ctx, levels, ifc_class):
            box = _oriented_box(shape)
            if box is None:
                ctx.skipped[ifc_class] += 1
                continue
            polygon, length, _, _, _ = box
            declared = float(element.OverallWidth or 0.0) * ctx.length_scale
            width, width_source = (declared, "IFC_OVERALL_WIDTH") if declared > 0 else (length, "GEOMETRY")
            centre = (polygon.centroid.x, polygon.centroid.y)
            host_guid = _host_wall(element)
            host = walls.get(host_guid) if host_guid else None
            position = _on_axis(centre, host[0]) if host else (_r(centre[0]), _r(centre[1]))
            low, high = shape.z_range
            meta = {
                "block": element.is_a(),
                "layer": element.is_a(),
                "width_source": width_source,
                "global_id": element.GlobalId,
                "ifc_class": element.is_a(),
                "name": element.Name,
                "sill_m": _r(low - level.elevation),
                "head_m": _r(high - level.elevation),
                "host_global_id": host_guid,
            }
            level.openings.append((Opening(id="", kind=kind, position=position, width=_r(width)), meta))


def _spaces(ctx: _Context, levels: dict[int, _Level]) -> None:
    for element, level, shape in _collect(ctx, levels, "IfcSpace"):
        footprint = _footprint(shape)
        if footprint is None:
            ctx.skipped["IfcSpace"] += 1
            continue
        low, high = shape.z_range
        meta = {
            "layer": "IfcSpace",
            "global_id": element.GlobalId,
            "ifc_class": "IfcSpace",
            "name": str(element.LongName or element.Name or "").strip(),
            "number": element.Name,
            "height_m": _r(high - low),
        }
        level.rooms.append((footprint, meta))


def _slope_deg(shape: _Shape) -> float:
    """Area-weighted tilt of the upward-facing triangles: acos(sum(A_i * n_z) / sum(A_i))."""
    tri = shape.triangles
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.linalg.norm(normals, axis=1) / 2
    nz = np.divide(normals[:, 2], 2 * areas, out=np.zeros_like(areas), where=areas > MIN_TRIANGLE_AREA_SQM)
    upward = (nz > MIN_UPWARD_NZ) & (areas > MIN_TRIANGLE_AREA_SQM)
    if not upward.any():
        return 0.0
    mean_cos = float((areas[upward] * nz[upward]).sum() / areas[upward].sum())
    return math.degrees(math.acos(min(1.0, max(-1.0, mean_cos))))


def _material_layers(ctx: _Context, element: Any) -> list[MaterialLayerInfo]:  # noqa: ANN401
    material = ifc_element.get_material(element)
    if material is not None and material.is_a("IfcMaterialLayerSetUsage"):
        material = material.ForLayerSet
    if material is None or not material.is_a("IfcMaterialLayerSet"):
        return []
    return [
        MaterialLayerInfo(
            str(layer.Material.Name if layer.Material is not None else layer.Name or ""),
            _r(float(layer.LayerThickness) * ctx.length_scale),
        )
        for layer in material.MaterialLayers
    ]


def _material_sets(ctx: _Context, model: Any) -> dict[str, list[MaterialLayerInfo]]:  # noqa: ANN401
    sets: dict[str, list[MaterialLayerInfo]] = {}
    for ifc_class in ("IfcWall", "IfcSlab"):
        for element in sorted(model.by_type(ifc_class), key=lambda e: e.GlobalId):
            layers = _material_layers(ctx, element)
            if layers:
                sets[element.GlobalId] = layers
    return sets


def _slabs(ctx: _Context, levels: dict[int, _Level]) -> list[SlabInfo]:
    slabs: list[SlabInfo] = []
    for element, level, shape in _collect(ctx, levels, "IfcSlab"):
        low, high = shape.z_range
        slope = _r(_slope_deg(shape))
        for polygon in _footprints(shape):
            slabs.append(
                SlabInfo(
                    storey_id=level.id,
                    polygon=_ring(polygon),
                    thickness_m=_r(max(high - low, MIN_THICKNESS_M)),
                    top_m=_r(high - level.elevation),
                    global_id=element.GlobalId,
                    name=str(element.Name or ""),
                    predefined_type=str(element.PredefinedType or "NOTDEFINED"),
                    slope_deg=slope,
                )
            )
    return slabs


def _elements(ctx: _Context, levels: dict[int, _Level]) -> list[ElementInfo]:
    elements: list[ElementInfo] = []
    for ifc_class in ELEMENT_CLASSES:
        for element, level, shape in _collect(ctx, levels, ifc_class):
            box = _oriented_box(shape)
            if box is None:
                ctx.skipped[ifc_class] += 1
                continue
            low, high = shape.z_range
            elements.append(
                ElementInfo(
                    ifc_class=ifc_class,
                    storey_id=level.id,
                    footprint=_ring(box[0]),
                    base_m=_r(low - level.elevation),
                    height_m=_r(high - low),
                    global_id=element.GlobalId,
                    name=str(element.Name or ""),
                )
            )
    return elements


def _crs(model: Any) -> str:  # noqa: ANN401
    try:
        crs = ifc_geolocation.get_crs(model)
    except (AttributeError, IndexError, TypeError):
        crs = None
    name = (crs or {}).get("Name") if isinstance(crs, dict) else None
    return str(name) if name else "LOCAL_ENGINEERING (no IfcProjectedCRS / IfcMapConversion in the model)"


def _true_north(model: Any) -> float | None:  # noqa: ANN401
    contexts = model.by_type("IfcGeometricRepresentationContext", include_subtypes=False)
    if not any(context.TrueNorth for context in contexts):
        return None
    return _r(float(ifc_geolocation.get_true_north(model)))


def _presentation_layers(model: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    return [
        {"name": str(layer.Name), "kind": "presentation-layer", "entities": {"items": len(layer.AssignedItems)}}
        for layer in sorted(model.by_type("IfcPresentationLayerAssignment"), key=lambda layer: str(layer.Name))
    ]


def _units(levels: list[_Level], rooms: dict[str, Room], zones: list[Any]) -> list[UnitPolygon]:
    """Dwellings: IfcZone groupings of spaces when the model has them, else one outline per walkable storey."""
    by_guid = {meta["global_id"]: (level, room) for level in levels for room, meta in _level_rooms(level, rooms)}
    units: list[UnitPolygon] = []
    for zone in zones:
        members: dict[str, list[Room]] = defaultdict(list)
        for rel in zone.IsGroupedBy or []:
            for space in rel.RelatedObjects:
                if space.is_a("IfcSpace") and space.GlobalId in by_guid:
                    level, room = by_guid[space.GlobalId]
                    members[level.id].append(room)
        units += [
            _merged_unit(str(zone.Name or zone.GlobalId), group, storey_id) for storey_id, group in members.items()
        ]
    if units:
        return units
    return [
        _merged_unit(level.name, [room for room, _ in _level_rooms(level, rooms)], level.id)
        for level in levels
        if level.rooms
    ]


def _level_rooms(level: _Level, rooms: dict[str, Room]) -> list[tuple[Room, dict[str, Any]]]:
    return [(rooms[meta["global_id"]], meta) for _, meta in level.rooms]


def _merged_unit(name: str, members: list[Room], storey_id: str) -> UnitPolygon:
    grown = unary_union([Polygon(r.polygon).buffer(UNIT_MERGE_GAP_M, join_style="mitre") for r in members])
    merged = grown.buffer(-UNIT_MERGE_GAP_M, join_style="mitre")
    parts = [merged] if isinstance(merged, Polygon) else list(getattr(merged, "geoms", []))
    outline = max((p for p in parts if isinstance(p, Polygon)), key=lambda p: p.area)
    return UnitPolygon(name, _ring(outline.simplify(0.01)), storey_id)


def _open(path: Path) -> Any:  # noqa: ANN401
    try:
        return ifcopenshell.open(str(path))
    except (OSError, RuntimeError, ValueError) as error:
        raise DrawingParseError(f"IfcOpenShell could not read the IFC file: {error}") from error


def parse_ifc(path: Path) -> ParsedDrawing:  # noqa: C901, PLR0914
    """ISO 16739-1 model -> one plan level per walkable IfcBuildingStorey, in metres, in the model's world frame."""
    model = _open(path)
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    length_scale = float(ifc_unit.calculate_unit_scale(model, "LENGTHUNIT"))
    ctx = _Context(model, settings, length_scale, [], defaultdict(int))
    building = _building(model)
    storeys = sorted(
        (child for child in _children(building) if child.is_a("IfcBuildingStorey")),
        key=lambda storey: (_storey_elevation(ctx, storey), storey.GlobalId),
    )
    levels = {
        storey.id(): _Level(
            storey,
            f"storey_{index:02d}",
            str(storey.Name or f"Storey {index}"),
            _storey_elevation(ctx, storey),
            [],
            [],
            [],
            -math.inf,
        )
        for index, storey in enumerate(storeys, start=1)
    }
    walls = _walls(ctx, levels)
    _openings(ctx, levels, walls)
    _spaces(ctx, levels)
    slabs = _slabs(ctx, levels)
    elements = _elements(ctx, levels)

    ordered = [levels[storey.id()] for storey in storeys]
    walkable = [level for level in ordered if level.rooms and level.walls]
    storey_infos = []
    for index, level in enumerate(ordered):
        above = ordered[index + 1].elevation if index + 1 < len(ordered) else level.top_z
        height = above - level.elevation if math.isfinite(above) else 0.0
        storey_infos.append(
            StoreyInfo(
                level.id,
                level.name,
                _r(level.elevation),
                _r(max(height, 0.0)),
                level.storey.GlobalId,
                level in walkable,
            )
        )

    rooms: dict[str, Room] = {}
    plan_levels: list[Level] = []
    wall_meta: list[dict[str, Any]] = []
    opening_meta: list[dict[str, Any]] = []
    room_meta: list[dict[str, Any]] = []
    counters = {OpeningKind.DOOR: 0, OpeningKind.WINDOW: 0}
    for level in walkable:
        level.rooms.sort(key=lambda item: (round(item[0].centroid.x, 1), item[0].centroid.y, item[1]["global_id"]))
        level_rooms = []
        for polygon, meta in level.rooms:
            room = Room(
                id=f"room_{len(rooms) + 1:02d}", name=meta["name"] or f"Space {len(rooms) + 1}", polygon=_ring(polygon)
            )
            rooms[meta["global_id"]] = room
            level_rooms.append(room)
            room_meta.append(meta)
        level_openings = []
        for opening, meta in level.openings:
            counters[opening.kind] += 1
            prefix = "door" if opening.kind is OpeningKind.DOOR else "window"
            level_openings.append(opening.model_copy(update={"id": f"{prefix}_{counters[opening.kind]:02d}"}))
            opening_meta.append(meta)
        wall_meta += [meta for _, meta in level.walls]
        plan_levels.append(
            Level(
                id=level.id,
                elevation=_r(level.elevation),
                walls=[w for w, _ in level.walls],
                rooms=level_rooms,
                openings=level_openings,
            )
        )
    if not plan_levels:
        counts = {cls: len(model.by_type(cls)) for cls in SCHEDULED_CLASSES}
        raise DrawingParseError(
            "no walkable storey: no IfcBuildingStorey contains both IfcSpace and IfcWall geometry "
            f"(model counts: {counts})"
        )

    xs = [p[0] for level in plan_levels for wall in level.walls for p in (wall.start, wall.end)]
    ys = [p[1] for level in plan_levels for wall in level.walls for p in (wall.start, wall.end)]
    scheduled = [e for cls in SCHEDULED_CLASSES for e in sorted(model.by_type(cls), key=lambda e: e.GlobalId)]
    project = (model.by_type("IfcProject") or [None])[0]
    site = next((p for p in [ifc_element.get_aggregate(building)] if p is not None and p.is_a("IfcSite")), None)
    warnings = list(ctx.warnings)
    warnings += [
        f"{count} {cls} could not be placed on a storey or had no usable geometry"
        for cls, count in sorted(ctx.skipped.items())
    ]
    length_unit = ifc_unit.get_project_unit(model, "LENGTHUNIT")
    return ParsedDrawing(
        plan=FloorPlan(units="meters", origin_rebased=False, levels=plan_levels),
        unit_polygons=_units(walkable, rooms, model.by_type("IfcZone")),
        scale=ScaleInfo(factor_to_m=length_scale, method=ScaleMethod.HEADER, confidence=1.0, needs_confirmation=False),
        extent_m=max(max(xs) - min(xs), max(ys) - min(ys)),
        source_format="IFC",
        spatial=SpatialInfo(
            project=_node(project, path.stem),
            site=_node(site, "Default site"),
            building=_node(building, path.stem),
            storeys=storey_infos,
            derived=False,
        ),
        length_unit=ifc_unit.get_full_unit_name(length_unit).lower() if length_unit else "metre",
        notes=[
            f"{len(walkable)} of {len(ordered)} storeys are walkable (contain IfcSpace and IfcWall geometry)",
        ],
        wall_meta=wall_meta,
        opening_meta=opening_meta,
        room_meta=room_meta,
        layers=_presentation_layers(model),
        warnings=warnings,
        slabs=[s for s in slabs if s.storey_id in {level.id for level in ordered}],
        elements=elements,
        quantities=[q for element in scheduled for q in _quantities(ctx, element)],
        property_sets=[p for element in scheduled for p in _property_sets(element)],
        material_layers=_material_sets(ctx, model),
        coordinate_reference=_crs(model),
        true_north_deg=_true_north(model),
        originating_application=str(model.header.file_name.originating_system or "") or None,
    )
