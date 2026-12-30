import math
from collections import Counter
from typing import Any

from shapely.geometry import LineString, Point, Polygon

from strataiq_studio.ingestion.datum import RebasedDrawing
from strataiq_studio.ingestion.parsed import ParsedDrawing
from strataiq_studio.ingestion.source_format import SourceSignature
from strataiq_studio.ingestion.spec_models import (
    DrawingSpec,
    SpecAdjacency,
    SpecAnnotation,
    SpecContainer,
    SpecElement,
    SpecElementCount,
    SpecFrame,
    SpecLayer,
    SpecMaterialLayer,
    SpecMaterialSet,
    SpecOpening,
    SpecPropertySet,
    SpecQuantity,
    SpecRoom,
    SpecSlab,
    SpecSource,
    SpecSpatialHierarchy,
    SpecSpatialNode,
    SpecStorey,
    SpecTotals,
    SpecUnit,
    SpecUnits,
    SpecWall,
)
from strataiq_studio.models import OpeningKind
from strataiq_studio.qto.render import render_qto_markdown

HOST_WALL_TOLERANCE_M = 0.15
ADJACENT_ROOM_REACH_M = 0.35
DECIMALS = 3
ELEMENT_PREFIX = {"IfcStair": "stair", "IfcColumn": "column", "IfcCurtainWall": "curtain_wall"}
OPENING_CLASS = {OpeningKind.DOOR.value: "IfcDoor", OpeningKind.WINDOW.value: "IfcWindow"}


def _r(value: float) -> float:
    return round(value, DECIMALS)


def _pt(point: tuple[float, float]) -> tuple[float, float]:
    return (_r(point[0]), _r(point[1]))


def _ring(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [_pt(p) for p in points]


def _host_wall(position: tuple[float, float], walls: list[SpecWall]) -> str | None:
    best: tuple[float, str] | None = None
    for wall in walls:
        distance = LineString([wall.start, wall.end]).distance(Point(position))
        if distance <= wall.thickness_m / 2 + HOST_WALL_TOLERANCE_M and (best is None or distance < best[0]):
            best = (distance, wall.id)
    return best[1] if best else None


def _optional(meta: dict[str, Any], key: str) -> float | None:
    value = meta.get(key)
    return _r(float(value)) if value is not None else None


def _walls(parsed: ParsedDrawing, rebased: RebasedDrawing) -> list[SpecWall]:
    placed = [(level.id, wall) for level in rebased.plan.levels for wall in level.walls]
    return [
        SpecWall(
            id=f"wall_{index:02d}",
            storey_id=storey_id,
            ifc_class=meta.get("ifc_class", "IfcWall"),
            global_id=meta.get("global_id"),
            start=_pt(w.start),
            end=_pt(w.end),
            length_m=_r(math.dist(w.start, w.end)),
            thickness_m=_r(w.thickness),
            base_m=_optional(meta, "base_m"),
            height_m=_optional(meta, "height_m"),
            source=meta["source"],
            layer=meta["layer"],
        )
        for index, ((storey_id, w), meta) in enumerate(zip(placed, parsed.wall_meta, strict=True), start=1)
    ]


def _openings(parsed: ParsedDrawing, rebased: RebasedDrawing, walls: list[SpecWall]) -> list[SpecOpening]:
    by_guid = {w.global_id: w.id for w in walls if w.global_id}
    placed = [(level.id, o) for level in rebased.plan.levels for o in level.openings]
    result = []
    for (storey_id, o), meta in zip(placed, parsed.opening_meta, strict=True):
        host = by_guid.get(meta.get("host_global_id") or "") or _host_wall(
            o.position, [w for w in walls if w.storey_id == storey_id]
        )
        result.append(
            SpecOpening(
                id=o.id,
                storey_id=storey_id,
                kind=o.kind.value,
                ifc_class=meta.get("ifc_class", OPENING_CLASS[o.kind.value]),
                global_id=meta.get("global_id"),
                position=_pt(o.position),
                width_m=_r(o.width),
                sill_m=_optional(meta, "sill_m"),
                head_m=_optional(meta, "head_m"),
                block=meta["block"],
                layer=meta["layer"],
                width_source=meta["width_source"],
                host_wall_id=host,
            )
        )
    return result


def _units(rebased: RebasedDrawing, rooms: list[tuple[str, str, Polygon]]) -> list[SpecUnit]:
    units: list[SpecUnit] = []
    for index, unit in enumerate(rebased.unit_polygons, start=1):
        shape = Polygon(unit.polygon)
        inside = [
            rid for rid, sid, poly in rooms if sid == unit.storey_id and shape.contains(poly.representative_point())
        ]
        units.append(
            SpecUnit(
                id=f"unit_{index:02d}",
                storey_id=unit.storey_id,
                name=unit.name,
                polygon=_ring(unit.polygon),
                area_sqm=_r(shape.area),
                centroid=_pt((shape.centroid.x, shape.centroid.y)),
                room_ids=inside,
            )
        )
    return units


def _rooms(parsed: ParsedDrawing, rebased: RebasedDrawing) -> tuple[list[SpecRoom], list[SpecUnit]]:
    placed = [(level.id, r) for level in rebased.plan.levels for r in level.rooms]
    shapes = [(r.id, storey_id, Polygon(r.polygon)) for storey_id, r in placed]
    units = _units(rebased, shapes)
    membership = {room_id: unit.id for unit in units for room_id in unit.room_ids}
    rooms = [
        SpecRoom(
            id=r.id,
            storey_id=storey_id,
            ifc_class="IfcSpace",
            global_id=meta.get("global_id"),
            name=r.name,
            layer=meta["layer"],
            polygon=_ring(r.polygon),
            area_sqm=_r(shape.area),
            perimeter_m=_r(shape.length),
            height_m=_optional(meta, "height_m"),
            centroid=_pt((shape.centroid.x, shape.centroid.y)),
            unit_id=membership.get(r.id),
        )
        for (storey_id, r), (_, _, shape), meta in zip(placed, shapes, parsed.room_meta, strict=True)
    ]
    return rooms, units


def _slabs(rebased: RebasedDrawing) -> list[SpecSlab]:
    return [
        SpecSlab(
            id=f"slab_{index:02d}",
            storey_id=s.storey_id,
            global_id=s.global_id,
            name=s.name,
            predefined_type=s.predefined_type,
            polygon=_ring(s.polygon),
            area_sqm=_r(Polygon(s.polygon).area),
            thickness_m=_r(s.thickness_m),
            top_m=_r(s.top_m),
            slope_deg=_r(s.slope_deg),
        )
        for index, s in enumerate(rebased.slabs, start=1)
    ]


def _elements(rebased: RebasedDrawing) -> list[SpecElement]:
    counters: Counter[str] = Counter()
    result = []
    for e in rebased.elements:
        counters[e.ifc_class] += 1
        result.append(
            SpecElement(
                id=f"{ELEMENT_PREFIX.get(e.ifc_class, 'element')}_{counters[e.ifc_class]:02d}",
                storey_id=e.storey_id,
                ifc_class=e.ifc_class,
                global_id=e.global_id,
                name=e.name,
                footprint=_ring(e.footprint),
                base_m=_r(e.base_m),
                height_m=_r(e.height_m),
            )
        )
    return result


def _topology(openings: list[SpecOpening], rooms: list[SpecRoom], walls: list[SpecWall]) -> list[SpecAdjacency]:
    thickness = {w.id: w.thickness_m for w in walls}
    links = []
    for opening in openings:
        reach = thickness.get(opening.host_wall_id or "", 0.0) / 2 + ADJACENT_ROOM_REACH_M
        spot = Point(opening.position)
        near = sorted(
            (Polygon(room.polygon).exterior.distance(spot), room.id)
            for room in rooms
            if room.storey_id == opening.storey_id and Polygon(room.polygon).exterior.distance(spot) <= reach
        )
        links.append(
            SpecAdjacency(
                opening_id=opening.id,
                kind=opening.kind,
                storey_id=opening.storey_id,
                room_ids=sorted(room_id for _, room_id in near[:2]),
            )
        )
    return links


def _storeys(parsed: ParsedDrawing, rebased: RebasedDrawing, rooms: list[SpecRoom]) -> list[SpecStorey]:
    walkable = [s for s in parsed.spatial.storeys if s.walkable]
    floors = {s.id: index for index, s in enumerate(walkable, start=1)}
    return [
        SpecStorey(
            id=s.id,
            name=s.name,
            global_id=s.global_id,
            elevation_m=_r(s.elevation_m - rebased.datum_elevation_m),
            height_m=_r(s.height_m),
            walkable=s.walkable,
            floor_number=floors.get(s.id),
            space_ids=[r.id for r in rooms if r.storey_id == s.id],
        )
        for s in parsed.spatial.storeys
    ]


def _element_ids(spec_parts: list[list[Any]]) -> dict[str, str]:
    ids: dict[str, str] = {}
    for part in spec_parts:
        for item in part:
            if item.global_id and item.global_id not in ids:
                ids[item.global_id] = item.id
    return ids


def build_drawing_spec(  # noqa: PLR0913
    parsed: ParsedDrawing,
    rebased: RebasedDrawing,
    *,
    filename: str,
    sha256: str,
    signature: SourceSignature,
    converted_from: str | None = None,
) -> DrawingSpec:
    """Deterministic mapping of a parsed source onto the ISO-structured spec; every extracted element lands here."""
    datum = rebased.datum_xy
    walls = _walls(parsed, rebased)
    openings = _openings(parsed, rebased, walls)
    rooms, units = _rooms(parsed, rebased)
    slabs = _slabs(rebased)
    elements = _elements(rebased)
    ids = _element_ids([walls, openings, slabs, elements, rooms])
    quantities = [
        SpecQuantity(
            global_id=q.global_id,
            element_id=ids.get(q.global_id),
            ifc_class=q.ifc_class,
            quantity_set=q.quantity_set,
            name=q.name,
            value=q.value,
            unit=q.unit,
        )
        for q in parsed.quantities
    ]
    property_sets = [
        SpecPropertySet(
            global_id=p.global_id,
            element_id=ids.get(p.global_id),
            ifc_class=p.ifc_class,
            name=p.name,
            properties=p.properties,
        )
        for p in parsed.property_sets
    ]
    material_sets = [
        SpecMaterialSet(
            global_id=global_id,
            element_id=ids.get(global_id),
            layers=[SpecMaterialLayer(name=layer.name, thickness_m=layer.thickness_m) for layer in layers],
        )
        for global_id, layers in sorted(parsed.material_layers.items())
    ]
    annotations = [
        SpecAnnotation(text=text, position=_pt((position[0] - datum[0], position[1] - datum[1])), layer=layer)
        for position, text, layer in parsed.annotations
    ]
    storeys = _storeys(parsed, rebased, rooms)
    schedule = Counter(
        [w.ifc_class for w in walls]
        + [o.ifc_class for o in openings]
        + ["IfcSlab"] * len(slabs)
        + [e.ifc_class for e in elements]
        + ["IfcSpace"] * len(rooms)
        + ["IfcBuildingStorey"] * len(storeys)
    )
    xs = [p[0] for w in walls for p in (w.start, w.end)] + [p[0] for r in rooms for p in r.polygon]
    zs = [p[1] for w in walls for p in (w.start, w.end)] + [p[1] for r in rooms for p in r.polygon]
    datum_origin = (_r(datum[0]), _r(datum[1]), _r(rebased.datum_elevation_m))
    spatial = parsed.spatial
    return DrawingSpec(
        container=SpecContainer(
            container_id=f"SIQ-{sha256[:12].upper()}",
            source_sha256=sha256,
            schema_version=signature.schema_version,
            units="metre",
            datum_origin=datum_origin,
            coordinate_reference=parsed.coordinate_reference,
        ),
        source=SpecSource(
            filename=filename,
            sha256=sha256,
            format=signature.format.value,
            schema_version=signature.schema_version,
            description=signature.description,
            converted_from=converted_from,
            originating_application=parsed.originating_application,
        ),
        units=SpecUnits(
            source_length_unit=parsed.length_unit,
            insunits_code=parsed.header_units,
            factor_to_m=parsed.scale.factor_to_m,
            scale_method=parsed.scale.method.value,
            scale_confidence=parsed.scale.confidence,
            needs_confirmation=parsed.scale.needs_confirmation,
            extent_m=_r(parsed.extent_m),
        ),
        frame=SpecFrame(
            datum_xy=_pt(datum),
            datum_elevation_m=_r(rebased.datum_elevation_m),
            datum_source=rebased.datum_source,
            coordinate_reference=parsed.coordinate_reference,
            true_north_deg=parsed.true_north_deg,
            bounds_min=_pt((min(xs, default=0.0), min(zs, default=0.0))),
            bounds_max=_pt((max(xs, default=0.0), max(zs, default=0.0))),
        ),
        spatial=SpecSpatialHierarchy(
            project=SpecSpatialNode(
                ifc_class="IfcProject", name=spatial.project.name, global_id=spatial.project.global_id
            ),
            site=SpecSpatialNode(ifc_class="IfcSite", name=spatial.site.name, global_id=spatial.site.global_id),
            building=SpecSpatialNode(
                ifc_class="IfcBuilding", name=spatial.building.name, global_id=spatial.building.global_id
            ),
            storeys=storeys,
            derived=spatial.derived,
        ),
        element_schedule=[SpecElementCount(ifc_class=k, count=v) for k, v in sorted(schedule.items())],
        layers=[SpecLayer(**layer) for layer in parsed.layers],
        walls=walls,
        openings=openings,
        slabs=slabs,
        elements=elements,
        rooms=rooms,
        units_detected=units,
        annotations=annotations,
        quantities=quantities,
        property_sets=property_sets,
        material_sets=material_sets,
        topology=_topology(openings, rooms, walls),
        totals=SpecTotals(
            storey_count=len(storeys),
            walkable_storey_count=sum(1 for s in storeys if s.walkable),
            wall_count=len(walls),
            wall_length_m=_r(sum(w.length_m for w in walls)),
            opening_count=len(openings),
            slab_count=len(slabs),
            slab_area_sqm=_r(sum(s.area_sqm for s in slabs)),
            element_count=len(elements),
            room_count=len(rooms),
            room_area_sqm=_r(sum(r.area_sqm for r in rooms)),
            unit_count=len(units),
            annotation_count=len(annotations),
            quantity_count=len(quantities),
            property_set_count=len(property_sets),
        ),
        warnings=list(parsed.warnings),
        notes=list(parsed.notes),
    )


def _cell(value: Any) -> str:  # noqa: ANN401
    if value is None:
        return "-"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _xy(point: tuple[float, float]) -> str:
    return f"({point[0]:.3f}, {point[1]:.3f})"


def _m(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _boundaries(items: list[Any], points: str) -> list[str]:
    lines = [f"- **{i.id}** {i.name}: " + " -> ".join(_xy(p) for p in getattr(i, points)) for i in items]
    return lines or ["_none_"]


def _header_sections(spec: DrawingSpec) -> list[str]:
    container, units, frame, spatial = spec.container, spec.units, spec.frame, spec.spatial
    return [
        "## 1. ISO 19650 information container",
        _table(
            ["field", "value"],
            [
                ["container id", container.container_id],
                ["source file", spec.source.filename],
                ["source sha256", container.source_sha256],
                ["format", spec.source.description],
                ["schema version", container.schema_version],
                ["originating application", spec.source.originating_application],
                ["converted from", spec.source.converted_from],
                ["units", f"{container.units} (source: {units.source_length_unit})"],
                ["datum origin (x, y, z)", "({:.3f}, {:.3f}, {:.3f})".format(*container.datum_origin)],
                ["coordinate reference", container.coordinate_reference],
                ["true north (deg)", frame.true_north_deg],
                ["spec schema version", container.spec_schema_version],
            ],
        ),
        "## 2. Units and scale",
        _table(
            ["field", "value"],
            [
                ["$INSUNITS", units.insunits_code],
                [
                    "scale to metres",
                    f"{units.factor_to_m:g} ({units.scale_method}, conf. {units.scale_confidence:.2f})",
                ],
                ["needs scale confirmation", "yes" if units.needs_confirmation else "no"],
                ["largest extent", f"{units.extent_m:.3f} m"],
            ],
        ),
        "## 3. Coordinate frame",
        "Local frame: x east, z south, y up, metres; storey elevations are relative to the datum elevation.",
        "",
        _table(
            ["field", "value"],
            [
                ["datum (source metres)", _xy(frame.datum_xy)],
                ["datum elevation (source metres)", f"{frame.datum_elevation_m:.3f}"],
                ["datum source", frame.datum_source],
                ["bounds min", _xy(frame.bounds_min)],
                ["bounds max", _xy(frame.bounds_max)],
            ],
        ),
        "## 4. Spatial hierarchy (ISO 16739-1)",
        _table(
            ["level", "IFC class", "name", "GlobalId"],
            [
                ["project", spatial.project.ifc_class, spatial.project.name, spatial.project.global_id],
                ["site", spatial.site.ifc_class, spatial.site.name, spatial.site.global_id],
                ["building", spatial.building.ifc_class, spatial.building.name, spatial.building.global_id],
            ],
        ),
        f"Hierarchy {'derived from a 2D drawing' if spatial.derived else 'read from the IFC model'}.",
        "",
        "### Storeys (IfcBuildingStorey)",
        _table(
            ["id", "name", "GlobalId", "elevation (m)", "height (m)", "walkable", "floor", "spaces (IfcSpace)"],
            [
                [
                    s.id,
                    s.name,
                    s.global_id,
                    f"{s.elevation_m:.3f}",
                    f"{s.height_m:.3f}",
                    "yes" if s.walkable else "no",
                    s.floor_number,
                    ", ".join(s.space_ids) or "-",
                ]
                for s in spatial.storeys
            ],
        ),
    ]


def _element_sections(spec: DrawingSpec) -> list[str]:
    totals = spec.totals
    return [
        "## 5. Element schedule",
        _table(["IFC class", "count"], [[e.ifc_class, e.count] for e in spec.element_schedule]),
        "## 6. Totals",
        _table(
            [
                "storeys",
                "walls",
                "wall length (m)",
                "openings",
                "slabs",
                "slab area (m²)",
                "elements",
                "rooms",
                "room area (m²)",
                "units",
                "quantities",
                "property sets",
                "annotations",
            ],
            [
                [
                    totals.storey_count,
                    totals.wall_count,
                    f"{totals.wall_length_m:.3f}",
                    totals.opening_count,
                    totals.slab_count,
                    f"{totals.slab_area_sqm:.3f}",
                    totals.element_count,
                    totals.room_count,
                    f"{totals.room_area_sqm:.3f}",
                    totals.unit_count,
                    totals.quantity_count,
                    totals.property_set_count,
                    totals.annotation_count,
                ]
            ],
        ),
        "## 7. Layers",
        _table(
            ["layer", "kind", "entities"],
            [
                [layer.name, layer.kind, ", ".join(f"{k} x{v}" for k, v in layer.entities.items()) or "-"]
                for layer in spec.layers
            ],
        ),
        "## 8. Walls",
        _table(
            [
                "id",
                "storey",
                "IFC class",
                "start (x, z)",
                "end (x, z)",
                "length (m)",
                "thickness (m)",
                "base (m)",
                "height (m)",
                "source",
                "GlobalId / layer",
            ],
            [
                [
                    w.id,
                    w.storey_id,
                    w.ifc_class,
                    _xy(w.start),
                    _xy(w.end),
                    f"{w.length_m:.3f}",
                    f"{w.thickness_m:.3f}",
                    _m(w.base_m),
                    _m(w.height_m),
                    w.source,
                    w.global_id or w.layer,
                ]
                for w in spec.walls
            ],
        ),
        "## 9. Openings",
        _table(
            [
                "id",
                "storey",
                "kind",
                "position (x, z)",
                "width (m)",
                "sill (m)",
                "head (m)",
                "host wall",
                "block",
                "width source",
                "GlobalId / layer",
            ],
            [
                [
                    o.id,
                    o.storey_id,
                    o.kind,
                    _xy(o.position),
                    f"{o.width_m:.3f}",
                    _m(o.sill_m),
                    _m(o.head_m),
                    o.host_wall_id,
                    o.block,
                    o.width_source,
                    o.global_id or o.layer,
                ]
                for o in spec.openings
            ],
        ),
        "## 10. Slabs (IfcSlab)",
        _table(
            ["id", "storey", "name", "type", "area (m²)", "thickness (m)", "top (m)", "GlobalId"],
            [
                [
                    s.id,
                    s.storey_id,
                    s.name,
                    s.predefined_type,
                    f"{s.area_sqm:.3f}",
                    f"{s.thickness_m:.3f}",
                    f"{s.top_m:.3f}",
                    s.global_id,
                ]
                for s in spec.slabs
            ],
        ),
        "### Slab boundaries",
        *_boundaries(spec.slabs, "polygon"),
        "",
        "## 11. Stairs, columns and curtain walls",
        _table(
            ["id", "storey", "IFC class", "name", "base (m)", "height (m)", "footprint", "GlobalId"],
            [
                [
                    e.id,
                    e.storey_id,
                    e.ifc_class,
                    e.name,
                    f"{e.base_m:.3f}",
                    f"{e.height_m:.3f}",
                    " -> ".join(_xy(p) for p in e.footprint),
                    e.global_id,
                ]
                for e in spec.elements
            ],
        ),
    ]


def _space_sections(spec: DrawingSpec) -> list[str]:
    return [
        "## 12. Room schedule (IfcSpace)",
        _table(
            [
                "id",
                "storey",
                "name",
                "area (m²)",
                "perimeter (m)",
                "height (m)",
                "centroid (x, z)",
                "unit",
                "GlobalId / layer",
            ],
            [
                [
                    r.id,
                    r.storey_id,
                    r.name,
                    f"{r.area_sqm:.3f}",
                    f"{r.perimeter_m:.3f}",
                    _m(r.height_m),
                    _xy(r.centroid),
                    r.unit_id,
                    r.global_id or r.layer,
                ]
                for r in spec.rooms
            ],
        ),
        "### Room boundaries",
        *_boundaries(spec.rooms, "polygon"),
        "",
        "## 13. Units",
        _table(
            ["id", "storey", "name", "area (m²)", "centroid (x, z)", "rooms"],
            [
                [u.id, u.storey_id, u.name, f"{u.area_sqm:.3f}", _xy(u.centroid), ", ".join(u.room_ids) or "-"]
                for u in spec.units_detected
            ],
        ),
        "### Unit boundaries",
        *_boundaries(spec.units_detected, "polygon"),
        "",
        "## 14. Topology",
        _table(
            ["opening", "kind", "storey", "connects"],
            [
                [
                    t.opening_id,
                    t.kind,
                    t.storey_id,
                    " <-> ".join(t.room_ids) + (" <-> exterior" if len(t.room_ids) == 1 else "") if t.room_ids else "-",
                ]
                for t in spec.topology
            ],
        ),
    ]


def _data_sections(spec: DrawingSpec, floorplan_sha256: str) -> list[str]:
    parts = [
        "## 15. Quantities (IfcElementQuantity)",
        _table(
            ["element", "IFC class", "quantity set", "name", "value", "unit", "GlobalId"],
            [
                [q.element_id, q.ifc_class, q.quantity_set, q.name, f"{q.value:g}", q.unit, q.global_id]
                for q in spec.quantities
            ],
        ),
        "## 16. Property sets (IfcPropertySet)",
        _table(
            ["element", "IFC class", "property set", "properties", "GlobalId"],
            [
                [
                    p.element_id,
                    p.ifc_class,
                    p.name,
                    "; ".join(f"{k}={v}" for k, v in p.properties.items()) or "-",
                    p.global_id,
                ]
                for p in spec.property_sets
            ],
        ),
        "## 17. Annotations",
        _table(["text", "position (x, z)", "layer"], [[a.text, _xy(a.position), a.layer] for a in spec.annotations]),
        "## 18. Warnings and notes",
    ]
    parts += [f"- WARNING: {w}" for w in spec.warnings] + [f"- NOTE: {n}" for n in spec.notes] or ["_none_"]
    parts += [
        "",
        "## 19. Machine-readable twin",
        f"`floorplan.json` (key `drawing_spec`) carries this exact data; its sha256 is `{floorplan_sha256}`.",
        "",
    ]
    return parts


def render_markdown(spec: DrawingSpec, floorplan_sha256: str) -> str:
    """Deterministic, lossless Markdown rendering of the spec: every coordinate, row and annotation is present."""
    parts = [
        f"# Drawing specification: {spec.source.filename}",
        "",
        "Generated by pure code (no AI). Coordinates are metres in the local frame of section 3; "
        "add the datum to recover source coordinates.",
        "",
        *_header_sections(spec),
        *_element_sections(spec),
        *_space_sections(spec),
        *_data_sections(spec, floorplan_sha256),
        *(render_qto_markdown(spec.qto) if spec.qto else []),
    ]
    return "\n".join(parts)
