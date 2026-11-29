import math
from typing import Any

from shapely.geometry import LineString, Point, Polygon

from strataiq_studio.ingestion.dxf_parser import ParsedDrawing
from strataiq_studio.ingestion.spec_models import (
    DrawingSpec,
    SpecAnnotation,
    SpecFrame,
    SpecLayer,
    SpecOpening,
    SpecRoom,
    SpecSource,
    SpecTotals,
    SpecUnit,
    SpecUnits,
    SpecWall,
)
from strataiq_studio.tower.geometry import RebasedDrawing

HOST_WALL_TOLERANCE_M = 0.15
DECIMALS = 3


def _r(value: float) -> float:
    return round(value, DECIMALS)


def _pt(point: tuple[float, float]) -> tuple[float, float]:
    return (_r(point[0]), _r(point[1]))


def _host_wall(position: tuple[float, float], walls: list[SpecWall]) -> str | None:
    best: tuple[float, str] | None = None
    for wall in walls:
        distance = LineString([wall.start, wall.end]).distance(Point(position))
        if distance <= wall.thickness_m / 2 + HOST_WALL_TOLERANCE_M and (best is None or distance < best[0]):
            best = (distance, wall.id)
    return best[1] if best else None


def build_drawing_spec(  # noqa: PLR0913
    parsed: ParsedDrawing,
    rebased: RebasedDrawing,
    *,
    filename: str,
    sha256: str,
    file_format: str,
    converted_from: str | None = None,
) -> DrawingSpec:
    datum = rebased.datum_xy
    level = rebased.plan.levels[0]
    walls = [
        SpecWall(
            id=f"wall_{index:02d}",
            start=_pt(w.start),
            end=_pt(w.end),
            length_m=_r(math.dist(w.start, w.end)),
            thickness_m=_r(w.thickness),
            height_m=_r(w.height),
            source=meta["source"],
            layer=meta["layer"],
        )
        for index, (w, meta) in enumerate(zip(level.walls, parsed.wall_meta, strict=True), start=1)
    ]
    openings = [
        SpecOpening(
            id=o.id,
            kind=o.kind.value,
            position=_pt(o.position),
            width_m=_r(o.width),
            block=meta["block"],
            layer=meta["layer"],
            width_source=meta["width_source"],
            host_wall_id=_host_wall(o.position, walls),
        )
        for o, meta in zip(level.openings, parsed.opening_meta, strict=True)
    ]
    unit_specs: list[SpecUnit] = []
    for index, unit in enumerate(rebased.unit_polygons, start=1):
        shape = Polygon(unit.polygon)
        inside = [r.id for r in level.rooms if shape.contains(Polygon(r.polygon).representative_point())]
        unit_specs.append(
            SpecUnit(
                id=f"unit_{index:02d}",
                name=unit.name,
                polygon=[_pt(p) for p in unit.polygon],
                area_sqm=_r(shape.area),
                centroid=_pt((shape.centroid.x, shape.centroid.y)),
                room_ids=inside,
            )
        )
    membership = {room_id: unit.id for unit in unit_specs for room_id in unit.room_ids}
    rooms = [
        SpecRoom(
            id=r.id,
            name=r.name,
            layer=meta["layer"],
            polygon=[_pt(p) for p in r.polygon],
            area_sqm=_r(Polygon(r.polygon).area),
            perimeter_m=_r(Polygon(r.polygon).length),
            centroid=_pt((Polygon(r.polygon).centroid.x, Polygon(r.polygon).centroid.y)),
            unit_id=membership.get(r.id),
        )
        for r, meta in zip(level.rooms, parsed.room_meta, strict=True)
    ]
    annotations = [
        SpecAnnotation(text=text, position=_pt((position[0] - datum[0], position[1] - datum[1])), layer=layer)
        for position, text, layer in parsed.annotations
    ]
    xs = [p[0] for w in walls for p in (w.start, w.end)] + [p[0] for r in rooms for p in r.polygon]
    zs = [p[1] for w in walls for p in (w.start, w.end)] + [p[1] for r in rooms for p in r.polygon]
    return DrawingSpec(
        source=SpecSource(filename=filename, sha256=sha256, format=file_format, converted_from=converted_from),
        units=SpecUnits(
            insunits_code=parsed.header_units,
            factor_to_m=parsed.scale.factor_to_m,
            scale_method=parsed.scale.method.value,
            scale_confidence=parsed.scale.confidence,
            needs_confirmation=parsed.scale.needs_confirmation,
            extent_m=_r(parsed.extent_m),
        ),
        frame=SpecFrame(
            datum_xy=_pt(datum),
            datum_source=rebased.datum_source,
            bounds_min=_pt((min(xs, default=0.0), min(zs, default=0.0))),
            bounds_max=_pt((max(xs, default=0.0), max(zs, default=0.0))),
        ),
        layers=[SpecLayer(**layer) for layer in parsed.layers],
        walls=walls,
        openings=openings,
        rooms=rooms,
        units_detected=unit_specs,
        annotations=annotations,
        totals=SpecTotals(
            wall_count=len(walls),
            wall_length_m=_r(sum(w.length_m for w in walls)),
            opening_count=len(openings),
            room_count=len(rooms),
            room_area_sqm=_r(sum(r.area_sqm for r in rooms)),
            unit_count=len(unit_specs),
            annotation_count=len(annotations),
        ),
        warnings=list(parsed.warnings),
        notes=list(parsed.notes),
    )


def _cell(value: Any) -> str:  # noqa: ANN401
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _xy(point: tuple[float, float]) -> str:
    return f"({point[0]:.3f}, {point[1]:.3f})"


def render_markdown(spec: DrawingSpec, floorplan_sha256: str) -> str:
    """Deterministic, lossless Markdown rendering of the spec: every coordinate, row and annotation is present."""
    totals = spec.totals
    parts = [
        f"# Drawing specification: {spec.source.filename}",
        "",
        "Generated by pure code (no AI). Coordinates are meters in the local frame below (x east, z south); "
        "add the datum to recover drawing coordinates.",
        "",
        "## 1. Source and units",
        _table(
            ["field", "value"],
            [
                ["file", spec.source.filename],
                ["format", spec.source.format],
                ["converted from", spec.source.converted_from or "-"],
                ["sha256", spec.source.sha256],
                ["$INSUNITS", spec.units.insunits_code],
                [
                    "scale to meters",
                    f"{spec.units.factor_to_m:g} ({spec.units.scale_method}, conf. {spec.units.scale_confidence:.2f})",
                ],
                ["needs scale confirmation", "yes" if spec.units.needs_confirmation else "no"],
                ["largest extent", f"{spec.units.extent_m:.3f} m"],
            ],
        ),
        "## 2. Coordinate frame",
        _table(
            ["field", "value"],
            [
                ["datum (drawing meters)", _xy(spec.frame.datum_xy)],
                ["datum source", spec.frame.datum_source],
                ["bounds min", _xy(spec.frame.bounds_min)],
                ["bounds max", _xy(spec.frame.bounds_max)],
            ],
        ),
        "## 3. Totals",
        _table(
            ["walls", "wall length (m)", "openings", "rooms", "room area (m²)", "units", "annotations"],
            [
                [
                    totals.wall_count,
                    f"{totals.wall_length_m:.3f}",
                    totals.opening_count,
                    totals.room_count,
                    f"{totals.room_area_sqm:.3f}",
                    totals.unit_count,
                    totals.annotation_count,
                ]
            ],
        ),
        "## 4. Layers",
        _table(
            ["layer", "kind", "entities"],
            [
                [layer.name, layer.kind, ", ".join(f"{k} x{v}" for k, v in layer.entities.items()) or "-"]
                for layer in spec.layers
            ],
        ),
        "## 5. Walls",
        _table(
            ["id", "start (x, z)", "end (x, z)", "length (m)", "thickness (m)", "height (m)", "source", "layer"],
            [
                [
                    w.id,
                    _xy(w.start),
                    _xy(w.end),
                    f"{w.length_m:.3f}",
                    f"{w.thickness_m:.3f}",
                    f"{w.height_m:.3f}",
                    w.source,
                    w.layer,
                ]
                for w in spec.walls
            ],
        ),
        "## 6. Openings",
        _table(
            ["id", "kind", "position (x, z)", "width (m)", "host wall", "block", "width source", "layer"],
            [
                [
                    o.id,
                    o.kind,
                    _xy(o.position),
                    f"{o.width_m:.3f}",
                    o.host_wall_id or "-",
                    o.block,
                    o.width_source,
                    o.layer,
                ]
                for o in spec.openings
            ],
        ),
        "## 7. Room schedule",
        _table(
            ["id", "name", "area (m²)", "perimeter (m)", "centroid (x, z)", "unit", "layer"],
            [
                [r.id, r.name, f"{r.area_sqm:.3f}", f"{r.perimeter_m:.3f}", _xy(r.centroid), r.unit_id or "-", r.layer]
                for r in spec.rooms
            ],
        ),
        "### Room boundaries",
    ]
    parts += [f"- **{r.id}** {r.name}: " + " -> ".join(_xy(p) for p in r.polygon) for r in spec.rooms] or ["_none_"]
    parts += [
        "",
        "## 8. Units",
        _table(
            ["id", "name", "area (m²)", "centroid (x, z)", "rooms"],
            [
                [u.id, u.name, f"{u.area_sqm:.3f}", _xy(u.centroid), ", ".join(u.room_ids) or "-"]
                for u in spec.units_detected
            ],
        ),
        "### Unit boundaries",
    ]
    parts += [f"- **{u.id}** {u.name}: " + " -> ".join(_xy(p) for p in u.polygon) for u in spec.units_detected] or [
        "_none_"
    ]
    parts += [
        "",
        "## 9. Annotations",
        _table(["text", "position (x, z)", "layer"], [[a.text, _xy(a.position), a.layer] for a in spec.annotations]),
        "## 10. Warnings and notes",
    ]
    parts += [f"- WARNING: {w}" for w in spec.warnings] + [f"- NOTE: {n}" for n in spec.notes] or ["_none_"]
    parts += [
        "",
        "## 11. Machine-readable twin",
        f"`floorplan.json` (key `drawing_spec`) carries this exact data; its sha256 is `{floorplan_sha256}`.",
        "",
    ]
    return "\n".join(parts)
