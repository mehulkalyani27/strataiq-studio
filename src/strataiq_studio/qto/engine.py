import math
from collections import defaultdict
from dataclasses import dataclass

from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from strataiq_studio.errors import QuantityTakeoffError, Violation
from strataiq_studio.ingestion.spec_models import DrawingSpec, SpecOpening, SpecSlab, SpecWall
from strataiq_studio.qto import formulas as f
from strataiq_studio.qto.assemblies import Takeoff, WallInputs, slab_items, span_checks, wall_items, wall_layers
from strataiq_studio.qto.classifiers import (
    ROOF_CLASSES,
    SLAB_CLASSES,
    WALL_CLASSES,
    Classification,
    SlabFacts,
    WallFacts,
    classify_slab,
    classify_wall,
    is_wet_room,
)
from strataiq_studio.qto.geometry import mean_distance_to_boundary, sides_inside
from strataiq_studio.qto.models import (
    AggregatedItem,
    ElementKind,
    ElementQto,
    MaterialItem,
    QtoCheck,
    QtoLayer,
    QtoSchedule,
    QtoTotals,
)
from strataiq_studio.qto.rules import ConcreteAssembly, RuleTable, WallAssembly, load_rules

AREA_TOLERANCE = 0.01
CEMENT, CEMENT_BAGS = "cement_opc", "cement_opc_bags"


@dataclass(frozen=True)
class _Slab:
    id: str
    global_id: str | None
    storey_id: str
    predefined_type: str
    name: str
    polygon: Polygon
    area_sqm: float
    thickness_m: float
    slope_deg: float
    derived: bool


@dataclass
class _Context:
    rooms: dict[str, list[Polygon]]
    wet_rooms: dict[str, list[Polygon]]
    footprints: dict[str, Polygon]
    roof_storeys: set[str]
    layers: dict[str, list[tuple[str, float]]]
    props: dict[str, dict[str, object]]
    elevations: dict[str, float]


class _Run:
    def __init__(self, spec: DrawingSpec, rules: RuleTable) -> None:
        self.spec = spec
        self.rules = rules
        self.failures: list[Violation] = []
        self.defaults: list[Violation] = []

    def fail(self, rule: str, message: str, location: str) -> None:
        self.failures.append(Violation(rule, message, location))

    def default(self, message: str, location: str) -> None:
        self.defaults.append(Violation("QTO-DEFAULT", message, location))


def _polygons(items: list[Polygon]) -> list[Polygon]:
    return [p for p in items if isinstance(p, Polygon) and not p.is_empty]


def _footprint(wall: SpecWall) -> Polygon:
    shape = LineString([wall.start, wall.end]).buffer(wall.thickness_m / 2, cap_style="flat")
    return shape if isinstance(shape, Polygon) else Polygon()


def _context(spec: DrawingSpec) -> _Context:
    rules, _ = load_rules()
    rooms: dict[str, list[Polygon]] = defaultdict(list)
    wet: dict[str, list[Polygon]] = defaultdict(list)
    for room in spec.rooms:
        polygon = Polygon(room.polygon)
        rooms[room.storey_id].append(polygon)
        if is_wet_room(room.name, rules):
            wet[room.storey_id].append(polygon)
    footprints: dict[str, Polygon] = {}
    for storey_id in {w.storey_id for w in spec.walls}:
        parts = [*rooms[storey_id], *(_footprint(w) for w in spec.walls if w.storey_id == storey_id)]
        merged = unary_union([p.buffer(0) for p in parts])
        footprints[storey_id] = merged if isinstance(merged, Polygon) else merged.convex_hull
    storeys_with_walls = {w.storey_id for w in spec.walls}
    top = max((s.elevation_m for s in spec.spatial.storeys if s.id in storeys_with_walls), default=0.0)
    roof = {s.storey_id for s in spec.slabs if s.predefined_type == "ROOF"}
    roof |= {s.id for s in spec.spatial.storeys if s.id in storeys_with_walls and s.elevation_m >= top}
    props: dict[str, dict[str, object]] = defaultdict(dict)
    for pset in spec.property_sets:
        if pset.name == "Pset_WallCommon":
            props[pset.global_id].update(pset.properties)
    return _Context(
        rooms=rooms,
        wet_rooms=wet,
        footprints=footprints,
        roof_storeys=roof,
        layers={m.global_id: [(layer.name, layer.thickness_m) for layer in m.layers] for m in spec.material_sets},
        props=props,
        elevations={s.id: s.elevation_m for s in spec.spatial.storeys},
    )


def _opening_extent(run: _Run, opening: SpecOpening, wall: SpecWall, height: float) -> tuple[float, float, float]:
    """(area, sill, head) of an opening; the rule-table default stands in where the source has none."""
    fallback = run.rules.dxf_defaults.door if opening.kind.upper() == "DOOR" else run.rules.dxf_defaults.window
    sill, head = opening.sill_m, opening.head_m
    if sill is None or head is None:
        sill = fallback.sill_m if sill is None else sill
        head = fallback.head_m if head is None else head
        run.default(f"{opening.kind.lower()} sill/head not in the source; using {sill}/{head} m", opening.id)
    tolerance = run.rules.thresholds.geometry_tolerance_m
    if opening.width_m <= 0 or head <= sill or sill < -tolerance:
        run.fail("QTO-OPENING", f"invalid size: width {opening.width_m} m, sill {sill} m, head {head} m", opening.id)
    elif opening.width_m > wall.length_m + tolerance or head > height + tolerance:
        message = f"{opening.width_m} x {head} m exceeds host wall {wall.id} ({wall.length_m} x {height} m)"
        run.fail("QTO-OPENING", message, opening.id)
    return opening.width_m * max(head - sill, 0.0), sill, head


def _element(
    element_id: str,
    global_id: str | None,
    kind: ElementKind,
    storey_id: str,
    classification: Classification,
    geometry: tuple[float, float, float, float, float],
    layers: list[QtoLayer],
    take: Takeoff,
    checks: list[QtoCheck] | None = None,
    roof: tuple[float, float] | None = None,
) -> ElementQto:
    thickness, gross, deducted, net, volume = geometry
    return ElementQto(
        element_id=element_id,
        global_id=global_id,
        kind=kind,
        storey_id=storey_id,
        classification=classification.label,
        classification_rule_id=classification.rule_id,
        classification_basis=classification.basis,
        thickness_m=thickness,
        gross_area_sqm=round(gross, 4),
        deducted_area_sqm=round(deducted, 4),
        net_area_sqm=round(net, 4),
        volume_m3=round(volume, 4),
        slope_deg=None if roof is None else roof[0],
        true_area_sqm=None if roof is None else round(roof[1], 4),
        layers=layers,
        items=take.items,
        checks=checks or [],
    )


def _wall(run: _Run, wall: SpecWall, openings: list[SpecOpening], ctx: _Context) -> ElementQto | None:
    rules = run.rules
    limits = rules.thresholds
    before = len(run.failures)
    height = wall.height_m
    if height is None:
        height = rules.dxf_defaults.storey_height_m
        run.default(f"wall height not in the source; using {height} m", wall.id)
    for label, value in (("length", wall.length_m), ("thickness", wall.thickness_m), ("height", height)):
        if not math.isfinite(value) or value <= limits.min_dimension_m:
            run.fail("QTO-WALL-DIMENSION", f"{label} {value} m is not a positive length", wall.id)
    extents = [_opening_extent(run, o, wall, height) for o in openings]
    if len(run.failures) > before:
        return None
    gross = wall.length_m * height
    deducted = f.opening_deduction([area for area, _, _ in extents], limits.opening_no_deduction_sqm)
    if deducted > gross:
        run.fail("QTO-WALL-AREA", f"openings deduct {deducted:.3f} m2 from a {gross:.3f} m2 wall", wall.id)
        return None
    net = gross - deducted
    probe = limits.exterior_probe_offset_m
    sides = sides_inside(wall.start, wall.end, wall.thickness_m, probe, ctx.rooms[wall.storey_id])
    wet = sides_inside(wall.start, wall.end, wall.thickness_m, probe, ctx.wet_rooms[wall.storey_id])
    explicit = ctx.layers.get(wall.global_id or "", [])
    external = ctx.props.get(wall.global_id or "", {}).get("IsExternal")
    classification = classify_wall(
        WallFacts(
            height_m=height,
            thickness_m=wall.thickness_m,
            is_external=external if isinstance(external, bool) else None,
            layer_names=tuple(name for name, _ in explicit),
            sides_inside=sides,
            touches_wet_room=bool(wet[0] or wet[1]),
            storey_has_roof=wall.storey_id in ctx.roof_storeys,
        ),
        rules,
    )
    if classification.basis == "DEFAULT_CONST":
        run.default("wall touches no room and has no IsExternal property; treated as an interior partition", wall.id)
    assembly: WallAssembly = getattr(rules.wall_assemblies, classification.label)
    tile = rules.wet_wall.tile_height_m
    wet_openings = sum(
        opening.width_m * max(min(head, tile) - min(sill, tile), 0.0)
        for opening, (_, sill, head) in zip(openings, extents, strict=True)
    )
    inputs = WallInputs(wall.length_m, wall.thickness_m, height, net, explicit, wet_openings)
    layers, core, errors = wall_layers(inputs, assembly, rules)
    if errors:
        for message in errors:
            run.fail("QTO-WALL-LAYERS", message, wall.id)
        return None
    take = wall_items(inputs, assembly, core, rules)
    geometry = (wall.thickness_m, gross, deducted, net, net * wall.thickness_m)
    return _element(wall.id, wall.global_id, "wall", wall.storey_id, classification, geometry, layers, take)


def _slab_inputs(run: _Run, slab: SpecSlab) -> _Slab | None:
    polygon = Polygon(slab.polygon)
    limits = run.rules.thresholds
    if not polygon.is_valid or polygon.area <= 0:
        run.fail("QTO-SLAB-GEOMETRY", "slab outline is not a valid closed polygon", slab.id)
        return None
    if slab.thickness_m <= limits.min_dimension_m or not 0 <= slab.slope_deg < 90:
        run.fail("QTO-SLAB-GEOMETRY", f"thickness {slab.thickness_m} m / slope {slab.slope_deg} deg invalid", slab.id)
        return None
    if abs(polygon.area - slab.area_sqm) > AREA_TOLERANCE * polygon.area + 1e-3:
        run.fail("QTO-SLAB-AREA", f"area_sqm {slab.area_sqm} disagrees with its outline ({polygon.area:.4f})", slab.id)
        return None
    return _Slab(
        slab.id, slab.global_id, slab.storey_id, slab.predefined_type, slab.name, polygon, slab.area_sqm,
        slab.thickness_m, slab.slope_deg, False,
    )  # fmt: skip


def _derived_slabs(run: _Run, ctx: _Context) -> list[_Slab]:
    """DXF/DWG carry no slabs: one slab per storey and a roof over the top storey, from the storey footprint."""
    thickness = run.rules.dxf_defaults.slab_thickness_m
    walkable = sorted((s for s in run.spec.spatial.storeys if s.id in ctx.footprints), key=lambda s: s.elevation_m)
    derived: list[_Slab] = []
    for index, storey in enumerate(walkable):
        kinds = ["FLOOR", *(["ROOF"] if index == len(walkable) - 1 else [])]
        for kind in kinds:
            outline = ctx.footprints[storey.id]
            derived.append(
                _Slab(
                    f"derived_{kind.lower()}_{storey.id}",
                    None,
                    storey.id,
                    kind,
                    "",
                    outline,
                    outline.area,
                    thickness,
                    0.0,
                    True,
                )
            )
            run.default(f"{kind.lower()} slab derived from the plan footprint; thickness {thickness} m", storey.id)
    return derived


def _slab(run: _Run, slab: _Slab, ctx: _Context) -> ElementQto:
    rules = run.rules
    wet_area = (
        unary_union(ctx.wet_rooms[slab.storey_id]).intersection(slab.polygon).area
        if ctx.wet_rooms[slab.storey_id]
        else 0.0
    )
    kind, classification = classify_slab(
        SlabFacts(
            predefined_type=slab.predefined_type,
            name=slab.name,
            storey_elevation_m=ctx.elevations[slab.storey_id],
            slope_deg=slab.slope_deg,
            polygon=slab.polygon,
            building_footprint=ctx.footprints.get(slab.storey_id),
            wet_cover_ratio=wet_area / slab.polygon.area,
        ),
        rules,
    )
    table = rules.roof_assemblies if kind == "roof" else rules.slab_assemblies
    assembly: ConcreteAssembly = getattr(table, classification.label)
    area = slab.area_sqm
    true_area = f.roof_true_area(area, slab.slope_deg) if kind == "roof" else area
    run_m = 0.0
    if classification.label == "flat_rcc_terrace":
        run_m = mean_distance_to_boundary(slab.polygon, assembly.quadrature_steps or 1)
    take = slab_items(classification.label, assembly, slab.polygon, true_area, slab.thickness_m, rules, run_m)
    checks = span_checks(slab.polygon, slab.thickness_m, assembly, rules)
    layers = [QtoLayer(name=f"rcc_{assembly.mix}", thickness_m=slab.thickness_m, basis="MEASURED")]
    explicit = ctx.layers.get(slab.global_id or "")
    if explicit:
        layers = [QtoLayer(name=name, thickness_m=thickness, basis="EXPLICIT_IFC") for name, thickness in explicit]
    roof = (slab.slope_deg, true_area) if kind == "roof" else None
    geometry = (slab.thickness_m, area, 0.0, area, true_area * slab.thickness_m)
    return _element(
        slab.id,
        slab.global_id,
        "roof" if kind == "roof" else "slab",
        slab.storey_id,
        classification,
        geometry,
        layers,
        take,
        checks,
        roof,
    )


def _aggregate(elements: list[ElementQto], rules: RuleTable) -> list[AggregatedItem]:
    sums: dict[str, MaterialItem] = {}
    formulas: dict[str, set[str]] = defaultdict(set)
    owners: dict[str, set[str]] = defaultdict(set)
    for element in elements:
        for item in element.items:
            known = sums.get(item.item_id)
            sums[item.item_id] = (
                item if known is None else known.model_copy(update={"quantity": known.quantity + item.quantity})
            )
            formulas[item.item_id].add(item.formula_id)
            owners[item.item_id].add(element.element_id)
    result = [
        AggregatedItem(
            item_id=key,
            description=item.description,
            quantity=round(item.quantity, 4),
            unit=item.unit,
            formula_ids=sorted(formulas[key]),
            element_count=len(owners[key]),
        )
        for key, item in sorted(sums.items())
    ]
    cement = sums.get(CEMENT)
    if cement is not None:
        result.append(
            AggregatedItem(
                item_id=CEMENT_BAGS,
                description=f"Cement in {rules.masonry.cement_bag_kg:g} kg bags",
                quantity=round(cement.quantity / rules.masonry.cement_bag_kg, 4),
                unit="nos",
                formula_ids=["F-CEMENT-BAGS"],
                element_count=len(owners[CEMENT]),
            )
        )
    return result


def _totals(elements: list[ElementQto]) -> QtoTotals:
    def total(kind: str, attribute: str) -> float:
        return round(sum(getattr(e, attribute) or 0.0 for e in elements if e.kind == kind), 4)

    return QtoTotals(
        wall_net_area_sqm=total("wall", "net_area_sqm"),
        wall_volume_m3=total("wall", "volume_m3"),
        slab_net_area_sqm=total("slab", "net_area_sqm"),
        slab_volume_m3=total("slab", "volume_m3"),
        roof_true_area_sqm=total("roof", "true_area_sqm"),
        roof_volume_m3=total("roof", "volume_m3"),
    )


def _verify(run: _Run, elements: list[ElementQto]) -> None:
    for element in elements:
        if not 0 <= element.net_area_sqm <= element.gross_area_sqm + 1e-6:
            run.fail(
                "QTO-INVARIANT",
                f"net area {element.net_area_sqm} outside 0..gross {element.gross_area_sqm}",
                element.element_id,
            )
        for item in element.items:
            if item.quantity < 0 or not math.isfinite(item.quantity):
                run.fail(
                    "QTO-INVARIANT",
                    f"{item.item_id} quantity {item.quantity} {item.unit} is negative",
                    element.element_id,
                )


def _assumptions(defaults: list[Violation]) -> list[str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for item in defaults:
        grouped[item.message].append(item.location)
    return [f"{message}: {', '.join(sorted(places))}" for message, places in sorted(grouped.items())]


def compute_qto(spec: DrawingSpec, *, strict: bool = False) -> QtoSchedule:
    """Pure function of the spec and the rule table. Raises QuantityTakeoffError naming every offending element."""
    rules, ref = load_rules()
    run = _Run(spec, rules)
    if spec.units.needs_confirmation:
        run.fail("QTO-UNITS", "the drawing's length unit is unconfirmed; quantities would be unitless", "units")
    ctx = _context(spec)
    openings: dict[str, list[SpecOpening]] = defaultdict(list)
    for opening in spec.openings:
        if opening.host_wall_id is not None:
            openings[opening.host_wall_id].append(opening)
    elements = [e for w in spec.walls if (e := _wall(run, w, openings[w.id], ctx)) is not None]
    slabs = [s for raw in spec.slabs if (s := _slab_inputs(run, raw)) is not None]
    if not spec.slabs and spec.source.format != "IFC":
        slabs = _derived_slabs(run, ctx)
    elements += [_slab(run, s, ctx) for s in slabs]
    _verify(run, elements)
    if strict:
        run.failures += run.defaults
    if run.failures:
        raise QuantityTakeoffError(run.failures)
    counts = dict.fromkeys((*WALL_CLASSES, *SLAB_CLASSES, *ROOF_CLASSES), 0)
    for element in elements:
        counts[element.classification] += 1
    failed = [f"{e.element_id}: {c.detail}" for e in elements for c in e.checks if c.status == "FAIL"]
    return QtoSchedule(
        rule_table=ref,
        strict=strict,
        elements=elements,
        aggregated=_aggregate(elements, rules),
        class_counts=counts,
        totals=_totals(elements),
        assumptions=_assumptions(run.defaults),
        warnings=[f"span/depth check failed for {line}" for line in failed],
    )
