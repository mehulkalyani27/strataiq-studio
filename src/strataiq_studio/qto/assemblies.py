import math
from dataclasses import dataclass

from shapely.geometry import Polygon

from strataiq_studio.qto import formulas as f
from strataiq_studio.qto.classifiers import has_keyword
from strataiq_studio.qto.geometry import rectangle_sides
from strataiq_studio.qto.models import Basis, MaterialItem, QtoCheck, QtoLayer, Unit
from strataiq_studio.qto.rules import ConcreteAssembly, RuleTable, WallAssembly

CEMENT, SAND, AGGREGATE, STEEL, FORMWORK = "cement_opc", "sand_fine", "coarse_aggregate", "rebar_steel", "formwork"
DESCRIPTIONS = {
    CEMENT: "Ordinary Portland cement",
    SAND: "Fine aggregate (sand)",
    AGGREGATE: "Coarse aggregate",
    STEEL: "Reinforcement steel (Fe 500 class)",
    FORMWORK: "Formwork / shuttering",
    "brick_units": "Modular bricks",
    "plaster_area": "Cement plaster finish",
    "gypsum_board": "Gypsum board",
    "stud_channel": "Steel stud channels",
    "track_channel": "Floor and ceiling track channels",
    "waterproof_coat": "Waterproofing coat",
    "ceramic_tile": "Ceramic wall tile",
    "pcc_bed": "Plain cement concrete bed",
    "hardcore": "Hardcore / sand fill",
    "dpc_sheet": "Damp-proof membrane",
    "sunk_fill": "Brickbat coba fill (sunken slab)",
    "waterproof_membrane": "Waterproofing membrane",
    "screed": "Sloping cement screed",
    "roof_covering": "Roof covering",
}
UNITS: dict[str, Unit] = {
    CEMENT: "kg",
    SAND: "m3",
    AGGREGATE: "m3",
    STEEL: "kg",
    FORMWORK: "m2",
    "brick_units": "nos",
    "plaster_area": "m2",
    "gypsum_board": "m2",
    "stud_channel": "m",
    "track_channel": "m",
    "waterproof_coat": "m2",
    "ceramic_tile": "m2",
    "pcc_bed": "m3",
    "hardcore": "m3",
    "dpc_sheet": "m2",
    "sunk_fill": "m3",
    "waterproof_membrane": "m2",
    "screed": "m3",
    "roof_covering": "m2",
}


@dataclass
class Takeoff:
    rule_id: str
    items: list[MaterialItem]

    def add(self, item_id: str, quantity: float, formula_id: str) -> None:
        unit: Unit
        if item_id.startswith("concrete_"):
            unit, description = "m3", f"Concrete {item_id.removeprefix('concrete_')}"
        else:
            unit, description = UNITS[item_id], DESCRIPTIONS[item_id]
        self.items.append(
            MaterialItem(
                item_id=item_id,
                description=description,
                quantity=round(quantity, 4),
                unit=unit,
                formula_id=formula_id,
                rule_id=self.rule_id,
            )
        )

    def mortar(self, qty: f.MortarQty, formula_id: str) -> None:
        self.add(CEMENT, qty.cement_kg, formula_id)
        self.add(SAND, qty.sand_m3, formula_id)

    def concrete(self, mix: str, volume_m3: float, rules: RuleTable) -> None:
        qty = f.concrete(volume_m3, mix, rules.concrete)
        self.add(f"concrete_{mix}", volume_m3, f.F_CONCRETE)
        self.add(CEMENT, qty.cement_kg, f.F_CONCRETE)
        self.add(SAND, qty.sand_m3, f.F_CONCRETE)
        self.add(AGGREGATE, qty.aggregate_m3, f.F_CONCRETE)


@dataclass(frozen=True)
class WallInputs:
    length_m: float
    thickness_m: float
    height_m: float
    net_area_sqm: float
    explicit_layers: list[tuple[str, float]]
    wet_face_opening_sqm: float


def wall_layers(
    inputs: WallInputs, assembly: WallAssembly, rules: RuleTable
) -> tuple[list[QtoLayer], float, list[str]]:
    """(layers, core thickness, errors). Explicit IfcMaterialLayerSet wins; else finishes come from the rule table."""
    tolerance = rules.thresholds.layer_thickness_tolerance_m
    if inputs.explicit_layers:
        total = sum(t for _, t in inputs.explicit_layers)
        if abs(total - inputs.thickness_m) > tolerance:
            return [], 0.0, [f"layer set totals {total:.4f} m but the wall is {inputs.thickness_m:.4f} m thick"]
        keywords = rules.layer_keywords
        finish = sum(t for n, t in inputs.explicit_layers if has_keyword([n], keywords.finish + keywords.board))
        layers = [QtoLayer(name=n, thickness_m=t, basis="EXPLICIT_IFC") for n, t in inputs.explicit_layers]
        core = inputs.thickness_m - finish
    else:
        basis: Basis = "RULE"
        thicknesses = {
            "plaster_internal": rules.plaster.internal_thickness_m,
            "plaster_external": rules.plaster.external_thickness_m,
        }
        finishes: list[tuple[str, float]] = [(face.finish, thicknesses[face.finish]) for face in assembly.faces]
        if assembly.core == "gypsum_stud":
            board = rules.drywall.board_thickness_m * rules.drywall.boards_per_face
            finishes = [("gypsum_board", board), ("gypsum_board", board)]
        layers = [QtoLayer(name=name, thickness_m=t, basis=basis) for name, t in finishes]
        core = inputs.thickness_m - sum(t for _, t in finishes)
        layers.insert(1 if layers else 0, QtoLayer(name=assembly.core, thickness_m=round(core, 4), basis="MEASURED"))
    if core <= rules.thresholds.min_dimension_m:
        return [], 0.0, [f"finish layers leave a core of {core:.4f} m in a {inputs.thickness_m:.4f} m wall"]
    return layers, core, []


def wall_items(inputs: WallInputs, assembly: WallAssembly, core: float, rules: RuleTable) -> Takeoff:
    take = Takeoff(assembly.rule, [])
    masonry = rules.masonry
    if assembly.core == "gypsum_stud":
        drywall = rules.drywall
        take.add("gypsum_board", inputs.net_area_sqm * 2 * drywall.boards_per_face, f.F_DRYWALL)
        studs = math.ceil(inputs.length_m / drywall.stud_spacing_m) + 1
        take.add("stud_channel", studs * inputs.height_m, f.F_DRYWALL)
        take.add("track_channel", drywall.track_rows * inputs.length_m, f.F_DRYWALL)
        return take
    volume = inputs.net_area_sqm * core
    units, mortar = f.masonry(volume, masonry)
    take.add("brick_units", units, f.F_MASONRY)
    take.mortar(mortar, f.F_MORTAR)
    plaster = rules.plaster
    for face in assembly.faces:
        thickness = plaster.external_thickness_m if face.finish == "plaster_external" else plaster.internal_thickness_m
        take.add("plaster_area", inputs.net_area_sqm, f.F_PLASTER)
        take.mortar(
            f.plaster(inputs.net_area_sqm, thickness, plaster, masonry.cement_density_kg_m3, masonry.cement_bag_kg),
            f.F_PLASTER,
        )
    if assembly.wet_face:
        wet = rules.wet_wall
        take.add("waterproof_coat", inputs.length_m * wet.waterproof_height_m, f.F_WET_FINISH)
        take.add(
            "ceramic_tile", max(inputs.length_m * wet.tile_height_m - inputs.wet_face_opening_sqm, 0.0), f.F_WET_FINISH
        )
    if assembly.coping_depth_m and assembly.coping_mix:
        take.concrete(assembly.coping_mix, inputs.length_m * inputs.thickness_m * assembly.coping_depth_m, rules)
    return take


def slab_items(
    classification: str,
    assembly: ConcreteAssembly,
    polygon: Polygon,
    area_sqm: float,
    thickness_m: float,
    rules: RuleTable,
    mean_run_m: float = 0.0,
) -> Takeoff:
    """Concrete, reinforcement, formwork and class-specific layers; `area_sqm` is the (true) surface area."""
    take = Takeoff(assembly.rule, [])
    volume = area_sqm * thickness_m
    take.concrete(assembly.mix, volume, rules)
    take.add(STEEL, f.steel_kg(volume, assembly.steel_kg_m3, rules.concrete), f.F_STEEL)
    perimeter = polygon.length
    take.add(FORMWORK, area_sqm + perimeter * thickness_m, f.F_FORMWORK)
    if classification == "grade_slab":
        take.add("pcc_bed", area_sqm * (assembly.bed_thickness_m or 0.0), f.F_CONCRETE)
        take.add("hardcore", area_sqm * (assembly.hardcore_thickness_m or 0.0), f.F_CONCRETE)
        take.add("dpc_sheet", area_sqm, f.F_WET_FINISH)
    elif classification == "wet_sunken_slab":
        sunk = assembly.sunk_depth_m or 0.0
        take.add("waterproof_membrane", area_sqm + perimeter * sunk, f.F_WET_FINISH)
        take.add("sunk_fill", area_sqm * sunk, f.F_CONCRETE)
    elif classification == "flat_rcc_terrace":
        upstand = assembly.upstand_height_m or 0.0
        take.add("waterproof_membrane", area_sqm + perimeter * upstand, f.F_WET_FINISH)
        take.add(
            "screed",
            f.screed_volume(area_sqm, mean_run_m, assembly.screed_min_thickness_m or 0.0, assembly.screed_slope or 0.0),
            f.F_SCREED,
        )
    elif classification == "pitched_sloped_roof":
        take.add("roof_covering", area_sqm * (assembly.covering_overlap_factor or 1.0), f.F_ROOF_TRUE_AREA)
    return take


def span_checks(polygon: Polygon, thickness_m: float, assembly: ConcreteAssembly, rules: RuleTable) -> list[QtoCheck]:
    short, long = rectangle_sides(polygon)
    if short <= rules.thresholds.min_dimension_m:
        return [QtoCheck(check_id=f.F_SPAN_DEPTH, status="FAIL", detail="slab has no measurable span")]
    result = f.span_depth(short, long, thickness_m, assembly, rules.slab_design)
    detail = (
        f"span {result.span_m:.3f} m, L/d {result.ratio:g} x {result.modification:.3f}: "
        f"d_required {result.required_depth_m:.4f} m, d_provided {result.provided_depth_m:.4f} m"
    )
    return [QtoCheck(check_id=f.F_SPAN_DEPTH, status="PASS" if result.passes else "FAIL", detail=detail)]
