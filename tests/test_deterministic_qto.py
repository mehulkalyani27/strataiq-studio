import hashlib
import math
import shutil
from pathlib import Path

import ezdxf
import ifcopenshell
import ifcopenshell.api
import pytest
from shapely.geometry import Polygon

from strataiq_studio.errors import ConformanceError, QuantityTakeoffError
from strataiq_studio.ingestion.extract import SpecArtifacts, extract_drawing_spec
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.ingestion.sample_ifc import build_sample_building_ifc
from strataiq_studio.lineage.tracker import LineageGraphBuilder
from strataiq_studio.qto import formulas as f
from strataiq_studio.qto.classifiers import SlabFacts, WallFacts, classify_slab, classify_wall
from strataiq_studio.qto.engine import compute_qto
from strataiq_studio.qto.models import QtoSchedule
from strataiq_studio.qto.rules import RULES_PATH, load_rules

UNITS = {"m", "m2", "m3", "kg", "nos"}
RULES, REF = load_rules()


@pytest.fixture(scope="module")
def ifc(tmp_path_factory: pytest.TempPathFactory) -> SpecArtifacts:
    root = tmp_path_factory.mktemp("qto_ifc")
    return extract_drawing_spec(build_sample_building_ifc(root / "b.ifc"), root / "ws")


@pytest.fixture(scope="module")
def dxf(tmp_path_factory: pytest.TempPathFactory) -> SpecArtifacts:
    root = tmp_path_factory.mktemp("qto_dxf")
    return extract_drawing_spec(build_sample_floor_dxf(root / "f.dxf", variant="2bhk"), root / "ws")


def schedule(artifacts: SpecArtifacts) -> QtoSchedule:
    assert artifacts.spec.qto is not None
    return artifacts.spec.qto


def facts(**overrides: object) -> WallFacts:
    base = {
        "height_m": 3.0,
        "thickness_m": 0.2,
        "is_external": None,
        "layer_names": (),
        "sides_inside": (1, 1),
        "touches_wet_room": False,
        "storey_has_roof": False,
    }
    return WallFacts(**{**base, **overrides})  # type: ignore[arg-type]


def test_openings_above_the_threshold_are_deducted_in_full_and_small_ones_ignored(ifc: SpecArtifacts) -> None:
    assert f.opening_deduction([0.05, 0.1, 1.89, 1.44], 0.1) == pytest.approx(3.33)
    host_id = max(
        {o.host_wall_id for o in ifc.spec.openings}, key=lambda w: sum(o.host_wall_id == w for o in ifc.spec.openings)
    )
    wall = next(e for e in schedule(ifc).elements if e.element_id == host_id)
    hosted = [o for o in ifc.spec.openings if o.host_wall_id == host_id]
    expected = sum(o.width_m * ((o.head_m or 0) - (o.sill_m or 0)) for o in hosted)
    assert hosted and wall.deducted_area_sqm == pytest.approx(expected, abs=1e-3)
    assert wall.net_area_sqm == pytest.approx(wall.gross_area_sqm - wall.deducted_area_sqm, abs=1e-3)
    assert wall.volume_m3 == pytest.approx(wall.net_area_sqm * wall.thickness_m, abs=1e-3)


def test_masonry_and_mortar_follow_the_nominal_volume_formulas() -> None:
    units, mortar = f.masonry(1.0, RULES.masonry)
    assert units == pytest.approx(500)
    wet = 1.0 - 500 * 0.19 * 0.09 * 0.09
    assert mortar.wet_m3 == pytest.approx(wet)
    assert mortar.dry_m3 == pytest.approx(wet * 1.33)
    assert mortar.cement_kg == pytest.approx(wet * 1.33 / 7 * 1440)
    assert mortar.sand_m3 == pytest.approx(wet * 1.33 * 6 / 7)


def test_concrete_mix_and_minimum_steel() -> None:
    qty = f.concrete(1.0, "M25", RULES.concrete)
    assert qty.dry_m3 == pytest.approx(1.54)
    assert qty.cement_kg == pytest.approx(1.54 * 0.25 * 1440)
    assert qty.aggregate_m3 == pytest.approx(1.54 * 0.5)
    assert f.steel_kg(1.0, 100.0, RULES.concrete) == 100.0
    assert f.steel_kg(1.0, 1.0, RULES.concrete) == pytest.approx(0.0012 * 7850)


@pytest.mark.parametrize(
    ("label", "kwargs", "expected"),
    [
        ("parapet", {"height_m": 1.0, "storey_has_roof": True}, ("parapet", "W-PARAPET")),
        ("explicit external", {"is_external": True}, ("exterior_load_bearing", "W-EXT")),
        ("one-sided", {"sides_inside": (1, 0)}, ("exterior_load_bearing", "W-EXT")),
        ("board layer", {"layer_names": ("Gypsum board",)}, ("drywall_stud", "W-DRY")),
        ("thin", {"thickness_m": 0.1}, ("drywall_stud", "W-DRY")),
        ("wet", {"touches_wet_room": True}, ("wet_zone_wall", "W-WET")),
        ("interior", {}, ("interior_partition", "W-INT")),
    ],
)
def test_wall_decision_tree(label: str, kwargs: dict[str, object], expected: tuple[str, str]) -> None:
    result = classify_wall(facts(**kwargs), RULES)
    assert (result.label, result.rule_id) == expected, label


def test_exterior_wall_beside_a_wet_room_stays_exterior() -> None:
    assert classify_wall(facts(is_external=True, touches_wet_room=True), RULES).label == "exterior_load_bearing"


def test_wet_walls_are_found_from_bathroom_and_kitchen_adjacency(dxf: SpecArtifacts) -> None:
    qto = schedule(dxf)
    wet = [e for e in qto.elements if e.classification == "wet_zone_wall"]
    assert wet and all(e.classification_rule_id == "W-WET" for e in wet)
    names = {item.item_id for e in wet for item in e.items}
    assert {"waterproof_coat", "ceramic_tile"} <= names
    assert qto.class_counts["drywall_stud"] > 0 and qto.class_counts["exterior_load_bearing"] > 0


def slab_facts(**overrides: object) -> SlabFacts:
    base = {
        "predefined_type": "FLOOR",
        "name": "",
        "storey_elevation_m": 3.2,
        "slope_deg": 0.0,
        "polygon": Polygon([(0, 0), (4, 0), (4, 5), (0, 5)]),
        "building_footprint": Polygon([(0, 0), (4, 0), (4, 5), (0, 5)]),
        "wet_cover_ratio": 0.0,
    }
    return SlabFacts(**{**base, **overrides})


def test_slab_decision_tree() -> None:
    assert classify_slab(slab_facts(storey_elevation_m=0.0), RULES)[1].label == "grade_slab"
    assert classify_slab(slab_facts(), RULES)[1].label == "suspended_rcc_slab"
    assert classify_slab(slab_facts(wet_cover_ratio=0.95), RULES)[1].label == "wet_sunken_slab"
    balcony = Polygon([(4, 0), (6, 0), (6, 2), (4, 2)])
    assert classify_slab(slab_facts(polygon=balcony), RULES)[1].label == "balcony_cantilever_slab"
    assert classify_slab(slab_facts(predefined_type="ROOF"), RULES) == (
        "roof",
        classify_slab(slab_facts(predefined_type="ROOF"), RULES)[1],
    )


def test_span_depth_follows_is_456() -> None:
    beta = 1 / (0.225 + 0.00322 * 240 - 0.625 * math.log10(0.3))
    one = RULES.slab_assemblies.suspended_rcc_slab
    two_way = f.span_depth(4.0, 5.0, 0.15, one, RULES.slab_design)
    assert two_way.ratio == 40 and two_way.modification == pytest.approx(beta)
    assert two_way.required_depth_m == pytest.approx(4.0 / (40 * beta))
    assert two_way.provided_depth_m == pytest.approx(0.15 - 0.02 - 0.005)
    assert f.span_depth(3.0, 7.0, 0.2, one, RULES.slab_design).ratio == 26
    cantilever = f.span_depth(1.5, 4.0, 0.2, RULES.slab_assemblies.balcony_cantilever_slab, RULES.slab_design)
    assert cantilever.ratio == 7 and cantilever.required_depth_m == pytest.approx(1.5 / (7 * beta))
    assert not f.span_depth(8.0, 8.0, 0.2, one, RULES.slab_design).passes


def test_flat_and_pitched_roofs_differ_by_one_over_cosine() -> None:
    assert f.roof_true_area(100.0, 0.0) == 100.0
    assert f.roof_true_area(100.0, 30.0) == pytest.approx(100 / math.cos(math.radians(30)))
    roof = slab_facts(predefined_type="ROOF")
    assert classify_slab(roof, RULES)[1].label == "flat_rcc_terrace"
    assert classify_slab(slab_facts(predefined_type="ROOF", slope_deg=5.0), RULES)[1].label == "flat_rcc_terrace"
    assert classify_slab(slab_facts(predefined_type="ROOF", slope_deg=5.1), RULES)[1].label == "pitched_sloped_roof"


def test_a_pitched_roof_is_taken_off_on_its_true_area(ifc: SpecArtifacts) -> None:
    spec = ifc.spec
    slabs = [s.model_copy(update={"slope_deg": 30.0}) if s.predefined_type == "ROOF" else s for s in spec.slabs]
    qto = compute_qto(spec.model_copy(update={"slabs": slabs}))
    roof = next(e for e in qto.elements if e.kind == "roof")
    assert roof.classification == "pitched_sloped_roof" and roof.classification_rule_id == "R-PITCH"
    plan = next(s.area_sqm for s in slabs if s.predefined_type == "ROOF")
    assert roof.true_area_sqm == pytest.approx(plan / math.cos(math.radians(30)), abs=1e-3)
    covering = next(i for i in roof.items if i.item_id == "roof_covering")
    assert covering.quantity == pytest.approx((roof.true_area_sqm or 0.0) * 1.1, abs=1e-3)
    assert qto.totals.roof_true_area_sqm == pytest.approx(roof.true_area_sqm, abs=1e-3)


def test_ifc_roof_slope_is_measured_from_the_mesh(ifc: SpecArtifacts) -> None:
    assert [s.slope_deg for s in ifc.spec.slabs] == [0.0, 0.0, 0.0]
    assert schedule(ifc).class_counts["flat_rcc_terrace"] == 1
    assert schedule(ifc).class_counts["grade_slab"] == 1


def add_layers(source: Path, target: Path, layers: list[tuple[str, float]]) -> None:
    model = ifcopenshell.open(str(source))
    layer_set = ifcopenshell.api.run("material.add_material_set", model, name="Wall", set_type="IfcMaterialLayerSet")
    for name, thickness in layers:
        material = ifcopenshell.api.run("material.add_material", model, name=name)
        layer = ifcopenshell.api.run("material.add_layer", model, layer_set=layer_set, material=material)
        ifcopenshell.api.run("material.edit_layer", model, layer=layer, attributes={"LayerThickness": thickness})
    wall = next(w for w in model.by_type("IfcWall") if w.Name.startswith("Exterior"))
    ifcopenshell.api.run(
        "material.assign_material", model, products=[wall], type="IfcMaterialLayerSet", material=layer_set
    )
    model.write(str(target))


def test_material_layer_sets_are_extracted_and_drive_the_core_thickness(tmp_path: Path) -> None:
    source = build_sample_building_ifc(tmp_path / "plain.ifc")
    layered = tmp_path / "layered.ifc"
    add_layers(source, layered, [("Cement plaster", 20.0), ("Brick", 160.0), ("Cement plaster", 20.0)])
    result = extract_drawing_spec(layered, tmp_path / "ws")
    [material_set] = result.spec.material_sets
    assert [(layer.name, layer.thickness_m) for layer in material_set.layers] == [
        ("Cement plaster", 0.02), ("Brick", 0.16), ("Cement plaster", 0.02)
    ]  # fmt: skip
    element = next(e for e in schedule(result).elements if e.global_id == material_set.global_id)
    assert {layer.basis for layer in element.layers} == {"EXPLICIT_IFC"}
    bricks = next(i for i in element.items if i.item_id == "brick_units")
    assert bricks.quantity == pytest.approx(element.net_area_sqm * 0.16 / 0.002, rel=1e-3)


def test_a_layer_set_that_does_not_add_up_to_the_wall_fails_loudly(tmp_path: Path) -> None:
    source = build_sample_building_ifc(tmp_path / "plain.ifc")
    broken = tmp_path / "broken.ifc"
    add_layers(source, broken, [("Brick", 150.0)])
    with pytest.raises(QuantityTakeoffError) as caught:
        extract_drawing_spec(broken, tmp_path / "ws")
    assert "QTO-WALL-LAYERS" in str(caught.value) and "wall_" in str(caught.value)


def test_every_source_format_ends_with_a_conserved_schedule(ifc: SpecArtifacts, dxf: SpecArtifacts) -> None:
    for artifacts in (ifc, dxf):
        qto = schedule(artifacts)
        assert qto.elements and qto.aggregated
        for element in qto.elements:
            assert 0 <= element.net_area_sqm <= element.gross_area_sqm + 1e-6
            assert element.volume_m3 >= 0
            assert {i.unit for i in element.items} <= UNITS
            assert all(i.quantity >= 0 and i.formula_id and i.rule_id for i in element.items)
        assert {a.unit for a in qto.aggregated} <= UNITS
        assert qto.rule_table.sha256 == hashlib.sha256(RULES_PATH.read_bytes()).hexdigest()
        assert (
            artifacts.markdown_path.read_text().count("## 20. Deterministic Material & Construction Quantity Schedule")
            == 1
        )
        assert (artifacts.floorplan_path.parent / "qto.json").is_file()


def test_the_dwg_path_reaches_the_same_schedule_as_its_dxf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drawing = build_sample_floor_dxf(tmp_path / "f.dxf", variant="2bhk")
    fake = tmp_path / "f.dwg"
    fake.write_bytes(b"AC1032" + b"\0" * 64)

    def convert(_source: Path, destination: Path) -> Path:
        destination.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(drawing, destination / "f.dxf"))

    monkeypatch.setattr("strataiq_studio.ingestion.extract.convert_dwg_to_dxf", convert)
    via_dwg = schedule(extract_drawing_spec(fake, tmp_path / "w1"))
    direct = schedule(extract_drawing_spec(drawing, tmp_path / "w2"))
    assert via_dwg.model_dump() == direct.model_dump()


def test_the_schedule_is_a_pure_function_of_the_spec(ifc: SpecArtifacts) -> None:
    again = compute_qto(ifc.spec.model_copy(update={"qto": None}))
    assert again.model_dump() == schedule(ifc).model_dump()


def test_strict_mode_refuses_every_default(dxf: SpecArtifacts) -> None:
    spec = dxf.spec.model_copy(update={"qto": None})
    assert schedule(dxf).assumptions
    with pytest.raises(QuantityTakeoffError) as caught:
        compute_qto(spec, strict=True)
    assert "QTO-DEFAULT" in str(caught.value) and "wall_01" in str(caught.value)


def test_unconfirmed_units_and_bad_geometry_name_the_offending_elements(ifc: SpecArtifacts) -> None:
    spec = ifc.spec.model_copy(update={"qto": None})
    with pytest.raises(QuantityTakeoffError, match="QTO-UNITS"):
        compute_qto(spec.model_copy(update={"units": spec.units.model_copy(update={"needs_confirmation": True})}))
    walls = [spec.walls[0].model_copy(update={"thickness_m": 0.0}), *spec.walls[1:]]
    with pytest.raises(QuantityTakeoffError) as caught:
        compute_qto(spec.model_copy(update={"walls": walls}))
    assert f"QTO-WALL-DIMENSION] thickness 0.0 m is not a positive length ({walls[0].id})" in str(caught.value)
    oversize = spec.openings[0].model_copy(update={"width_m": 99.0})
    with pytest.raises(QuantityTakeoffError) as caught:
        compute_qto(spec.model_copy(update={"openings": [oversize, *spec.openings[1:]]}))
    assert oversize.id in str(caught.value) and "QTO-OPENING" in str(caught.value)
    slab = spec.slabs[0].model_copy(update={"thickness_m": -1.0})
    with pytest.raises(QuantityTakeoffError, match=spec.slabs[0].id):
        compute_qto(spec.model_copy(update={"slabs": [slab, *spec.slabs[1:]]}))


def test_unitless_unclosed_and_malformed_inputs_never_reach_a_schedule(tmp_path: Path) -> None:
    unitless = tmp_path / "unitless.dxf"
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 0
    document.modelspace().add_line((0, 0), (5, 0), dxfattribs={"layer": "A-WALL"})
    document.saveas(str(unitless))
    with pytest.raises(ConformanceError, match="DXF-UNITS"):
        extract_drawing_spec(unitless, tmp_path / "w1")
    unclosed = tmp_path / "unclosed.dxf"
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 6
    for start, end in (((0, 0), (5, 0)), ((5, 0), (5, 4)), ((5, 4), (0, 4))):
        document.modelspace().add_line(start, end, dxfattribs={"layer": "A-WALL"})
    document.saveas(str(unclosed))
    with pytest.raises(Exception, match="enclosed rooms"):
        extract_drawing_spec(unclosed, tmp_path / "w2")
    garbage = tmp_path / "garbage.ifc"
    garbage.write_text("ISO-10303-21; not a model")
    with pytest.raises(Exception, match="ISO 10303-21"):
        extract_drawing_spec(garbage, tmp_path / "w3")


def test_the_rule_table_version_and_hash_are_recorded_in_the_lineage(ifc: SpecArtifacts) -> None:
    builder = LineageGraphBuilder("job", "tenant", "project")
    builder.set_inputs("a", "b", "c")
    table = schedule(ifc).rule_table
    builder.set_quantity_takeoff(table.id, table.version, table.sha256)
    inputs = builder.build("patch")["inputs"]
    assert inputs["qto_rule_table_id"] == "qto-in-v1"
    assert inputs["qto_rule_table_sha256"] == REF.sha256 and inputs["qto_rule_table_version"] == REF.version
