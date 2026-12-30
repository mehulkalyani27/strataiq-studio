from pathlib import Path

import ezdxf
import ifcopenshell
import ifcopenshell.api
import pytest

from strataiq_studio.conformance import check_conformance
from strataiq_studio.conformance.cad import check_dxf, layer_profile, match_dxf
from strataiq_studio.conformance.ifc import check_ifc
from strataiq_studio.errors import ConformanceError, Violation
from strataiq_studio.ingestion.dxf_parser import parse_dxf
from strataiq_studio.ingestion.extract import extract_drawing_spec
from strataiq_studio.ingestion.parsed import ParsedDrawing
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.ingestion.sample_ifc import build_sample_building_ifc
from strataiq_studio.ingestion.source_format import SourceFormat


def rules(violations: list[Violation]) -> set[str]:
    return {v.rule for v in violations}


def test_the_sample_ifc_meets_the_profile(tmp_path: Path) -> None:
    assert check_ifc(build_sample_building_ifc(tmp_path / "b.ifc")) == []
    check_conformance(SourceFormat.IFC, tmp_path / "b.ifc")


@pytest.mark.parametrize("schema", ["IFC2X3", "IFC4X3_ADD2"])
def test_only_ifc4_is_accepted(tmp_path: Path, schema: str) -> None:
    violations = check_ifc(build_sample_building_ifc(tmp_path / "b.ifc", schema=schema))
    assert rules(violations) == {"IFC-SCHEMA"} and "requires IFC4" in violations[0].message


def test_a_model_without_walls_or_spaces_names_what_is_missing(tmp_path: Path) -> None:
    messages = [v.message for v in check_ifc(build_sample_building_ifc(tmp_path / "b.ifc", storeys=0))]
    assert {"Model contains walls: the model has none", "Model contains spaces: the model has none"} <= set(messages)


def test_a_wall_outside_any_storey_is_reported_with_its_identity(tmp_path: Path) -> None:
    path = build_sample_building_ifc(tmp_path / "b.ifc")
    model = ifcopenshell.open(str(path))
    wall = model.by_type("IfcWall")[0]
    ifcopenshell.api.run("spatial.unassign_container", model, products=[wall])
    model.write(str(path))
    violations = check_ifc(path)
    assert rules(violations) == {"IFC-IDS"}
    assert violations[0].message == "Walls belong to a storey" and wall.GlobalId in violations[0].location


def test_a_wall_without_geometry_is_reported(tmp_path: Path) -> None:
    path = build_sample_building_ifc(tmp_path / "b.ifc")
    model = ifcopenshell.open(str(path))
    wall = model.by_type("IfcWall")[0]
    for representation in list(wall.Representation.Representations):
        ifcopenshell.api.run("geometry.unassign_representation", model, product=wall, representation=representation)
        ifcopenshell.api.run("geometry.remove_representation", model, representation=representation)
    model.write(str(path))
    assert rules(check_ifc(path)) == {"IFC-REPRESENTATION"}


def test_the_sample_dxf_meets_the_profile(tmp_path: Path) -> None:
    assert check_dxf(build_sample_floor_dxf(tmp_path / "t.dxf")) == []


def test_non_standard_layer_names_are_rejected_with_the_layer_and_count(tmp_path: Path) -> None:
    violations = check_dxf(build_sample_floor_dxf(tmp_path / "t.dxf", scrambled_layers=True))
    assert {"DXF-LAYER-NAME", "DXF-REQUIRED-LAYER"} <= rules(violations)
    assert any("layer 'L1'" in v.message for v in violations)


def test_a_unitless_drawing_is_rejected(tmp_path: Path) -> None:
    assert "DXF-UNITS" in rules(check_dxf(build_sample_floor_dxf(tmp_path / "t.dxf", insunits=False)))


def test_text_on_the_wall_layer_is_rejected(tmp_path: Path) -> None:
    path = build_sample_floor_dxf(tmp_path / "t.dxf")
    document = ezdxf.readfile(str(path))
    document.modelspace().add_text("oops", dxfattribs={"layer": "A-WALL", "height": 0.2})
    document.saveas(str(path))
    violations = check_dxf(path)
    assert rules(violations) == {"DXF-ENTITY-TYPE"} and "TEXT" in violations[0].message


def test_the_failure_lists_every_violation_under_the_profile_name(tmp_path: Path) -> None:
    path = build_sample_floor_dxf(tmp_path / "t.dxf", scrambled_layers=True, insunits=False)
    with pytest.raises(ConformanceError) as raised:
        check_conformance(SourceFormat.DXF, path)
    assert raised.value.profile.startswith("ncs-v1 (closest of") and raised.value.code == "CONFORMANCE_FAILED"
    assert "iso13567-v1" in raised.value.profile
    assert "[DXF-UNITS]" in str(raised.value) and "[DXF-LAYER-NAME]" in str(raised.value)


def _parse_both(path: Path) -> tuple[ParsedDrawing, ParsedDrawing]:
    return parse_dxf(path), parse_dxf(path, layer_role=layer_profile("ncs-v1").role_of)


def _shape(parsed: ParsedDrawing) -> tuple[int, int, int]:
    level = parsed.plan.levels[0]
    return len(level.walls), len(level.openings), len(level.rooms)


def test_layer_roles_give_the_same_plan_as_geometry_for_a_clean_drawing(tmp_path: Path) -> None:
    guessed, by_role = _parse_both(build_sample_floor_dxf(tmp_path / "t.dxf", variant="2bhk"))
    assert _shape(by_role) == _shape(guessed)
    assert any("by layer role" in note for note in by_role.notes)
    assert not any("by layer role" in note for note in guessed.notes)


def test_geometry_on_layers_with_no_building_role_is_ignored_by_role_parsing(tmp_path: Path) -> None:
    path = build_sample_floor_dxf(tmp_path / "t.dxf", variant="2bhk")
    document = ezdxf.readfile(str(path))
    for offset in (0.0, 0.2):
        document.modelspace().add_line((1.0, 1.0 + offset), (3.0, 1.0 + offset), dxfattribs={"layer": "A-FURN"})
        document.modelspace().add_line((1.0 + offset, 1.0), (1.0 + offset, 3.0), dxfattribs={"layer": "A-FURN"})
    document.saveas(str(path))
    clean_shape = _shape(parse_dxf(build_sample_floor_dxf(tmp_path / "c.dxf", variant="2bhk")))
    guessed, by_role = _parse_both(path)
    assert _shape(by_role) == clean_shape
    assert _shape(guessed) != clean_shape


def test_extraction_reads_the_sample_through_roles_end_to_end(tmp_path: Path) -> None:
    artifacts = extract_drawing_spec(build_sample_floor_dxf(tmp_path / "t.dxf", variant="2bhk"), tmp_path / "ws")
    assert any("by layer role" in note for note in artifacts.parsed.notes)


def test_a_drawing_is_matched_to_the_layer_standard_it_follows(tmp_path: Path) -> None:
    assert match_dxf(build_sample_floor_dxf(tmp_path / "n.dxf"))[0].id == "ncs-v1"
    iso = build_sample_floor_dxf(tmp_path / "i.dxf", iso13567_layers=True)
    profile, violations = match_dxf(iso)
    assert (profile.id, violations) == ("iso13567-v1", [])
    assert check_conformance(SourceFormat.DXF, iso) == "iso13567-v1"
    assert check_conformance(SourceFormat.DXF, tmp_path / "n.dxf") == "ncs-v1"


@pytest.mark.parametrize(
    ("layer", "role"),
    [
        ("A-251025E-", "wall"),
        ("A-251040E-", "wall"),
        ("A-253025E-", "door"),
        ("A-253097E-", "window"),
        ("A-251025E-N", "wall"),
        ("A-------T-", "annotation"),
        ("A-251025A-", "annotation"),
        ("A-259999E-", None),
    ],
)
def test_iso_13567_layer_names_map_to_roles(layer: str, role: str | None) -> None:
    iso = layer_profile("iso13567-v1")
    assert iso.layer_pattern.fullmatch(layer)
    assert iso.role_of(layer) == role


@pytest.mark.parametrize(
    "layer", ["A-WALL", "0", "A-25102E-", "A-______E-", "A-251025X-", "a-251025E-", "A-251025E-Z", "-251025E-"]
)
def test_names_that_break_the_iso_13567_field_structure_are_not_layers_of_that_standard(layer: str) -> None:
    iso = layer_profile("iso13567-v1")
    assert not iso.layer_pattern.fullmatch(layer) and iso.role_of(layer) is None


def test_iso_13567_drawings_are_read_through_their_roles_like_ncs_ones(tmp_path: Path) -> None:
    ncs = parse_dxf(
        build_sample_floor_dxf(tmp_path / "n.dxf", variant="2bhk"), layer_role=layer_profile("ncs-v1").role_of
    )
    iso_path = build_sample_floor_dxf(tmp_path / "i.dxf", variant="2bhk", iso13567_layers=True)
    iso = parse_dxf(iso_path, layer_role=layer_profile("iso13567-v1").role_of)
    assert _shape(iso) == _shape(ncs)
    artifacts = extract_drawing_spec(iso_path, tmp_path / "ws")
    assert any("by layer role" in note for note in artifacts.parsed.notes)
    assert _shape(artifacts.parsed) == _shape(ncs)


def test_a_drawing_mixing_two_layer_standards_fails_naming_the_closest_one(tmp_path: Path) -> None:
    path = build_sample_floor_dxf(tmp_path / "t.dxf", iso13567_layers=True)
    document = ezdxf.readfile(str(path))
    document.modelspace().add_line((0, 0), (1, 0), dxfattribs={"layer": "A-WALL"})
    document.saveas(str(path))
    with pytest.raises(ConformanceError) as raised:
        check_conformance(SourceFormat.DXF, path)
    assert raised.value.profile.startswith("iso13567-v1 (closest of")
    assert [v.rule for v in raised.value.violations] == ["DXF-LAYER-NAME"]
    assert (
        "layer 'A-WALL'" in raised.value.violations[0].message and "iso13567-v1" in raised.value.violations[0].message
    )


def test_a_missing_wall_layer_names_the_standard_and_an_example(tmp_path: Path) -> None:
    path = build_sample_floor_dxf(tmp_path / "t.dxf", iso13567_layers=True)
    document = ezdxf.readfile(str(path))
    for entity in list(document.modelspace()):
        if entity.dxf.layer == "A-251025E-":
            document.modelspace().delete_entity(entity)
    document.saveas(str(path))
    violations = check_dxf(path)
    assert [v.rule for v in violations] == ["DXF-REQUIRED-LAYER"]
    assert "under iso13567-v1 (e.g. A-251025E-)" in violations[0].message


@pytest.mark.parametrize(
    ("layer", "role"),
    [
        ("A-21----E-", "wall"),
        ("A-22____E-", "wall"),
        ("A-213---E-", "wall"),
        ("A-31----E-", "opening"),
        ("A-32----E-", "opening"),
        ("A-24----E-", None),
        ("A-------T-", "annotation"),
    ],
)
def test_ci_sfb_element_codes_map_to_roles(layer: str, role: str | None) -> None:
    assert layer_profile("iso13567-sfb-v1").role_of(layer) == role


def test_the_element_tables_do_not_read_each_others_drawings(tmp_path: Path) -> None:
    sfb = build_sample_floor_dxf(tmp_path / "s.dxf", sfb_layers=True)
    uniclass = build_sample_floor_dxf(tmp_path / "u.dxf", iso13567_layers=True)
    assert [match_dxf(sfb)[0].id, match_dxf(uniclass)[0].id] == ["iso13567-sfb-v1", "iso13567-v1"]
    assert check_dxf(sfb) == [] and check_dxf(uniclass) == []


@pytest.mark.parametrize("variant", ["2bhk", "typical", "penthouse"])
def test_ci_sfb_drawings_give_the_same_plan_as_ncs_ones_even_with_doors_and_windows_on_one_layer(
    tmp_path: Path, variant: str
) -> None:
    ncs = parse_dxf(
        build_sample_floor_dxf(tmp_path / "n.dxf", variant=variant), layer_role=layer_profile("ncs-v1").role_of
    )
    path = build_sample_floor_dxf(tmp_path / "s.dxf", variant=variant, sfb_layers=True)
    role_of = layer_profile("iso13567-sfb-v1").role_of
    assert _shape(parse_dxf(path, layer_role=role_of)) == _shape(ncs)
    document = ezdxf.readfile(str(path))
    for entity in document.modelspace():
        if entity.dxf.layer == "A-32----E-":
            entity.dxf.layer = "A-31----E-"
    document.saveas(str(path))
    merged = parse_dxf(path, layer_role=role_of)
    assert _shape(merged) == _shape(ncs)
    kinds = [sorted(o.kind.value for o in p.plan.levels[0].openings) for p in (ncs, merged)]
    assert kinds[0] == kinds[1]


def _edited_ifc(tmp_path: Path) -> tuple[Path, ifcopenshell.file]:
    path = build_sample_building_ifc(tmp_path / "e.ifc")
    return path, ifcopenshell.open(str(path))


@pytest.mark.parametrize(
    "declared",
    [
        "ViewDefinition [ReferenceView_V1.2]",
        "ViewDefinition[DesignTransferView_V1.1]",
        "ViewDefinition [QuantityTakeOffAddOnView, ReferenceView_V1.2]",
    ],
)
def test_a_declared_reference_or_design_transfer_view_is_accepted(tmp_path: Path, declared: str) -> None:
    path, model = _edited_ifc(tmp_path)
    model.header.file_description.description = (declared,)
    model.write(str(path))
    assert check_ifc(path) == []


@pytest.mark.parametrize("declared", ["ViewDefinition [CoordinationView]", "no view here"])
def test_any_other_or_missing_view_definition_is_rejected(tmp_path: Path, declared: str) -> None:
    path, model = _edited_ifc(tmp_path)
    model.header.file_description.description = (declared,)
    model.write(str(path))
    violations = check_ifc(path)
    assert rules(violations) == {"IFC-VIEW-DEFINITION"}
    assert "Reference or Design Transfer View" in violations[0].message


def test_a_schema_invalid_model_is_reported_with_the_instance(tmp_path: Path) -> None:
    path, model = _edited_ifc(tmp_path)
    wall = model.by_type("IfcWall")[0]
    wall.GlobalId = "short"
    model.write(str(path))
    violations = [v for v in check_ifc(path) if v.rule == "IFC-SCHEMA-VALIDITY"]
    assert violations and "IfcWall" in violations[0].location and "22 characters" in violations[0].message


def test_a_representation_that_yields_no_3d_geometry_is_reported(tmp_path: Path) -> None:
    path, model = _edited_ifc(tmp_path)
    wall = model.by_type("IfcWall")[0]
    for item in wall.Representation.Representations[0].Items:
        item.Depth = 0.0
    model.write(str(path))
    violations = check_ifc(path)
    assert "IFC-GEOMETRY" in rules(violations)
    assert any(wall.GlobalId in v.location for v in violations if v.rule == "IFC-GEOMETRY")
