from pathlib import Path

import pytest

from strataiq_studio.errors import DrawingParseError
from strataiq_studio.ingestion.extract import SpecArtifacts, extract_drawing_spec
from strataiq_studio.ingestion.ifc_parser import parse_ifc
from strataiq_studio.ingestion.sample_ifc import WALL_HEIGHT_M, build_sample_building_ifc


@pytest.fixture(scope="module")
def building(tmp_path_factory: pytest.TempPathFactory) -> SpecArtifacts:
    root = tmp_path_factory.mktemp("ifc")
    model = build_sample_building_ifc(root / "aurelia.ifc", origin=(512_000.0, 4_100_000.0), base_elevation_m=42.0)
    return extract_drawing_spec(model, root / "ws")


def test_the_spatial_hierarchy_is_read_from_the_model(building: SpecArtifacts) -> None:
    spatial = building.spec.spatial
    assert not spatial.derived
    assert (spatial.project.name, spatial.site.name, spatial.building.name) == (
        "StrataIQ Sample Project", "Sample Site", "Aurelia Residences"
    )  # fmt: skip
    assert all(node.global_id for node in (spatial.project, spatial.site, spatial.building))
    storeys = [(s.name, s.elevation_m, s.walkable, s.floor_number) for s in spatial.storeys]
    assert storeys == [("Ground Floor", 0.0, True, 1), ("Floor 1", 3.2, True, 2), ("Roof", 6.4, False, None)]
    assert [len(s.space_ids) for s in spatial.storeys] == [2, 2, 0]


def test_world_coordinates_are_normalised_to_a_local_datum(building: SpecArtifacts) -> None:
    spec = building.spec
    assert spec.frame.datum_xy == pytest.approx((512_005.0, 4_100_004.0), abs=0.01)
    assert spec.frame.datum_elevation_m == pytest.approx(42.0) and spec.container.datum_origin[2] == pytest.approx(42.0)
    assert spec.frame.bounds_min == pytest.approx((-5.0, -4.0), abs=0.01)
    assert spec.frame.bounds_max == pytest.approx((5.0, 4.0), abs=0.01)


def test_walls_openings_and_spaces_map_deterministically(building: SpecArtifacts) -> None:
    spec = building.spec
    assert len(spec.walls) == 10 and {w.thickness_m for w in spec.walls} == {0.2}
    assert all(w.height_m == WALL_HEIGHT_M and w.base_m == 0.0 and w.global_id for w in spec.walls)
    doors = [o for o in spec.openings if o.kind == "DOOR"]
    windows = [o for o in spec.openings if o.kind == "WINDOW"]
    assert (len(doors), len(windows)) == (4, 2)
    assert all(o.host_wall_id and o.width_source == "IFC_OVERALL_WIDTH" for o in spec.openings)
    assert {o.width_m for o in doors} == {0.9} and {(o.sill_m, o.head_m) for o in windows} == {(0.9, 2.1)}
    assert sorted(r.name for r in spec.rooms) == ["Bedroom", "Bedroom", "Living Room", "Living Room"]
    living = next(r for r in spec.rooms if r.name == "Living Room")
    assert living.area_sqm == pytest.approx(5.8 * 7.8, abs=0.01) and living.height_m == WALL_HEIGHT_M


def test_slabs_elements_and_units_are_scheduled(building: SpecArtifacts) -> None:
    spec = building.spec
    assert sorted(s.predefined_type for s in spec.slabs) == ["FLOOR", "FLOOR", "ROOF"]
    assert all(s.area_sqm == pytest.approx(80.0) and s.thickness_m == pytest.approx(0.2) for s in spec.slabs)
    assert sorted(e.ifc_class for e in spec.elements) == ["IfcColumn", "IfcColumn", "IfcStair"]
    stair = next(e for e in spec.elements if e.ifc_class == "IfcStair")
    assert stair.height_m == pytest.approx(3.2) and stair.storey_id == "storey_01"
    assert [(u.name, u.storey_id, len(u.room_ids)) for u in spec.units_detected] == [
        ("Ground Floor", "storey_01", 2), ("Floor 1", "storey_02", 2)
    ]  # fmt: skip
    schedule = {e.ifc_class: e.count for e in spec.element_schedule}
    assert schedule == {
        "IfcBuildingStorey": 3, "IfcColumn": 2, "IfcDoor": 4, "IfcSlab": 3, "IfcSpace": 4, "IfcStair": 1,
        "IfcWall": 10, "IfcWindow": 2,
    }  # fmt: skip


def test_base_quantities_and_property_sets_are_converted_to_si(building: SpecArtifacts) -> None:
    spec = building.spec
    lengths = {q.value for q in spec.quantities if q.quantity_set == "Qto_WallBaseQuantities" and q.name == "Length"}
    assert lengths == {8.0, 10.0}
    assert all(q.element_id for q in spec.quantities)
    areas = [q for q in spec.quantities if q.name == "NetFloorArea"]
    assert len(areas) == 4 and all(q.unit == "m2" for q in areas)
    walls = [p for p in spec.property_sets if p.name == "Pset_WallCommon"]
    assert len(walls) == 10 and {p.properties["FireRating"] for p in walls} == {"REI60"}
    assert spec.units.source_length_unit == "millimetre" and spec.units.factor_to_m == pytest.approx(0.001)


def test_topology_links_doors_to_the_spaces_they_join(building: SpecArtifacts) -> None:
    links = {t.opening_id: t.room_ids for t in building.spec.topology if t.kind == "DOOR"}
    assert sorted(len(rooms) for rooms in links.values()) == [1, 1, 2, 2]


def test_markdown_and_twin_carry_the_iso_header(building: SpecArtifacts) -> None:
    markdown = building.markdown_path.read_text()
    spec = building.spec
    for needle in (
        spec.container.container_id, spec.source.sha256, "ISO 16739-1 IFC4", "LOCAL_ENGINEERING", "Aurelia Residences",
        "IfcBuildingStorey", "Qto_SpaceBaseQuantities", "Pset_SpaceCommon", *(w.global_id or "" for w in spec.walls),
    ):  # fmt: skip
        assert needle in markdown
    assert len(building.rebased.plan.levels) == 2


def test_an_ifc_without_a_building_or_walkable_storey_fails_loudly(tmp_path: Path) -> None:
    import ifcopenshell.api  # noqa: PLC0415

    model = ifcopenshell.api.run("project.create_file", version="IFC4")
    ifcopenshell.api.run("root.create_entity", file=model, ifc_class="IfcProject", name="Empty")
    path = tmp_path / "empty.ifc"
    model.write(str(path))
    with pytest.raises(DrawingParseError, match="no IfcBuilding"):
        parse_ifc(path)
    with pytest.raises(DrawingParseError, match="no walkable storey"):
        parse_ifc(build_sample_building_ifc(tmp_path / "bare.ifc", storeys=0))


@pytest.mark.parametrize(("schema", "family"), [("IFC2X3", "IFC2X3"), ("IFC4", "IFC4"), ("IFC4X3_ADD2", "IFC4X3")])
def test_every_iso_16739_1_schema_maps_to_the_same_spec(tmp_path: Path, schema: str, family: str) -> None:
    artifacts = extract_drawing_spec(
        build_sample_building_ifc(tmp_path / f"{schema}.ifc", schema=schema), tmp_path / "ws"
    )
    spec = artifacts.spec
    assert spec.source.schema_version == spec.container.schema_version == family
    assert [s.walkable for s in spec.spatial.storeys] == [True, True, False]
    assert (len(spec.walls), len(spec.openings), len(spec.rooms), len(spec.slabs)) == (10, 6, 4, 3)
