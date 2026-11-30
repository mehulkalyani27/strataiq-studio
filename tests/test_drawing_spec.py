import json
import stat
import sys
import textwrap
from pathlib import Path

import ezdxf
import pytest
from shapely.geometry import Polygon

from strataiq_studio.errors import PipelineExecutionError, SourceValidationError
from strataiq_studio.ingestion.dwg_converter import ODA_ENV_VAR
from strataiq_studio.ingestion.dxf_parser import parse_dxf
from strataiq_studio.ingestion.extract import SpecArtifacts, extract_drawing_spec, spec_twin_sha256
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf


@pytest.fixture
def spec_2bhk(tmp_path: Path) -> SpecArtifacts:
    drawing = build_sample_floor_dxf(tmp_path / "flat.dxf", variant="2bhk")
    return extract_drawing_spec(drawing, tmp_path / "ws")


def test_wall_thickness_is_measured_from_the_two_drawn_faces(spec_2bhk: SpecArtifacts) -> None:
    walls = spec_2bhk.spec.walls
    drawn = [w for w in walls if w.source == "DOUBLE_LINE"]
    assert {w.source for w in walls} <= {"DOUBLE_LINE", "OPENING_BRIDGE"}
    assert {w.thickness_m for w in drawn} == {0.115, 0.23}
    assert sum(w.length_m for w in drawn if w.thickness_m == 0.23) > 20.0


def test_openings_have_measured_widths_and_host_walls(spec_2bhk: SpecArtifacts) -> None:
    openings = spec_2bhk.spec.openings
    kinds = [o.kind for o in openings]
    assert (kinds.count("DOOR"), kinds.count("WINDOW")) == (6, 5)
    doors = sorted(o.width_m for o in openings if o.kind == "DOOR")
    assert doors == pytest.approx([0.75, 0.75, 0.9, 0.9, 0.9, 0.9], abs=0.01)
    windows = sorted(o.width_m for o in openings if o.kind == "WINDOW")
    assert windows == pytest.approx([0.9, 1.2, 1.2, 1.2, 1.5], abs=0.1)
    assert all(o.width_source == "MEASURED" for o in openings)
    assert all(o.host_wall_id for o in openings)
    assert {o.block for o in openings if o.kind == "DOOR"} == {"DOOR_SWING"}


def test_room_schedule_units_and_annotations(spec_2bhk: SpecArtifacts) -> None:
    spec = spec_2bhk.spec
    rooms = {r.name: r for r in spec.rooms}
    assert set(rooms) == {"Living", "Kitchen", "Bath 2", "Master Bedroom", "Bath 1", "Bedroom 2"}
    assert rooms["Living"].area_sqm == pytest.approx(5.2 * 4.0 - 5.2 * 0.115 - 4.0 * 0.115 - 0.23 * 0.115, abs=1.2)
    assert rooms["Master Bedroom"].area_sqm == pytest.approx(11.9, abs=0.6)
    assert spec.totals.room_area_sqm == pytest.approx(sum(r.area_sqm for r in spec.rooms), abs=0.001)
    assert len(spec.units_detected) == 1
    assert len(spec.units_detected[0].room_ids) == 6 and all(r.unit_id == "unit_01" for r in spec.rooms)
    texts = {a.text for a in spec.annotations}
    assert {"LIVING", "KITCHEN"} <= texts
    assert all(layer.kind == "geometry" for layer in spec.layers)


def test_markdown_contains_every_extracted_fact(spec_2bhk: SpecArtifacts) -> None:
    markdown = spec_2bhk.markdown_path.read_text()
    spec = spec_2bhk.spec
    for wall in spec.walls:
        assert wall.id in markdown and f"({wall.start[0]:.3f}, {wall.start[1]:.3f})" in markdown
    for opening in spec.openings:
        assert opening.id in markdown and f"{opening.width_m:.3f}" in markdown
    for room in spec.rooms:
        assert room.name in markdown and f"{room.area_sqm:.3f}" in markdown
        assert all(f"({x:.3f}, {z:.3f})" in markdown for x, z in room.polygon)
    for annotation in spec.annotations:
        assert annotation.text in markdown
    assert "## 12. Room schedule (IfcSpace)" in markdown and "## 8. Walls" in markdown
    assert "## 1. ISO 19650 information container" in markdown and "## 4. Spatial hierarchy (ISO 16739-1)" in markdown
    assert spec.container.source_sha256 in markdown and spec.container.container_id in markdown
    assert spec_twin_sha256(spec) in markdown


def test_floorplan_json_is_the_exact_twin_and_still_a_valid_floorplan(spec_2bhk: SpecArtifacts) -> None:
    payload = json.loads(spec_2bhk.floorplan_path.read_text())
    assert payload["drawing_spec"] == json.loads(json.dumps(spec_2bhk.spec.as_dict()))
    assert payload["origin_rebased"] is True and payload["units"] == "meters"
    assert len(payload["levels"][0]["walls"]) == len(payload["drawing_spec"]["walls"])


def test_drawing_origin_and_units_do_not_change_the_local_spec(tmp_path: Path) -> None:
    near = extract_drawing_spec(build_sample_floor_dxf(tmp_path / "a.dxf", variant="2bhk"), tmp_path / "wa").spec
    far = extract_drawing_spec(
        build_sample_floor_dxf(tmp_path / "b.dxf", variant="2bhk", drawing_units="mm", origin=(1200.0, 800.0)),
        tmp_path / "wb",
    ).spec
    assert [r.area_sqm for r in near.rooms] == pytest.approx([r.area_sqm for r in far.rooms], abs=0.001)
    assert [x for w in near.walls for x in (w.thickness_m, w.length_m)] == pytest.approx(
        [x for w in far.walls for x in (w.thickness_m, w.length_m)], abs=0.01
    )
    assert far.units.factor_to_m == 0.001 and far.frame.datum_xy == pytest.approx((1204.1, 803.8), abs=0.01)


def test_double_line_walls_are_paired_into_one_wall(tmp_path: Path) -> None:
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 6
    msp = document.modelspace()
    for offset in (0.0, 0.2):
        msp.add_line((0, offset), (10, offset), dxfattribs={"layer": "A-WALL"})
        msp.add_line((0, 6 + offset), (10, 6 + offset), dxfattribs={"layer": "A-WALL"})
    for offset in (0.0, 0.2):
        msp.add_line((offset, 0), (offset, 6.2), dxfattribs={"layer": "A-WALL"})
    path = tmp_path / "double.dxf"
    document.saveas(str(path))
    drawing = parse_dxf(path)
    walls = drawing.plan.levels[0].walls
    assert [m["source"] for m in drawing.wall_meta].count("DOUBLE_LINE") == 3
    assert all(
        w.thickness == pytest.approx(0.2, abs=0.001)
        for w, m in zip(walls, drawing.wall_meta, strict=True)
        if m["source"] == "DOUBLE_LINE"
    )
    assert any("thickness not found" in w for w in drawing.warnings) is False


def test_single_line_drawings_get_an_assumed_thickness_and_a_note(tmp_path: Path) -> None:
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 6
    msp = document.modelspace()
    for start, end in (((0, 0), (6, 0)), ((6, 0), (6, 5)), ((6, 5), (0, 5)), ((0, 5), (0, 0)), ((3, 0), (3, 5))):
        msp.add_line(start, end)
    path = tmp_path / "single.dxf"
    document.saveas(str(path))
    drawing = parse_dxf(path)
    assert {w.thickness for w in drawing.plan.levels[0].walls} == {0.2}
    assert any("assumed thickness" in note for note in drawing.notes)


def test_layer_names_and_nesting_do_not_matter(tmp_path: Path) -> None:
    plain = parse_dxf(build_sample_floor_dxf(tmp_path / "a.dxf", variant="2bhk"))
    scrambled = parse_dxf(
        build_sample_floor_dxf(tmp_path / "b.dxf", variant="2bhk", scrambled_layers=True, use_blocks=True)
    )
    rooms = sorted(r.name for r in plain.plan.levels[0].rooms)
    assert rooms == sorted(r.name for r in scrambled.plan.levels[0].rooms)
    assert len(plain.plan.levels[0].openings) == len(scrambled.plan.levels[0].openings)
    assert {layer["name"] for layer in scrambled.layers} >= {"L1", "L2", "L3", "L4"}


def test_rotated_and_unitless_millimetre_drawings_read_the_same(tmp_path: Path) -> None:
    plain = parse_dxf(build_sample_floor_dxf(tmp_path / "a.dxf", variant="2bhk"))
    odd = parse_dxf(
        build_sample_floor_dxf(
            tmp_path / "b.dxf", variant="2bhk", drawing_units="mm", insunits=False, rotation_deg=33.0, origin=(500, 900)
        )
    )
    assert odd.scale.factor_to_m == 0.001 and odd.scale.method.value == "INFERRED"
    areas = sorted(round(Polygon(r.polygon).area, 0) for r in odd.plan.levels[0].rooms)
    assert areas == sorted(round(Polygon(r.polygon).area, 0) for r in plain.plan.levels[0].rooms)


def _fake_oda(directory: Path, source_dxf: Path) -> Path:
    script = directory / "ODAFileConverter"
    script.write_text(
        f"#!{sys.executable}\n"
        + textwrap.dedent(
            f"""
            import json, shutil, sys
            in_dir, out_dir, version, out_type, recurse, audit, name = sys.argv[1:8]
            open({str(directory / "oda_args.json")!r}, "w").write(json.dumps(sys.argv[1:]))
            shutil.copy({str(source_dxf)!r}, out_dir + "/" + name.rsplit(".", 1)[0] + ".dxf")
            """
        )
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_dwg_without_the_converter_explains_how_to_proceed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ODA_ENV_VAR, str(tmp_path / "missing"))
    monkeypatch.setenv("PATH", str(tmp_path))
    dwg = tmp_path / "plan.dwg"
    dwg.write_bytes(b"AC1032 not really")
    from strataiq_studio.ingestion import dwg_converter as module  # noqa: PLC0415

    monkeypatch.setattr(module, "ODA_MACOS_PATHS", ())
    monkeypatch.setattr(module, "LIBREDWG_PATHS", ())
    with pytest.raises(PipelineExecutionError, match=r"brew install libredwg"):
        extract_drawing_spec(dwg, tmp_path / "ws")


def test_dwg_is_converted_through_libredwg_when_oda_is_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = build_sample_floor_dxf(tmp_path / "real.dxf", variant="2bhk")
    script = tmp_path / "dwg2dxf"
    script.write_text(
        f"#!{sys.executable}\nimport shutil, sys\nshutil.copy({str(source)!r}, sys.argv[sys.argv.index('-o') + 1])\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    from strataiq_studio.ingestion import dwg_converter as module  # noqa: PLC0415

    monkeypatch.setenv(ODA_ENV_VAR, str(tmp_path / "absent"))
    monkeypatch.setattr(module, "ODA_MACOS_PATHS", ())
    monkeypatch.setenv(module.LIBREDWG_ENV_VAR, str(script))
    dwg = tmp_path / "plan.dwg"
    dwg.write_bytes(b"AC1015 stand-in")
    artifacts = extract_drawing_spec(dwg, tmp_path / "ws")
    assert artifacts.spec.source.converted_from == "plan.dwg" and artifacts.spec.totals.room_count == 6
    assert dwg.read_bytes() == b"AC1015 stand-in"


def test_dwg_is_converted_through_oda_and_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = build_sample_floor_dxf(tmp_path / "real.dxf", variant="2bhk")
    monkeypatch.setenv(ODA_ENV_VAR, str(_fake_oda(tmp_path, source)))
    dwg = tmp_path / "plan.dwg"
    dwg.write_bytes(b"AC1032 stand-in")
    artifacts = extract_drawing_spec(dwg, tmp_path / "ws")
    args = json.loads((tmp_path / "oda_args.json").read_text())
    assert args[2:6] == ["ACAD2018", "DXF", "0", "1"] and args[6] == "plan.dwg"
    assert artifacts.spec.source.converted_from == "plan.dwg" and artifacts.spec.totals.room_count == 6
    assert "converted from | plan.dwg" in artifacts.markdown_path.read_text()


def test_bad_inputs_fail_clearly(tmp_path: Path) -> None:
    fake = tmp_path / "model.ifc"
    fake.write_text("solid cube\nendsolid")
    with pytest.raises(SourceValidationError, match="ISO-10303-21"):
        extract_drawing_spec(fake, tmp_path / "ws")
    broken = tmp_path / "broken.dxf"
    broken.write_text("not a dxf at all")
    with pytest.raises(SourceValidationError, match="ASCII DXF"):
        extract_drawing_spec(broken, tmp_path / "ws")


def test_a_2d_drawing_maps_onto_a_single_derived_storey(spec_2bhk: SpecArtifacts) -> None:
    spec = spec_2bhk.spec
    storey = spec.spatial.storeys[0]
    assert spec.spatial.derived and len(spec.spatial.storeys) == 1 and storey.floor_number == 1
    assert storey.space_ids == [r.id for r in spec.rooms]
    assert {w.storey_id for w in spec.walls} == {o.storey_id for o in spec.openings} == {storey.id}
    assert all(w.height_m is None and w.base_m is None for w in spec.walls)
    assert spec.source.format == "DXF" and spec.container.container_id == f"SIQ-{spec.source.sha256[:12].upper()}"
    schedule = {e.ifc_class: e.count for e in spec.element_schedule}
    assert schedule["IfcWall"] == len(spec.walls) and schedule["IfcSpace"] == len(spec.rooms)
    assert schedule["IfcDoor"] + schedule["IfcWindow"] == len(spec.openings)
    doors = [t for t in spec.topology if t.kind == "DOOR"]
    assert doors and all(1 <= len(t.room_ids) <= 2 for t in doors) and any(len(t.room_ids) == 2 for t in doors)
