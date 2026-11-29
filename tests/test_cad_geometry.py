import math

import ezdxf
import pytest

from strataiq_studio.ingestion import cad_primitives as cad
from strataiq_studio.ingestion import walls
from strataiq_studio.ingestion.scale import detect_scale


def _document() -> ezdxf.document.Drawing:
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 6
    return document


def _seg(a: tuple[float, float], b: tuple[float, float], dashed: bool = False) -> cad.Seg:
    return cad.Seg(a, b, "X", dashed)


def test_a_centre_line_between_two_faces_does_not_steal_the_pairing() -> None:
    faces = [_seg((0, 0), (6, 0)), _seg((0, 0.15), (6, 0.15)), _seg((0, 0.075), (6, 0.075))]
    stubs = [_seg((1, -0.3), (1, 0.3)), _seg((2, -0.3), (2, 0.3))]
    pieces, _ = walls.pair_parallel_lines(faces + stubs)
    assert [round(p.thickness, 3) for p in pieces] == [0.15]
    assert pieces[0].length == pytest.approx(6.0)


def test_dashed_lines_are_never_walls() -> None:
    pieces, _ = walls.pair_parallel_lines([_seg((0, 0), (6, 0), dashed=True), _seg((0, 0.2), (6, 0.2), dashed=True)])
    assert pieces == []


def test_furniture_sized_pairs_far_from_the_wall_thickness_are_dropped() -> None:
    long_wall = [
        walls.WallPiece((0, 0), (8, 0), 0.2, "X", "DOUBLE_LINE"),
        walls.WallPiece((8, 0), (8, 6), 0.2, "X", "D"),
    ]
    bed = walls.WallPiece((2, 1), (4, 1), 0.9, "X", "DOUBLE_LINE")
    kept, rest = walls.keep_structure([*long_wall, bed])
    assert bed in rest and len(kept) == 2


def test_a_wall_continues_across_a_door_gap() -> None:
    first = walls.WallPiece((0, 0), (3, 0), 0.2, "X", "D")
    after_door = walls.WallPiece((4, 0), (5.2, 0), 0.2, "X", "D")
    kept, _ = walls.keep_structure([first, after_door])
    assert after_door in kept


@pytest.mark.parametrize(("units", "scale"), [(6, 1.0), (4, 1000.0), (1, 39.3701)])
def test_scale_follows_the_geometry_not_just_the_header(units: int, scale: float) -> None:
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = units
    msp = document.modelspace()
    for x in (0.0, 14.0):
        msp.add_line((x * scale, 0), (x * scale, 9 * scale))
    for y in (0.0, 9.0):
        msp.add_line((0, y * scale), (14 * scale, y * scale))
    for offset in (2.0, 6.0, 10.0):
        msp.add_arc((offset * scale, 0), 0.9 * scale, 0, 90)
        msp.add_line((offset * scale, 0), (offset * scale, 0.9 * scale))
    prims = cad.extract_primitives(document)
    info, notes = detect_scale(units, prims, None)
    assert info.factor_to_m == pytest.approx(1.0 / scale, rel=1e-3) and not info.needs_confirmation
    assert notes == []


def test_a_header_that_contradicts_the_geometry_is_overruled_with_a_note() -> None:
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = 4
    msp = document.modelspace()
    for x in (0.0, 14.0):
        msp.add_line((x, 0), (x, 9))
    for y in (0.0, 9.0):
        msp.add_line((0, y), (14, y))
    for offset in (2.0, 6.0, 10.0):
        msp.add_arc((offset, 0), 0.9, 0, 90)
        msp.add_line((offset, 0), (offset, 0.9))
    info, notes = detect_scale(4, cad.extract_primitives(document), None)
    assert info.factor_to_m == 1.0 and info.method.value == "INFERRED"
    assert any("header says millimetres" in note for note in notes)


def test_nested_blocks_are_expanded_with_their_transforms() -> None:
    document = _document()
    inner = document.blocks.new("INNER")
    inner.add_line((0, 0), (2, 0))
    outer = document.blocks.new("OUTER")
    outer.add_blockref("INNER", (1, 1), dxfattribs={"rotation": 90})
    document.modelspace().add_blockref("OUTER", (10, 10))
    segments = cad.extract_primitives(document).segments
    assert len(segments) == 1
    (ax, ay), (bx, by) = segments[0].a, segments[0].b
    assert (ax, ay) == pytest.approx((11, 11)) and (bx, by) == pytest.approx((11, 13))
    assert math.dist((ax, ay), (bx, by)) == pytest.approx(2.0)


def test_frozen_layers_are_ignored() -> None:
    document = _document()
    document.layers.add("HIDDEN").freeze()
    document.modelspace().add_line((0, 0), (5, 0), dxfattribs={"layer": "HIDDEN"})
    prims = cad.extract_primitives(document)
    assert prims.segments == [] and prims.skipped_hidden == 1
