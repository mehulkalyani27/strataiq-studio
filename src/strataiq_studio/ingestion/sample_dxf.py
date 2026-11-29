from pathlib import Path

import ezdxf

UNIT_W = 6.0
DEPTH = 12.0
CORE_W = 3.0
SPLIT_Y = 7.0


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def build_sample_floor_dxf(  # noqa: PLR0913
    path: Path,
    *,
    variant: str = "typical",
    origin: tuple[float, float] = (0.0, 0.0),
    drawing_units: str = "m",
    name_core: bool = True,
    unit_layer: bool = True,
    room_layer: bool = True,
    insunits: bool = True,
) -> Path:
    """Small residential floor: typical = 4 units around a lift core, penthouse = 2 units on a smaller footprint."""
    scale = {"m": 1.0, "mm": 1000.0, "cm": 100.0}[drawing_units]
    ox, oy = origin
    if variant == "typical":
        unit_x = [0.0, UNIT_W, UNIT_W * 2 + CORE_W, UNIT_W * 3 + CORE_W]
        core_x0, outline = UNIT_W * 2, (0.0, UNIT_W * 4 + CORE_W)
    else:
        unit_x = [UNIT_W, UNIT_W * 2 + CORE_W]
        core_x0, outline = UNIT_W * 2, (UNIT_W, UNIT_W * 3 + CORE_W)

    if variant == "2bhk":
        return _build_2bhk(path, origin, drawing_units, insunits)
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = {"m": 6, "mm": 4, "cm": 5}[drawing_units] if insunits else 0
    for block in ("DOOR", "WINDOW"):
        document.blocks.new(block)
    msp = document.modelspace()

    def at(x: float, y: float) -> tuple[float, float]:
        return ((x + ox) * scale, (y + oy) * scale)

    def poly(points: list[tuple[float, float]], layer: str, *, close: bool = True) -> None:
        msp.add_lwpolyline([at(*p) for p in points], close=close, dxfattribs={"layer": layer})

    def label(text: str, x: float, y: float, layer: str = "A-ANNO-TEXT") -> None:
        msp.add_text(text, dxfattribs={"layer": layer, "height": 0.25 * scale}).set_placement(at(x, y))

    poly(_rect(outline[0], 0.0, outline[1], DEPTH), "A-WALL")
    boundaries = [*unit_x, *(x + UNIT_W for x in unit_x), core_x0, core_x0 + CORE_W]
    for x in sorted({b for b in boundaries if outline[0] < b < outline[1]}):
        poly([(x, 0.0), (x, DEPTH)], "A-WALL", close=False)
    for index, x in enumerate(unit_x, start=1):
        prefix = "Penthouse" if variant == "penthouse" else "Flat"
        if unit_layer:
            poly(_rect(x, 0.0, x + UNIT_W, DEPTH), "A-UNIT")
            label(f"{prefix} {index}", x + 0.3, DEPTH - 0.5)
        poly([(x, SPLIT_Y), (x + UNIT_W, SPLIT_Y)], "A-WALL", close=False)
        if room_layer:
            poly(_rect(x + 0.1, 0.1, x + UNIT_W - 0.1, SPLIT_Y - 0.1), "A-ROOM")
            poly(_rect(x + 0.1, SPLIT_Y + 0.1, x + UNIT_W - 0.1, DEPTH - 0.1), "A-ROOM")
            label("Living", x + 1.0, 3.0)
            label("Bedroom", x + 1.0, 9.0)
        msp.add_blockref("DOOR", at(x + UNIT_W / 2, 0.0), dxfattribs={"layer": "A-DOOR"})
        msp.add_blockref("WINDOW", at(x + UNIT_W / 2, DEPTH), dxfattribs={"layer": "A-GLAZ"})
    if room_layer:
        poly(_rect(core_x0 + 0.1, 0.1, core_x0 + CORE_W - 0.1, DEPTH - 0.1), "A-ROOM")
        label("Lift & Stair Core" if name_core else "Service", core_x0 + 0.3, 6.0)
    document.saveas(str(path))
    return path


OUTER_T = 0.23
INNER_T = 0.115
ROOMS_2BHK: tuple[tuple[str, float, float, float, float], ...] = (
    ("LIVING", 0.0, 0.0, 5.2, 4.0),
    ("KITCHEN", 5.2, 0.0, 8.2, 2.8),
    ("BATH 2", 5.2, 2.8, 8.2, 4.0),
    ("MASTER BEDROOM", 0.0, 4.0, 3.8, 7.6),
    ("BATH 1", 3.8, 4.0, 5.2, 7.6),
    ("BEDROOM 2", 5.2, 4.0, 8.2, 7.6),
)
WALLS_2BHK: tuple[tuple[float, float, float, float, float], ...] = (
    (0.0, 0.0, 8.2, 0.0, OUTER_T),
    (8.2, 0.0, 8.2, 7.6, OUTER_T),
    (8.2, 7.6, 0.0, 7.6, OUTER_T),
    (0.0, 7.6, 0.0, 0.0, OUTER_T),
    (5.2, 0.0, 5.2, 7.6, INNER_T),
    (0.0, 4.0, 8.2, 4.0, INNER_T),
    (3.8, 4.0, 3.8, 7.6, INNER_T),
    (5.2, 2.8, 8.2, 2.8, INNER_T),
)
OPENINGS_2BHK: tuple[tuple[str, float, float, float], ...] = (
    ("DOOR_90", 2.6, 0.0, 0.0),
    ("DOOR_90", 2.2, 4.0, 0.0),
    ("DOOR_75", 5.2, 5.6, 90.0),
    ("DOOR_90", 4.4, 4.0, 0.0),
    ("DOOR_90", 5.2, 3.3, 90.0),
    ("DOOR_75", 6.7, 2.8, 0.0),
    ("WIN_150", 0.0, 2.0, 90.0),
    ("WIN_120", 1.9, 7.6, 0.0),
    ("WIN_120", 6.7, 7.6, 0.0),
    ("WIN_90", 4.5, 7.6, 0.0),
    ("WIN_120", 8.2, 1.4, 90.0),
)


def _build_2bhk(path: Path, origin: tuple[float, float], drawing_units: str, insunits: bool) -> Path:
    """A 2BHK flat drawn the way a real plan is: walls as closed outlines of different thickness, measured door/window
    blocks, room outlines with labels and a unit outline."""
    scale = {"m": 1.0, "mm": 1000.0, "cm": 100.0}[drawing_units]
    ox, oy = origin
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = {"m": 6, "mm": 4, "cm": 5}[drawing_units] if insunits else 0
    for layer in ("A-WALL", "A-ROOM", "A-UNIT", "A-DOOR", "A-GLAZ", "A-ANNO-TEXT"):
        document.layers.add(layer)
    for name, width in (("DOOR_90", 0.9), ("DOOR_75", 0.75), ("WIN_150", 1.5), ("WIN_120", 1.2), ("WIN_90", 0.9)):
        block = document.blocks.new(name)
        block.add_line((-width / 2 * scale, 0), (width / 2 * scale, 0))
    msp = document.modelspace()

    def at(x: float, y: float) -> tuple[float, float]:
        return ((x + ox) * scale, (y + oy) * scale)

    for x1, y1, x2, y2, thickness in WALLS_2BHK:
        half = thickness / 2
        if y1 == y2:
            xa, xb = sorted((x1, x2))
            corners = [(xa - half, y1 - half), (xb + half, y1 - half), (xb + half, y1 + half), (xa - half, y1 + half)]
        else:
            ya, yb = sorted((y1, y2))
            corners = [(x1 - half, ya - half), (x1 + half, ya - half), (x1 + half, yb + half), (x1 - half, yb + half)]
        msp.add_lwpolyline([at(*c) for c in corners], close=True, dxfattribs={"layer": "A-WALL"})
    inset = 0.12
    for name, x0, y0, x1, y1 in ROOMS_2BHK:
        corners = [
            (x0 + inset, y0 + inset),
            (x1 - inset, y0 + inset),
            (x1 - inset, y1 - inset),
            (x0 + inset, y1 - inset),
        ]
        msp.add_lwpolyline([at(*c) for c in corners], close=True, dxfattribs={"layer": "A-ROOM"})
        area = (x1 - x0 - 2 * inset) * (y1 - y0 - 2 * inset)
        msp.add_text(name, dxfattribs={"layer": "A-ANNO-TEXT", "height": 0.22 * scale}).set_placement(
            at(x0 + 0.4, (y0 + y1) / 2)
        )
        msp.add_text(f"{area:.1f} m2", dxfattribs={"layer": "A-ANNO-TEXT", "height": 0.15 * scale}).set_placement(
            at(x0 + 0.4, (y0 + y1) / 2 - 0.35)
        )
    msp.add_lwpolyline([at(0, 0), at(8.2, 0), at(8.2, 7.6), at(0, 7.6)], close=True, dxfattribs={"layer": "A-UNIT"})
    msp.add_text("2BHK Flat", dxfattribs={"layer": "A-ANNO-TEXT", "height": 0.3 * scale}).set_placement(at(0.4, 7.2))
    for block_name, x, y, rotation in OPENINGS_2BHK:
        layer = "A-GLAZ" if block_name.startswith("WIN") else "A-DOOR"
        msp.add_blockref(block_name, at(x, y), dxfattribs={"layer": layer, "rotation": rotation})
    document.saveas(str(path))
    return path
