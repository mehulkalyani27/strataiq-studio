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
