import math
from pathlib import Path

import ezdxf
from ezdxf.layouts import BlockLayout, Modelspace

OUTER_T = 0.23
INNER_T = 0.115
FLAT_W = 8.2
FLAT_D = 7.6
CORE_W = 3.0
GLAZING_OFFSET = 0.04
EPS = 1e-6
ISO_13567_LAYERS = ("A-251025E-", "A-253025E-", "A-253097E-", "A-------T-")
ISO_13567_SFB_LAYERS = ("A-21----E-", "A-32----E-", "A-31----E-", "A-------T-")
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
OPENINGS_2BHK: tuple[tuple[str, float, float, float, float], ...] = (
    ("DOOR", 2.6, 0.0, 0.9, 1.0),
    ("DOOR", 2.2, 4.0, 0.9, 1.0),
    ("DOOR", 5.2, 5.6, 0.75, 1.0),
    ("DOOR", 4.4, 4.0, 0.9, 1.0),
    ("DOOR", 5.2, 3.3, 0.9, 1.0),
    ("DOOR", 6.7, 2.8, 0.75, 1.0),
    ("WINDOW", 0.0, 2.0, 1.5, 1.0),
    ("WINDOW", 1.9, 7.6, 1.2, 1.0),
    ("WINDOW", 6.7, 7.6, 1.2, 1.0),
    ("WINDOW", 4.5, 7.6, 0.9, 1.0),
    ("WINDOW", 8.2, 1.4, 1.2, 1.0),
)
Wall = tuple[float, float, float, float, float]
Opening = tuple[str, float, float, float, float]


def _on_wall(wall: Wall, opening: Opening) -> bool:
    x1, y1, x2, y2, thickness = wall
    _, x, y, _, _ = opening
    if y1 == y2:
        return abs(y - y1) < EPS and min(x1, x2) < x < max(x1, x2)
    return abs(x - x1) < EPS and min(y1, y2) < y < max(y1, y2)


def _solid_runs(wall: Wall, openings: list[Opening]) -> list[Wall]:
    """The wall minus its openings, as the separate solid pieces a drafter would draw."""
    x1, y1, x2, y2, thickness = wall
    horizontal = y1 == y2
    start, end = (min(x1, x2), max(x1, x2)) if horizontal else (min(y1, y2), max(y1, y2))
    gaps = sorted(
        (o[1] - o[3] / 2, o[1] + o[3] / 2) if horizontal else (o[2] - o[3] / 2, o[2] + o[3] / 2)
        for o in openings
        if _on_wall(wall, o)
    )
    runs: list[Wall] = []
    cursor = start
    for low, high in [*gaps, (end, end)]:
        if low > cursor + EPS:
            runs.append((cursor, y1, low, y1, thickness) if horizontal else (x1, cursor, x1, low, thickness))
        cursor = max(cursor, high)
    return runs


def _flat_geometry(
    dx: float, dy: float, *, shares_west: bool = False, shares_east: bool = False
) -> tuple[list[Wall], list[Opening], list[tuple[str, float, float]]]:
    walls = [(a + dx, b + dy, c + dx, d + dy, t) for a, b, c, d, t in WALLS_2BHK]
    shared_x = ([0.0] if shares_west else []) + ([FLAT_W] if shares_east else [])
    openings = [(k, x + dx, y + dy, w, s) for k, x, y, w, s in OPENINGS_2BHK if not (k == "WINDOW" and x in shared_x)]
    labels = [(name, x0 + dx + 0.4, (y0 + y1) / 2 + dy) for name, x0, y0, _, y1 in ROOMS_2BHK]
    return walls, openings, labels


def _unique(walls: list[Wall]) -> list[Wall]:
    return list(dict.fromkeys((round(a, 6), round(b, 6), round(c, 6), round(d, 6), t) for a, b, c, d, t in walls))


class _Sheet:
    """Draws plan geometry in drawing units, optionally rotated and shifted, the way CAD exports do."""

    def __init__(
        self, msp: Modelspace | BlockLayout, scale: float, origin: tuple[float, float], rotation_deg: float
    ) -> None:
        self.msp, self.scale, self.origin = msp, scale, origin
        self.cos, self.sin = math.cos(math.radians(rotation_deg)), math.sin(math.radians(rotation_deg))
        self.rotation = rotation_deg

    def at(self, x: float, y: float) -> tuple[float, float]:
        rx, ry = x * self.cos - y * self.sin, x * self.sin + y * self.cos
        return ((rx + self.origin[0]) * self.scale, (ry + self.origin[1]) * self.scale)

    def wall(self, run: Wall, whole: Wall, layer: str) -> None:
        """A solid wall run as a closed outline; only the ends of the whole wall overshoot to close corners."""
        x1, y1, x2, y2, thickness = run
        half = thickness / 2
        horizontal = y1 == y2
        low, high = (min(x1, x2), max(x1, x2)) if horizontal else (min(y1, y2), max(y1, y2))
        whole_low, whole_high = (
            (min(whole[0], whole[2]), max(whole[0], whole[2]))
            if horizontal
            else (min(whole[1], whole[3]), max(whole[1], whole[3]))
        )
        low -= half if abs(low - whole_low) < EPS else 0.0
        high += half if abs(high - whole_high) < EPS else 0.0
        if horizontal:
            corners = [(low, y1 - half), (high, y1 - half), (high, y1 + half), (low, y1 + half)]
        else:
            corners = [(x1 - half, low), (x1 + half, low), (x1 + half, high), (x1 - half, high)]
        self.msp.add_lwpolyline([self.at(*c) for c in corners], close=True, dxfattribs={"layer": layer})

    def door(self, wall: Wall, opening: Opening, layer: str) -> None:
        _, x, y, width, _ = opening
        horizontal = wall[1] == wall[3]
        hinge = (x - width / 2, y) if horizontal else (x, y - width / 2)
        leaf_end = (hinge[0], hinge[1] + width) if horizontal else (hinge[0] + width, hinge[1])
        attrs = {"layer": layer}
        self.msp.add_line(self.at(*hinge), self.at(*leaf_end), dxfattribs=attrs)
        self.msp.add_arc(self.at(*hinge), width * self.scale, self.rotation, self.rotation + 90.0, dxfattribs=attrs)

    def window(self, wall: Wall, opening: Opening, layer: str) -> None:
        _, x, y, width, _ = opening
        horizontal = wall[1] == wall[3]
        for shift in (-GLAZING_OFFSET, 0.0, GLAZING_OFFSET):
            if horizontal:
                a, b = (x - width / 2, y + shift), (x + width / 2, y + shift)
            else:
                a, b = (x + shift, y - width / 2), (x + shift, y + width / 2)
            self.msp.add_line(self.at(*a), self.at(*b), dxfattribs={"layer": layer})

    def text(self, value: str, x: float, y: float, layer: str, height: float = 0.22) -> None:
        self.msp.add_text(value, dxfattribs={"layer": layer, "height": height * self.scale}).set_placement(
            self.at(x, y)
        )


def build_sample_floor_dxf(  # noqa: PLR0913
    path: Path,
    *,
    variant: str = "typical",
    origin: tuple[float, float] = (0.0, 0.0),
    drawing_units: str = "m",
    insunits: bool = True,
    name_core: bool = True,
    rotation_deg: float = 0.0,
    scrambled_layers: bool = False,
    use_blocks: bool = False,
    iso13567_layers: bool = False,
    sfb_layers: bool = False,
) -> Path:
    """A floor drawn like a real plan: walls as double lines with gaps, door swings (arc + leaf), glazing strips.

    variant: "2bhk" = one flat, "typical" = four flats around a lift core, "penthouse" = two flats and a core.
    `scrambled_layers` renames every layer to something meaningless; `use_blocks` nests the flat inside a block;
    `iso13567_layers` names the layers by ISO 13567 with Uniclass element codes (`sfb_layers`: CI/SfB codes); the
    default is the US National CAD Standard.
    """
    scale = {"m": 1.0, "mm": 1000.0, "cm": 100.0}[drawing_units]
    layer_wall, layer_door, layer_window, layer_text = (
        ("L1", "L2", "L3", "L4")
        if scrambled_layers
        else ISO_13567_SFB_LAYERS
        if sfb_layers
        else ISO_13567_LAYERS
        if iso13567_layers
        else ("A-WALL", "A-DOOR", "A-GLAZ", "A-ANNO-TEXT")
    )
    document = ezdxf.new("R2010")
    document.header["$INSUNITS"] = {"m": 6, "mm": 4, "cm": 5}[drawing_units] if insunits else 0
    for layer in (layer_wall, layer_door, layer_window, layer_text):
        document.layers.add(layer)
    msp = document.modelspace()
    target = document.blocks.new("PLAN") if use_blocks else msp
    sheet = _Sheet(target, scale, (0.0, 0.0) if use_blocks else origin, rotation_deg)

    flats = {"2bhk": 1, "typical": 4, "penthouse": 2}[variant]
    walls: list[Wall] = []
    openings: list[Opening] = []
    labels: list[tuple[str, float, float]] = []
    core_slot = {"2bhk": flats, "typical": 2, "penthouse": 1}[variant]
    cursor = 0.0
    for index in range(flats):
        if index == core_slot:
            cursor += CORE_W
        flat_walls, flat_openings, flat_labels = _flat_geometry(
            cursor, 0.0, shares_west=index > 0, shares_east=index < flats - 1
        )
        walls += flat_walls
        openings += flat_openings
        labels += flat_labels + ([(f"Flat {index + 1}", cursor + 0.4, 3.3)] if variant != "2bhk" else [])
        cursor += FLAT_W
    if variant != "2bhk":
        core_x = FLAT_W * core_slot
        walls += [
            (core_x, 0.0, core_x + CORE_W, 0.0, OUTER_T),
            (core_x, FLAT_D, core_x + CORE_W, FLAT_D, OUTER_T),
        ]
        openings.append(("DOOR", core_x + CORE_W / 2, 0.0, 0.9, 1.0))
        labels.append(("Lift & Stair Core" if name_core else "Service", core_x + 0.3, 3.8))
    walls = _unique(walls)
    for wall in walls:
        runs = _solid_runs(wall, openings)
        for run in runs:
            sheet.wall(run, wall, layer_wall)
        for opening in (o for o in openings if _on_wall(wall, o)):
            (sheet.door if opening[0] == "DOOR" else sheet.window)(
                wall, opening, layer_door if opening[0] == "DOOR" else layer_window
            )
    for value, x, y in labels:
        sheet.text(value, x, y, layer_text)
    if use_blocks:
        msp.add_blockref("PLAN", (origin[0] * scale, origin[1] * scale))
    document.saveas(str(path))
    return path
