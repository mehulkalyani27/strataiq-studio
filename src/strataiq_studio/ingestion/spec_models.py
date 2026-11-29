from typing import Any

from pydantic import BaseModel, Field

Point2 = tuple[float, float]


class SpecSource(BaseModel):
    filename: str
    sha256: str
    format: str
    converted_from: str | None = None


class SpecUnits(BaseModel):
    insunits_code: int
    factor_to_m: float
    scale_method: str
    scale_confidence: float
    needs_confirmation: bool
    extent_m: float


class SpecFrame(BaseModel):
    """Coordinates in this spec are meters in a local frame; add `datum_xy` to recover drawing coordinates."""

    datum_xy: Point2
    datum_source: str
    bounds_min: Point2
    bounds_max: Point2


class SpecLayer(BaseModel):
    name: str
    kind: str
    entities: dict[str, int]


class SpecWall(BaseModel):
    id: str
    start: Point2
    end: Point2
    length_m: float
    thickness_m: float
    height_m: float
    source: str
    layer: str


class SpecOpening(BaseModel):
    id: str
    kind: str
    position: Point2
    width_m: float
    block: str
    layer: str
    width_source: str
    host_wall_id: str | None


class SpecRoom(BaseModel):
    id: str
    name: str
    layer: str
    polygon: list[Point2]
    area_sqm: float
    perimeter_m: float
    centroid: Point2
    unit_id: str | None


class SpecUnit(BaseModel):
    id: str
    name: str
    polygon: list[Point2]
    area_sqm: float
    centroid: Point2
    room_ids: list[str]


class SpecAnnotation(BaseModel):
    text: str
    position: Point2
    layer: str


class SpecTotals(BaseModel):
    wall_count: int
    wall_length_m: float
    opening_count: int
    room_count: int
    room_area_sqm: float
    unit_count: int
    annotation_count: int


class DrawingSpec(BaseModel):
    """Stage 1 output: everything pure code could extract from the drawing, no AI involved."""

    schema_version: str = "1"
    source: SpecSource
    units: SpecUnits
    frame: SpecFrame
    layers: list[SpecLayer]
    walls: list[SpecWall]
    openings: list[SpecOpening]
    rooms: list[SpecRoom]
    units_detected: list[SpecUnit] = Field(default_factory=list)
    annotations: list[SpecAnnotation]
    totals: SpecTotals
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
