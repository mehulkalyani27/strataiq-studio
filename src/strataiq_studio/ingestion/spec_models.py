from typing import Any

from pydantic import BaseModel, Field

from strataiq_studio.qto.models import QtoSchedule

Point2 = tuple[float, float]
SPEC_SCHEMA_VERSION = "3"


class SpecSource(BaseModel):
    filename: str
    sha256: str
    format: str
    schema_version: str
    description: str
    converted_from: str | None = None
    originating_application: str | None = None


class SpecUnits(BaseModel):
    """Every length in the spec is metres; `source_length_unit` and `factor_to_m` record what the file declared."""

    length_unit: str = "metre"
    source_length_unit: str
    insunits_code: int | None
    factor_to_m: float
    scale_method: str
    scale_confidence: float
    needs_confirmation: bool
    extent_m: float


class SpecFrame(BaseModel):
    """Coordinate reference: add `datum_xy` / `datum_elevation_m` to a local coordinate to recover the source frame."""

    datum_xy: Point2
    datum_elevation_m: float
    datum_source: str
    coordinate_reference: str
    true_north_deg: float | None
    bounds_min: Point2
    bounds_max: Point2


class SpecContainer(BaseModel):
    """ISO 19650 information-container header for this machine-extracted model."""

    container_id: str
    source_sha256: str
    schema_version: str
    units: str
    datum_origin: tuple[float, float, float]
    coordinate_reference: str
    spec_schema_version: str = SPEC_SCHEMA_VERSION


class SpecSpatialNode(BaseModel):
    ifc_class: str
    name: str
    global_id: str | None


class SpecStorey(BaseModel):
    id: str
    name: str
    global_id: str | None
    elevation_m: float
    height_m: float
    walkable: bool
    floor_number: int | None
    space_ids: list[str]


class SpecSpatialHierarchy(BaseModel):
    """ISO 16739-1 decomposition IfcProject -> IfcSite -> IfcBuilding -> IfcBuildingStorey -> IfcSpace."""

    project: SpecSpatialNode
    site: SpecSpatialNode
    building: SpecSpatialNode
    storeys: list[SpecStorey]
    derived: bool


class SpecElementCount(BaseModel):
    ifc_class: str
    count: int


class SpecLayer(BaseModel):
    name: str
    kind: str
    entities: dict[str, int]


class SpecWall(BaseModel):
    id: str
    storey_id: str
    ifc_class: str
    global_id: str | None
    start: Point2
    end: Point2
    length_m: float
    thickness_m: float
    base_m: float | None
    height_m: float | None
    source: str
    layer: str


class SpecOpening(BaseModel):
    id: str
    storey_id: str
    kind: str
    ifc_class: str
    global_id: str | None
    position: Point2
    width_m: float
    sill_m: float | None
    head_m: float | None
    block: str
    layer: str
    width_source: str
    host_wall_id: str | None


class SpecSlab(BaseModel):
    id: str
    storey_id: str
    global_id: str | None
    name: str
    predefined_type: str
    polygon: list[Point2]
    area_sqm: float
    thickness_m: float
    top_m: float
    slope_deg: float = 0.0


class SpecMaterialLayer(BaseModel):
    name: str
    thickness_m: float


class SpecMaterialSet(BaseModel):
    """IfcMaterialLayerSet of a wall or slab, outermost layer first."""

    global_id: str
    element_id: str | None
    layers: list[SpecMaterialLayer]


class SpecElement(BaseModel):
    id: str
    storey_id: str
    ifc_class: str
    global_id: str | None
    name: str
    footprint: list[Point2]
    base_m: float
    height_m: float


class SpecRoom(BaseModel):
    id: str
    storey_id: str
    ifc_class: str
    global_id: str | None
    name: str
    layer: str
    polygon: list[Point2]
    area_sqm: float
    perimeter_m: float
    height_m: float | None
    centroid: Point2
    unit_id: str | None


class SpecUnit(BaseModel):
    id: str
    storey_id: str
    name: str
    polygon: list[Point2]
    area_sqm: float
    centroid: Point2
    room_ids: list[str]


class SpecAnnotation(BaseModel):
    text: str
    position: Point2
    layer: str


class SpecQuantity(BaseModel):
    global_id: str
    element_id: str | None
    ifc_class: str
    quantity_set: str
    name: str
    value: float
    unit: str


class SpecPropertySet(BaseModel):
    global_id: str
    element_id: str | None
    ifc_class: str
    name: str
    properties: dict[str, str | float | int | bool | None]


class SpecAdjacency(BaseModel):
    """A door or window and the spaces it connects; one room means it opens to the exterior."""

    opening_id: str
    kind: str
    storey_id: str
    room_ids: list[str]


class SpecTotals(BaseModel):
    storey_count: int
    walkable_storey_count: int
    wall_count: int
    wall_length_m: float
    opening_count: int
    slab_count: int
    slab_area_sqm: float
    element_count: int
    room_count: int
    room_area_sqm: float
    unit_count: int
    annotation_count: int
    quantity_count: int
    property_set_count: int


class DrawingSpec(BaseModel):
    """Stage 1 output: everything pure code could extract from the source file, no AI involved."""

    schema_version: str = SPEC_SCHEMA_VERSION
    container: SpecContainer
    source: SpecSource
    units: SpecUnits
    frame: SpecFrame
    spatial: SpecSpatialHierarchy
    element_schedule: list[SpecElementCount]
    layers: list[SpecLayer]
    walls: list[SpecWall]
    openings: list[SpecOpening]
    slabs: list[SpecSlab]
    elements: list[SpecElement]
    rooms: list[SpecRoom]
    units_detected: list[SpecUnit] = Field(default_factory=list)
    annotations: list[SpecAnnotation]
    quantities: list[SpecQuantity]
    property_sets: list[SpecPropertySet]
    material_sets: list[SpecMaterialSet] = Field(default_factory=list)
    topology: list[SpecAdjacency]
    totals: SpecTotals
    qto: QtoSchedule | None = None
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def walkable_storeys(self) -> list[SpecStorey]:
        return sorted((s for s in self.spatial.storeys if s.walkable), key=lambda s: s.floor_number or 0)

    def storey(self, storey_id: str) -> SpecStorey:
        return next(s for s in self.spatial.storeys if s.id == storey_id)
