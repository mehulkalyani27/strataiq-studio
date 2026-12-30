from dataclasses import dataclass, field
from typing import Any

from strataiq_studio.models import FloorPlan
from strataiq_studio.tower.models import ScaleInfo

Point2 = tuple[float, float]
PropertyValue = str | float | int | bool | None


@dataclass(frozen=True)
class UnitPolygon:
    name: str
    polygon: list[Point2]
    storey_id: str


@dataclass(frozen=True)
class SpatialNode:
    name: str
    global_id: str | None


@dataclass(frozen=True)
class StoreyInfo:
    """An IfcBuildingStorey; `walkable` storeys (with spaces and walls) become floors of the showcase."""

    id: str
    name: str
    elevation_m: float
    height_m: float
    global_id: str | None
    walkable: bool


@dataclass(frozen=True)
class SpatialInfo:
    """ISO 16739-1 spatial hierarchy: IfcProject -> IfcSite -> IfcBuilding -> IfcBuildingStorey -> IfcSpace."""

    project: SpatialNode
    site: SpatialNode
    building: SpatialNode
    storeys: list[StoreyInfo]
    derived: bool


@dataclass(frozen=True)
class SlabInfo:
    storey_id: str
    polygon: list[Point2]
    thickness_m: float
    top_m: float
    global_id: str | None
    name: str
    predefined_type: str
    slope_deg: float = 0.0


@dataclass(frozen=True)
class MaterialLayerInfo:
    name: str
    thickness_m: float


@dataclass(frozen=True)
class ElementInfo:
    """A stair, column or curtain wall kept as an oriented footprint with a base and a height above its storey."""

    ifc_class: str
    storey_id: str
    footprint: list[Point2]
    base_m: float
    height_m: float
    global_id: str | None
    name: str


@dataclass(frozen=True)
class QuantityInfo:
    global_id: str
    ifc_class: str
    quantity_set: str
    name: str
    value: float
    unit: str


@dataclass(frozen=True)
class PropertySetInfo:
    global_id: str
    ifc_class: str
    name: str
    properties: dict[str, PropertyValue]


@dataclass
class ParsedDrawing:
    """Parser output for any approved source: one plan level per walkable storey, in metres, not yet rebased.

    The `*_meta` lists run parallel to the walls, openings and rooms of `plan.levels`, in level order.
    """

    plan: FloorPlan
    unit_polygons: list[UnitPolygon]
    scale: ScaleInfo
    extent_m: float
    source_format: str
    spatial: SpatialInfo
    length_unit: str
    notes: list[str] = field(default_factory=list)
    wall_meta: list[dict[str, Any]] = field(default_factory=list)
    opening_meta: list[dict[str, Any]] = field(default_factory=list)
    room_meta: list[dict[str, Any]] = field(default_factory=list)
    annotations: list[tuple[Point2, str, str]] = field(default_factory=list)
    layers: list[dict[str, Any]] = field(default_factory=list)
    header_units: int | None = None
    warnings: list[str] = field(default_factory=list)
    slabs: list[SlabInfo] = field(default_factory=list)
    elements: list[ElementInfo] = field(default_factory=list)
    quantities: list[QuantityInfo] = field(default_factory=list)
    property_sets: list[PropertySetInfo] = field(default_factory=list)
    material_layers: dict[str, list[MaterialLayerInfo]] = field(default_factory=dict)
    coordinate_reference: str = "LOCAL_ENGINEERING"
    true_north_deg: float | None = None
    originating_application: str | None = None
