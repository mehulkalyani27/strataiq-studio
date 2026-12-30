from dataclasses import dataclass

from shapely.geometry import Polygon

from strataiq_studio.qto.models import Basis
from strataiq_studio.qto.rules import RuleTable

WALL_CLASSES = ("exterior_load_bearing", "interior_partition", "drywall_stud", "wet_zone_wall", "parapet")
SLAB_CLASSES = ("grade_slab", "suspended_rcc_slab", "wet_sunken_slab", "balcony_cantilever_slab")
ROOF_CLASSES = ("flat_rcc_terrace", "pitched_sloped_roof")


@dataclass(frozen=True)
class Classification:
    label: str
    rule_id: str
    basis: Basis


@dataclass(frozen=True)
class WallFacts:
    height_m: float
    thickness_m: float
    is_external: bool | None
    layer_names: tuple[str, ...]
    sides_inside: tuple[int, int]
    touches_wet_room: bool
    storey_has_roof: bool


@dataclass(frozen=True)
class SlabFacts:
    predefined_type: str
    name: str
    storey_elevation_m: float
    slope_deg: float
    polygon: Polygon
    building_footprint: Polygon | None
    wet_cover_ratio: float


def has_keyword(names: tuple[str, ...] | list[str], keywords: list[str]) -> bool:
    return any(keyword in name.lower() for name in names for keyword in keywords)


def is_wet_room(name: str, rules: RuleTable) -> bool:
    tokens = {token for token in name.lower().replace("-", " ").replace("_", " ").split() if token}
    return bool(tokens & set(rules.wet_rooms.keywords))


def classify_wall(facts: WallFacts, rules: RuleTable) -> Classification:
    """Decision tree, first match wins: W-PARAPET, W-EXT, W-DRY, W-WET, W-INT."""
    limits = rules.thresholds
    if facts.storey_has_roof and facts.height_m <= limits.parapet_max_height_m:
        return Classification("parapet", "W-PARAPET", "MEASURED")
    if facts.is_external is True:
        return Classification("exterior_load_bearing", "W-EXT", "EXPLICIT_IFC")
    if facts.is_external is None and sum(facts.sides_inside) == 1:
        return Classification("exterior_load_bearing", "W-EXT", "MEASURED")
    if has_keyword(facts.layer_names, rules.layer_keywords.board):
        return Classification("drywall_stud", "W-DRY", "EXPLICIT_IFC")
    if facts.thickness_m <= limits.drywall_max_thickness_m:
        return Classification("drywall_stud", "W-DRY", "MEASURED")
    if facts.touches_wet_room:
        return Classification("wet_zone_wall", "W-WET", "MEASURED")
    basis: Basis = "MEASURED" if sum(facts.sides_inside) == 2 or facts.is_external is False else "DEFAULT_CONST"
    return Classification("interior_partition", "W-INT", basis)


def classify_slab(facts: SlabFacts, rules: RuleTable) -> tuple[str, Classification]:
    """Returns (kind, classification). Decision tree: S-ROOF, S-GRD, S-BAL, S-WET, S-SUS."""
    limits = rules.thresholds
    if facts.predefined_type == "ROOF":
        pitched = facts.slope_deg > limits.pitched_min_slope_deg
        label, rule = ("pitched_sloped_roof", "R-PITCH") if pitched else ("flat_rcc_terrace", "R-FLAT")
        return "roof", Classification(label, rule, "MEASURED")
    if facts.predefined_type == "BASESLAB" or facts.storey_elevation_m <= limits.grade_slab_max_elevation_m:
        return "slab", Classification("grade_slab", "S-GRD", "MEASURED")
    footprint = facts.building_footprint
    if footprint is not None and 0 < facts.polygon.area <= limits.balcony_max_area_sqm:
        outside = 1 - facts.polygon.intersection(footprint).area / facts.polygon.area
        if outside >= limits.balcony_min_outside_ratio:
            return "slab", Classification("balcony_cantilever_slab", "S-BAL", "MEASURED")
    if facts.wet_cover_ratio >= limits.wet_slab_min_cover_ratio:
        return "slab", Classification("wet_sunken_slab", "S-WET", "MEASURED")
    return "slab", Classification("suspended_rcc_slab", "S-SUS", "MEASURED")
