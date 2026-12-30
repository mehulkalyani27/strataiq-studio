import hashlib
from functools import cache
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from strataiq_studio.qto.models import RuleTableRef

RULES_PATH: Final = Path(__file__).parent / "rules" / "qto-in-v1.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Thresholds(_Strict):
    source: str
    min_dimension_m: float
    opening_no_deduction_sqm: float
    geometry_tolerance_m: float
    layer_thickness_tolerance_m: float
    exterior_probe_offset_m: float
    parapet_max_height_m: float
    drywall_max_thickness_m: float
    grade_slab_max_elevation_m: float
    balcony_max_area_sqm: float
    balcony_min_outside_ratio: float
    wet_slab_min_cover_ratio: float
    pitched_min_slope_deg: float


class LayerKeywords(_Strict):
    source: str
    finish: list[str]
    board: list[str]


class WetRooms(_Strict):
    source: str
    keywords: list[str]


class OpeningDefault(_Strict):
    sill_m: float
    head_m: float


class DxfDefaults(_Strict):
    source: str
    storey_height_m: float
    slab_thickness_m: float
    door: OpeningDefault
    window: OpeningDefault


class BrickUnit(_Strict):
    nominal_m: tuple[float, float, float]
    actual_m: tuple[float, float, float]


class MortarMix(_Strict):
    cement: float
    sand: float


class Masonry(_Strict):
    source: str
    unit: BrickUnit
    mortar_mix: MortarMix
    wet_to_dry_factor: float
    cement_density_kg_m3: float
    cement_bag_kg: float


class Plaster(_Strict):
    source: str
    mortar_mix: MortarMix
    wet_to_dry_factor: float
    internal_thickness_m: float
    external_thickness_m: float


class Drywall(_Strict):
    source: str
    board_thickness_m: float
    boards_per_face: int
    stud_spacing_m: float
    track_rows: int


class WetWall(_Strict):
    source: str
    tile_height_m: float
    waterproof_height_m: float


class ConcreteMix(_Strict):
    cement: float
    sand: float
    aggregate: float


class Concrete(_Strict):
    source: str
    dry_volume_factor: float
    mixes: dict[str, ConcreteMix]
    cement_density_kg_m3: float
    cement_bag_kg: float
    min_steel_ratio: float
    steel_density_kg_m3: float


class SlabDesign(_Strict):
    source: str
    basic_ratio: dict[str, float]
    two_way_ratio: dict[str, float]
    two_way_max_aspect: float
    steel_stress_n_mm2: float
    steel_percentage: float
    modification_cap: float
    cover_m: float
    bar_diameter_m: float


class Face(_Strict):
    finish: Literal["plaster_internal", "plaster_external"]


class WallAssembly(_Strict):
    rule: str
    core: Literal["brick_masonry", "gypsum_stud"]
    core_mix: str | None = None
    faces: list[Face]
    wet_face: bool
    coping_depth_m: float | None = None
    coping_mix: str | None = None


class WallAssemblies(_Strict):
    source: str
    exterior_load_bearing: WallAssembly
    interior_partition: WallAssembly
    drywall_stud: WallAssembly
    wet_zone_wall: WallAssembly
    parapet: WallAssembly


class ConcreteAssembly(_Strict):
    rule: str
    mix: str
    steel_kg_m3: float
    support: Literal["cantilever", "simply_supported", "continuous"] = "continuous"
    bed_thickness_m: float | None = None
    hardcore_thickness_m: float | None = None
    sunk_depth_m: float | None = None
    screed_min_thickness_m: float | None = None
    screed_slope: float | None = None
    quadrature_steps: int | None = None
    upstand_height_m: float | None = None
    covering_overlap_factor: float | None = None


class SlabAssemblies(_Strict):
    source: str
    grade_slab: ConcreteAssembly
    suspended_rcc_slab: ConcreteAssembly
    wet_sunken_slab: ConcreteAssembly
    balcony_cantilever_slab: ConcreteAssembly


class RoofAssemblies(_Strict):
    source: str
    flat_rcc_terrace: ConcreteAssembly
    pitched_sloped_roof: ConcreteAssembly


class RuleTable(_Strict):
    id: str
    version: str
    title: str
    notes: str
    thresholds: Thresholds
    layer_keywords: LayerKeywords
    wet_rooms: WetRooms
    dxf_defaults: DxfDefaults
    masonry: Masonry
    plaster: Plaster
    drywall: Drywall
    wet_wall: WetWall
    concrete: Concrete
    slab_design: SlabDesign
    wall_assemblies: WallAssemblies
    slab_assemblies: SlabAssemblies
    roof_assemblies: RoofAssemblies


@cache
def load_rules() -> tuple[RuleTable, RuleTableRef]:
    raw = RULES_PATH.read_bytes()
    table = RuleTable.model_validate(yaml.safe_load(raw))
    return table, RuleTableRef(id=table.id, version=table.version, sha256=hashlib.sha256(raw).hexdigest())
