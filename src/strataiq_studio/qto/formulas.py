import math
from dataclasses import dataclass

from strataiq_studio.qto.rules import Concrete, ConcreteAssembly, Masonry, Plaster, SlabDesign

F_NET_AREA = "F-NET-AREA"
F_MASONRY = "F-MASONRY-UNITS"
F_MORTAR = "F-MORTAR"
F_PLASTER = "F-PLASTER"
F_DRYWALL = "F-DRYWALL"
F_WET_FINISH = "F-WET-FINISH"
F_CONCRETE = "F-CONCRETE-MIX"
F_STEEL = "F-STEEL"
F_FORMWORK = "F-FORMWORK"
F_SPAN_DEPTH = "F-SPAN-DEPTH"
F_ROOF_TRUE_AREA = "F-ROOF-TRUE-AREA"
F_SCREED = "F-SCREED"


@dataclass(frozen=True)
class MortarQty:
    wet_m3: float
    dry_m3: float
    cement_kg: float
    cement_bags: float
    sand_m3: float


@dataclass(frozen=True)
class ConcreteQty:
    dry_m3: float
    cement_kg: float
    cement_bags: float
    sand_m3: float
    aggregate_m3: float


@dataclass(frozen=True)
class SpanDepth:
    span_m: float
    ratio: float
    modification: float
    required_depth_m: float
    provided_depth_m: float

    @property
    def passes(self) -> bool:
        return self.provided_depth_m >= self.required_depth_m


def opening_deduction(opening_areas: list[float], threshold_sqm: float) -> float:
    """IS 1200 style: openings of 0.1 m2 or less are not deducted, larger ones are deducted in full."""
    return sum(area for area in opening_areas if area > threshold_sqm)


def _mortar(
    wet_m3: float, mix_cement: float, mix_sand: float, dry_factor: float, density: float, bag_kg: float
) -> MortarQty:
    dry = wet_m3 * dry_factor
    cement_m3 = dry * mix_cement / (mix_cement + mix_sand)
    kg = cement_m3 * density
    return MortarQty(wet_m3, dry, kg, kg / bag_kg, dry * mix_sand / (mix_cement + mix_sand))


def masonry(volume_m3: float, rules: Masonry) -> tuple[float, MortarQty]:
    """N = V / V_nominal; wet mortar = V - N * V_actual; dry = wet * factor; cement by the mix ratio."""
    nominal = math.prod(rules.unit.nominal_m)
    actual = math.prod(rules.unit.actual_m)
    units = volume_m3 / nominal
    wet = max(volume_m3 - units * actual, 0.0)
    mix = rules.mortar_mix
    return units, _mortar(
        wet, mix.cement, mix.sand, rules.wet_to_dry_factor, rules.cement_density_kg_m3, rules.cement_bag_kg
    )


def plaster(area_sqm: float, thickness_m: float, rules: Plaster, density: float, bag_kg: float) -> MortarQty:
    mix = rules.mortar_mix
    return _mortar(area_sqm * thickness_m, mix.cement, mix.sand, rules.wet_to_dry_factor, density, bag_kg)


def concrete(volume_m3: float, mix: str, rules: Concrete) -> ConcreteQty:
    parts = rules.mixes[mix]
    total = parts.cement + parts.sand + parts.aggregate
    dry = volume_m3 * rules.dry_volume_factor
    cement_kg = dry * parts.cement / total * rules.cement_density_kg_m3
    return ConcreteQty(
        dry, cement_kg, cement_kg / rules.cement_bag_kg, dry * parts.sand / total, dry * parts.aggregate / total
    )


def steel_kg(volume_m3: float, intensity_kg_m3: float, rules: Concrete) -> float:
    """max(table intensity * V, minimum steel ratio * V * density): never below the IS 456 minimum."""
    return max(volume_m3 * intensity_kg_m3, volume_m3 * rules.min_steel_ratio * rules.steel_density_kg_m3)


def span_depth(
    short_m: float, long_m: float, thickness_m: float, assembly: ConcreteAssembly, rules: SlabDesign
) -> SpanDepth:
    """IS 456 cl. 23.2 / 24.1: d = span / (alpha * beta); beta = min(cap, 1 / (0.225 + 0.00322 fs - 0.625 log10 pt))."""
    two_way = assembly.support != "cantilever" and long_m > 0 and long_m / short_m <= rules.two_way_max_aspect
    ratio = rules.two_way_ratio[assembly.support] if two_way else rules.basic_ratio[assembly.support]
    beta = min(
        rules.modification_cap,
        1.0 / (0.225 + 0.00322 * rules.steel_stress_n_mm2 - 0.625 * math.log10(rules.steel_percentage)),
    )
    provided = thickness_m - rules.cover_m - rules.bar_diameter_m / 2
    return SpanDepth(short_m, ratio, beta, short_m / (ratio * beta), provided)


def roof_true_area(plan_area_sqm: float, slope_deg: float) -> float:
    """A_true = A_plan / cos(theta)."""
    return plan_area_sqm / math.cos(math.radians(slope_deg))


def screed_volume(plan_area_sqm: float, mean_run_m: float, minimum_m: float, slope: float) -> float:
    """V = A * (t_min + slope * mean drainage run)."""
    return plan_area_sqm * (minimum_m + slope * mean_run_m)
