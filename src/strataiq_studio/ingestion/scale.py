import statistics

from strataiq_studio.ingestion.cad_primitives import Primitives, find_door_swings
from strataiq_studio.tower.models import ScaleInfo, ScaleMethod

INSUNITS_TO_METERS: dict[int, float] = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}
UNIT_NAMES: dict[float, str] = {
    0.001: "millimetres",
    0.01: "centimetres",
    1.0: "metres",
    0.0254: "inches",
    0.3048: "feet",
}
CANDIDATE_FACTORS: tuple[float, ...] = (0.001, 1.0, 0.01, 0.0254, 0.3048)
BUILDING_EXTENT_M = (6.0, 150.0)
DOOR_RADIUS_M = (0.55, 1.3)
MIN_DOOR_ARCS = 2
EXTENT_TRIM_PERCENT = 1.0
EXTENT_WEIGHT = 2.0
DOOR_WEIGHT = 2.0
HEADER_PRIOR = 0.5
HIGH_CONFIDENCE = 0.95
CONTRADICTED_CONFIDENCE = 0.8
GUESSED_CONFIDENCE = 0.45


def structure_extent(prims: Primitives) -> float:
    """Longest side of the drawing's bulk, ignoring far outliers such as a stray detail or title block."""
    if not prims.segments:
        return 0.0
    xs = sorted((s.a[0] + s.b[0]) / 2 for s in prims.segments)
    ys = sorted((s.a[1] + s.b[1]) / 2 for s in prims.segments)
    low = int(len(xs) * EXTENT_TRIM_PERCENT / 100)
    high = max(low + 1, len(xs) - low) - 1
    return float(max(xs[high] - xs[low], ys[high] - ys[low]))


def _door_swing_radius(prims: Primitives) -> float | None:
    radii = [swing.radius for swing in find_door_swings(prims)]
    return statistics.median(radii) if len(radii) >= MIN_DOOR_ARCS else None


def _score(factor: float, extent: float, door_radius: float | None, header_factor: float | None) -> float:
    score = EXTENT_WEIGHT if BUILDING_EXTENT_M[0] <= extent * factor <= BUILDING_EXTENT_M[1] else 0.0
    if door_radius is not None and DOOR_RADIUS_M[0] <= door_radius * factor <= DOOR_RADIUS_M[1]:
        score += DOOR_WEIGHT
    return score + (HEADER_PRIOR if factor == header_factor else 0.0)


def detect_scale(header_units: int, prims: Primitives, overall_length_m: float | None) -> tuple[ScaleInfo, list[str]]:
    """Meters per drawing unit from the header, cross-checked against the geometry's own plausible dimensions."""
    extent = structure_extent(prims)
    if overall_length_m and extent > 0:
        info = ScaleInfo(
            factor_to_m=overall_length_m / extent,
            method=ScaleMethod.USER_LENGTH,
            confidence=1.0,
            needs_confirmation=False,
        )
        return info, []
    header_factor = INSUNITS_TO_METERS.get(header_units)
    door_radius = _door_swing_radius(prims)
    candidates = list(dict.fromkeys(([header_factor] if header_factor else []) + list(CANDIDATE_FACTORS)))
    scored = [(_score(f, extent, door_radius, header_factor), f) for f in candidates]
    best_score = max(score for score, _ in scored)
    best = [f for score, f in scored if score == best_score]
    factor = best[0]
    agrees = header_factor is not None and factor == header_factor
    notes: list[str] = []
    if header_factor is not None and not agrees:
        notes.append(
            f"the header says {UNIT_NAMES.get(header_factor, 'unknown units')} but the geometry only makes sense in "
            f"{UNIT_NAMES.get(factor, 'unknown units')}; the geometry was trusted"
        )
    if best_score >= EXTENT_WEIGHT and len(best) == 1:
        confidence = (
            HIGH_CONFIDENCE if agrees and best_score >= EXTENT_WEIGHT + DOOR_WEIGHT else CONTRADICTED_CONFIDENCE
        )
        method = ScaleMethod.HEADER if agrees else ScaleMethod.INFERRED
        return ScaleInfo(factor_to_m=factor, method=method, confidence=confidence, needs_confirmation=False), notes
    if best_score >= EXTENT_WEIGHT:
        return ScaleInfo(
            factor_to_m=factor, method=ScaleMethod.INFERRED, confidence=GUESSED_CONFIDENCE, needs_confirmation=True
        ), notes
    return ScaleInfo(factor_to_m=factor, method=ScaleMethod.ASSUMED, confidence=0.1, needs_confirmation=True), notes
