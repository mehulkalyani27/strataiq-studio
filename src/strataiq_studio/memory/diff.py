import math
from dataclasses import dataclass, field
from typing import Any

from strataiq_studio.constants import (
    ELEVATION_TOLERANCE_DEG,
    EXPOSURE_TOLERANCE,
    KELVIN_TOLERANCE,
    REPOSITION_TOLERANCE_M,
)
from strataiq_studio.lineage.tracker import sha256_json
from strataiq_studio.memory.models import HumanFeedback, MaterialSwap
from strataiq_studio.models import HitlOverridePatch


@dataclass
class _Tally:
    summary: list[str] = field(default_factory=list)
    decisions: int = 0
    kept: int = 0

    def decide(self, *, kept: bool, note: str | None = None) -> None:
        self.decisions += 1
        self.kept += int(kept)
        if not kept and note:
            self.summary.append(note)


def _diff_materials(ai: HitlOverridePatch, human: HitlOverridePatch, tally: _Tally) -> list[MaterialSwap]:
    swaps: list[MaterialSwap] = []
    human_by_target = {b.anchor.semantic_path: b for b in human.material_bindings}
    for binding in ai.material_bindings:
        chosen = human_by_target.get(binding.anchor.semantic_path)
        same = chosen is None or chosen.preset_id == binding.preset_id
        target = binding.anchor.semantic_path or ""
        note = f"material {target}: {binding.preset_id} -> {chosen.preset_id}" if chosen else None
        tally.decide(kept=same, note=note)
        if not same and chosen is not None:
            swaps.append(
                MaterialSwap(
                    target=target, surface_class=binding.surface_class,
                    from_preset=binding.preset_id, to_preset=chosen.preset_id,
                )
            )  # fmt: skip
    return swaps


def _diff_lighting(
    ai: HitlOverridePatch, human: HitlOverridePatch, tally: _Tally
) -> tuple[dict[str, float | str], dict[str, Any] | None]:
    ai_rig, human_rig = ai.lighting_rig, human.lighting_rig
    if not (ai_rig and human_rig):
        return {}, None
    exposure_delta = round(human_rig.exposure - ai_rig.exposure, 4)
    kelvin_delta = human_rig.room_light_kelvin - ai_rig.room_light_kelvin
    elevation_delta = round(human_rig.sun_elevation_deg - ai_rig.sun_elevation_deg, 4)
    adjustments: dict[str, float | str] = {
        "exposure_delta": exposure_delta,
        "kelvin_delta": float(kelvin_delta),
        "sun_elevation_delta": elevation_delta,
        "final_exposure": human_rig.exposure,
    }
    hdri_same = ai_rig.hdri_preset == human_rig.hdri_preset
    if not hdri_same:
        adjustments["hdri_from"], adjustments["hdri_to"] = ai_rig.hdri_preset, human_rig.hdri_preset
    tally.decide(kept=hdri_same, note=f"hdri {ai_rig.hdri_preset} -> {human_rig.hdri_preset}")
    tally.decide(kept=abs(exposure_delta) <= EXPOSURE_TOLERANCE, note=f"exposure {exposure_delta:+.2f}")
    tally.decide(kept=abs(kelvin_delta) <= KELVIN_TOLERANCE, note=f"warmth {kelvin_delta:+d} K")
    tally.decide(kept=abs(elevation_delta) <= ELEVATION_TOLERANCE_DEG, note=f"sun elevation {elevation_delta:+.0f} deg")
    return adjustments, human_rig.model_dump(mode="json", exclude={"persona_id", "lineage_step_id"})


def _diff_assets(ai: HitlOverridePatch, human: HitlOverridePatch, tally: _Tally) -> list[dict[str, Any]]:
    repositions: list[dict[str, Any]] = []
    remaining = list(human.staging_assets)
    for asset in ai.staging_assets:
        match = next((c for c in remaining if (c.room_id, c.asset_id) == (asset.room_id, asset.asset_id)), None)
        if match is None:
            tally.decide(kept=False, note=f"asset removed: {asset.asset_id}")
            continue
        remaining.remove(match)
        distance = math.dist(asset.position_xz, match.position_xz)
        moved = distance > REPOSITION_TOLERANCE_M
        tally.decide(kept=not moved, note=f"asset {asset.asset_id} moved {distance:.2f} m")
        if moved:
            repositions.append(
                {
                    "asset_id": asset.asset_id,
                    "room_id": asset.room_id,
                    "from_xz": list(asset.position_xz),
                    "to_xz": list(match.position_xz),
                    "distance_m": round(distance, 3),
                }
            )
    return repositions


def diff_patches(
    ai_patch: HitlOverridePatch, human_patch: HitlOverridePatch, *, approved: bool, operator_id: str | None
) -> HumanFeedback:
    """Deterministic comparison of what the AI proposed with what the operator approved."""
    tally = _Tally()
    swaps = _diff_materials(ai_patch, human_patch, tally)
    adjustments, final_lighting = _diff_lighting(ai_patch, human_patch, tally)
    repositions = _diff_assets(ai_patch, human_patch, tally)
    feedback = HumanFeedback(
        approved=approved,
        human_diff_summary=tally.summary,
        material_swaps=swaps,
        lighting_adjustments=adjustments,
        asset_repositions=repositions,
        final_lighting=final_lighting,
        operator_id=operator_id,
        decisions=tally.decisions,
        decisions_kept=tally.kept,
        acceptance_rate=round(tally.kept / tally.decisions, 4) if tally.decisions else 1.0,
    )
    feedback.diff_sha256 = sha256_json(feedback.model_dump(mode="json", exclude={"diff_sha256", "operator_id"}))
    return feedback
