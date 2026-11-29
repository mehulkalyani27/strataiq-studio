from collections.abc import Mapping

from strataiq_studio.agents.models import CriticReport
from strataiq_studio.agents.personas import (
    LIGHTING_DIRECTOR,
    MATERIAL_SPECIFIER,
    REQUIRED_MATERIAL_TARGETS,
    SPATIAL_ARCHITECT,
    STAGING_SPECIALIST,
)
from strataiq_studio.code_mode.catalog import FURNISHABLE_ROOM_TYPES, room_type_of
from strataiq_studio.constants import CRITIC_APPROVAL_THRESHOLD
from strataiq_studio.models import FloorPlan, HitlOverridePatch

MIN_TOUR_STOPS = 2
SPAWN_ID = "spawn"


def score_design(patch: HitlOverridePatch, floorplan: FloorPlan, rejection_counts: Mapping[str, int]) -> CriticReport:
    """Deterministic audit of room coverage and compliance against the brief's required surfaces."""
    tour_stops = [waypoint for waypoint in patch.camera_waypoints if waypoint.id != SPAWN_ID]
    has_spawn = any(waypoint.id == SPAWN_ID for waypoint in patch.camera_waypoints)
    spatial = 0.5 * has_spawn + 0.5 * min(1.0, len(tour_stops) / MIN_TOUR_STOPS)

    bound = {(binding.anchor.semantic_path, binding.surface_class) for binding in patch.material_bindings}
    covered = sum(1 for target in REQUIRED_MATERIAL_TARGETS if target in bound)
    material = covered / len(REQUIRED_MATERIAL_TARGETS)

    lighting = 1.0 if patch.lighting_rig is not None else 0.0

    furnishable = [
        room.id
        for level in floorplan.levels
        for room in level.rooms
        if room_type_of(room.name) in FURNISHABLE_ROOM_TYPES
    ]
    staged_rooms = {asset.room_id for asset in patch.staging_assets}
    staging = (
        1.0 if not furnishable else sum(1 for room_id in furnishable if room_id in staged_rooms) / len(furnishable)
    )

    scores = {
        SPATIAL_ARCHITECT: round(spatial, 3),
        MATERIAL_SPECIFIER: round(material, 3),
        LIGHTING_DIRECTOR: round(lighting, 3),
        STAGING_SPECIALIST: round(staging, 3),
    }
    notes = {
        SPATIAL_ARCHITECT: f"spawn={'yes' if has_spawn else 'missing'}, tour stops={len(tour_stops)}/{MIN_TOUR_STOPS}",
        MATERIAL_SPECIFIER: f"required surfaces bound {covered}/{len(REQUIRED_MATERIAL_TARGETS)}",
        LIGHTING_DIRECTOR: "lighting rig set" if lighting else "lighting rig missing",
        STAGING_SPECIALIST: f"furnished {len(staged_rooms & set(furnishable))}/{len(furnishable)} furnishable rooms",
    }
    for persona_id, count in rejection_counts.items():
        if persona_id in notes and count:
            notes[persona_id] += f"; {count} guardrail rejections during the run"
    overall = round(sum(scores.values()) / len(scores), 3)
    lowest = min(scores, key=lambda persona_id: scores[persona_id])
    return CriticReport(
        overall=overall,
        scores=scores,
        notes=notes,
        approved=overall >= CRITIC_APPROVAL_THRESHOLD,
        lowest_persona=lowest,
    )
