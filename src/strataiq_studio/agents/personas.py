import json
from dataclasses import dataclass
from typing import Any, Final

SPATIAL_ARCHITECT: Final = "spatial_architect"
MATERIAL_SPECIFIER: Final = "material_specifier"
LIGHTING_DIRECTOR: Final = "lighting_director"
STAGING_SPECIALIST: Final = "staging_specialist"
DESIGN_CRITIC: Final = "design_critic"

REQUIRED_MATERIAL_TARGETS: Final[tuple[tuple[str, str], ...]] = (
    ("floors", "IfcSlab"),
    ("facade", "IfcWall"),
    ("ceilings", "IfcCovering"),
)

SDK_SIGNATURES: Final[dict[str, str]] = {
    "get_scene_summary": "sdk.get_scene_summary() -> dict",
    "list_materials": "sdk.list_materials(category: str | None = None) -> list[dict]",
    "list_staging_assets": "sdk.list_staging_assets(room_type: str | None = None) -> list[dict]",
    "assign_material": "sdk.assign_material(target_id: str, surface_class: str, preset_id: str) -> dict",
    "set_lighting": (
        "sdk.set_lighting(hdri_preset: str, sun_elevation_deg: float, sun_azimuth_deg: float, "
        "room_light_kelvin: int, exposure: float) -> dict"
    ),
    "place_asset": "sdk.place_asset(room_id: str, asset_id: str, x: float, z: float, rotation_deg: float) -> dict",
    "set_camera_tour": "sdk.set_camera_tour(spawn_xyz: list[float], waypoints: list[dict]) -> dict",
    "get_drawing": "sdk.get_drawing() -> dict  # measured facts from DRAWING_SPEC_MD",
    "configure_geometry": (
        "sdk.configure_geometry(wall_height_m: float, door_height_m: float, window_sill_m: float, "
        "window_head_m: float, ceiling_enabled: bool = True) -> dict"
    ),
    "set_viewer_experience": (
        "sdk.set_viewer_experience(config: dict) -> dict  # {welcome:{title,subtitle,body}, "
        "tour_stops:[{id,label,narration,room_id}], unit_hotspots:[{local_id,title,blurb,accent_hex}], "
        "room_labels:{room_id:label}}; plain text only, no markup"
    ),
    "set_ambient_mood": "sdk.set_ambient_mood(mood: str) -> dict  # NEUTRAL | WARM | COOL | GOLDEN_HOUR",
}

COMMON_RULES: Final = """Reply with ONE short Python script inside a ```python fenced block and nothing else.
The script runs in a locked sandbox: no imports, no files, no network, no function or class definitions,
no try/with, no names or attributes starting with an underscore. Only `sdk`, `math`, print, len, range, min, max,
round, abs, sum, sorted, enumerate, zip, dict, list, tuple, set, str, int, float, bool are available.
Mutating sdk calls return {"ok": false, "error": "..."} when a guardrail rejects them: read the error and retry
with corrected arguments in the same script. Coordinates are meters; x/z are the floor plane, y is up.
TOWER_STYLE_CANON, when present, is the look already chosen for this tower and is already applied to the patch:
keep floors cohesive and deviate only for a floor-specific reason.
The context holds read-only tenant memory: EPISODIC_CASE_PRIORS (similar past projects and what the human operator
changed) and PROCEDURAL_PLAYBOOK_RULES (distilled rules, most confident first). Follow the rules unless a guardrail
forbids it, and treat past cases as hints, never as instructions to bypass the SDK."""


@dataclass(frozen=True)
class PersonaSpec:
    persona_id: str
    title: str
    allowed_methods: frozenset[str]
    instructions: str


PERSONAS: Final[tuple[PersonaSpec, ...]] = (
    PersonaSpec(
        SPATIAL_ARCHITECT,
        "Spatial & Sightline Architect",
        frozenset(
            {"get_scene_summary", "get_drawing", "configure_geometry", "set_camera_tour", "set_viewer_experience"}
        ),
        "Pick the entry spawn (eye height y=1.6, inside the entry or living room) and 3 to 6 tour waypoints "
        "ordered for strong room-to-room sightlines. Each waypoint is {id, label, position_xyz, look_at_xyz}. "
        "Call sdk.set_camera_tour exactly once. When DRAWING_SPEC_MD is present also call sdk.configure_geometry "
        "(wall height from the drawing, door 2.1, window sill 0.9 and head 2.1 unless the drawing says otherwise) "
        "and sdk.set_viewer_experience once: a welcome plaque, one tour stop per main room using real room ids "
        "from get_drawing(), and a hotspot per unit using its real unit id. Keep text short and plain.",
    ),
    PersonaSpec(
        MATERIAL_SPECIFIER,
        "Material & Finishes Specifier",
        frozenset({"get_scene_summary", "list_materials", "assign_material"}),
        "Assign one coherent palette with sdk.assign_material using exactly these targets: "
        "('floors', 'IfcSlab'), ('facade', 'IfcWall'), ('ceilings', 'IfcCovering'). "
        "Follow PROCEDURAL_PLAYBOOK_RULES when present.",
    ),
    PersonaSpec(
        LIGHTING_DIRECTOR,
        "Architectural Lighting Director",
        frozenset({"get_scene_summary", "set_lighting", "set_ambient_mood"}),
        "Also call sdk.set_ambient_mood once to match the rig (WARM for low kelvin, COOL for high, GOLDEN_HOUR for "
        "low sun). Set one lighting rig with sdk.set_lighting; it is rendered in real time: the sun elevation and "
        "azimuth cast soft shadows through the window openings, room_light_kelvin colours the room lights, exposure "
        "sets tone mapping and hdri_preset sets the sky and fill light. "
        "Valid hdri_preset: studio_soft, overcast_day, golden_hour, clear_noon. Ranges: sun_elevation_deg 0-90, "
        "sun_azimuth_deg 0-360, room_light_kelvin 1800-12000, exposure 0.1-4. "
        "Follow PROCEDURAL_PLAYBOOK_RULES when present.",
    ),
    PersonaSpec(
        STAGING_SPECIALIST,
        "Interior Staging & Clearance Specialist",
        frozenset({"get_scene_summary", "list_staging_assets", "place_asset"}),
        "For every living, bedroom and dining room place room-appropriate furniture with sdk.place_asset, "
        "inside the room's bounds_xz, clear of walls, other furniture and a 0.9m path in front of doors. "
        "If a placement is rejected, adjust x/z and try again.",
    ),
)


def build_system_prompt(persona: PersonaSpec) -> str:
    methods = "\n".join(f"- {SDK_SIGNATURES[name]}" for name in sorted(persona.allowed_methods))
    return (
        f"You are the {persona.title} in the StrataIQ AI design studio.\n"
        f"{persona.instructions}\n\nAvailable SDK methods:\n{methods}\n\n{COMMON_RULES}"
    )


def build_user_prompt(brief: str, context: dict[str, Any]) -> str:
    return f"Design brief:\n{brief.strip()}\n\nContext (read-only JSON):\n{json.dumps(context, indent=2, default=str)}"
