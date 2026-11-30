import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from strataiq_studio.errors import GuardrailViolationError
from strataiq_studio.geometry.viewer_config import AmbientMood
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.models import LightingRig

Vec3 = tuple[float, float, float]

MAX_INTERIOR_LIGHTS = 8
SHADOW_MAP_SIZE = 2048
SHADOW_MARGIN_M = 2.0
SHADOW_BIAS = -0.0005
SHADOW_NORMAL_BIAS = 0.04
AO_RADIUS_M = 0.5
AO_INTENSITY = 1.0
SUN_BASE_INTENSITY = 3.2
SUN_COOLEST_K = 6500.0
SUN_WARMEST_K = 2200.0
SUN_WARM_UNTIL_DEG = 60.0
ROOM_LIGHT_HEIGHT_BELOW_CEILING_M = 0.35
ROOM_LIGHT_BASE_CD = 8.0
ROOM_LIGHT_CD_PER_SQM = 1.4
ROOM_LIGHT_MIN_CD = 10.0
ROOM_LIGHT_MAX_CD = 40.0
ROOM_LIGHT_REACH_BASE_M = 3.0
ROOM_LIGHT_REACH_PER_SQRT_SQM = 2.0
UNIT_COLOUR_STEPS = 255.0


class SkyPreset(BaseModel):
    model_config = ConfigDict(frozen=True)

    background: str
    hemisphere_sky: str
    hemisphere_ground: str
    hemisphere_intensity: float
    environment_intensity: float
    sun_multiplier: float


SKY_PRESETS: dict[str, SkyPreset] = {
    "studio_soft": SkyPreset(
        background="#eef1f6",
        hemisphere_sky="#dfe6f2",
        hemisphere_ground="#d8d2c6",
        hemisphere_intensity=0.6,
        environment_intensity=0.65,
        sun_multiplier=0.7,
    ),
    "overcast_day": SkyPreset(
        background="#dfe4ea",
        hemisphere_sky="#cfd8e3",
        hemisphere_ground="#bdb8ae",
        hemisphere_intensity=0.85,
        environment_intensity=0.8,
        sun_multiplier=0.25,
    ),
    "golden_hour": SkyPreset(
        background="#f4dcb8",
        hemisphere_sky="#f6d9b0",
        hemisphere_ground="#b9a58c",
        hemisphere_intensity=0.5,
        environment_intensity=0.55,
        sun_multiplier=1.0,
    ),
    "clear_noon": SkyPreset(
        background="#dbe9fb",
        hemisphere_sky="#cfe3ff",
        hemisphere_ground="#cfc7b8",
        hemisphere_intensity=0.55,
        environment_intensity=0.7,
        sun_multiplier=1.15,
    ),
}

MOOD_TINTS: dict[AmbientMood, tuple[str, float]] = {
    AmbientMood.NEUTRAL: ("#ffffff", 0.0),
    AmbientMood.WARM: ("#ffd9a8", 0.18),
    AmbientMood.COOL: ("#bcd7ff", 0.18),
    AmbientMood.GOLDEN_HOUR: ("#ffc27a", 0.25),
}


class RigInputs(BaseModel):
    model_config = ConfigDict(frozen=True)

    hdri_preset: str
    sun_elevation_deg: float
    sun_azimuth_deg: float
    room_light_kelvin: int
    exposure: float


class Sun(BaseModel):
    model_config = ConfigDict(frozen=True)

    direction: Vec3
    color: str
    intensity: float


class Sky(BaseModel):
    model_config = ConfigDict(frozen=True)

    background: str
    hemisphere_sky: str
    hemisphere_ground: str
    hemisphere_intensity: float
    environment_intensity: float


class InteriorLight(BaseModel):
    model_config = ConfigDict(frozen=True)

    position: Vec3
    color: str
    intensity: float
    distance: float


class Shadow(BaseModel):
    model_config = ConfigDict(frozen=True)

    center: Vec3
    radius: float
    map_size: int
    bias: float
    normal_bias: float


class AmbientOcclusion(BaseModel):
    model_config = ConfigDict(frozen=True)

    enabled: bool
    radius: float
    intensity: float


class LightingSpec(BaseModel):
    """Concrete, renderer-ready lighting derived from the design rig; every viewer applies these numbers as given."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal["1"] = "1"
    rig: RigInputs
    mood: AmbientMood
    sun: Sun
    sky: Sky
    exposure: float
    interior_lights: list[InteriorLight] = Field(default_factory=list)
    shadow: Shadow
    ao: AmbientOcclusion


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def hex_to_rgb(value: str) -> tuple[float, float, float]:
    return (
        int(value[1:3], 16) / UNIT_COLOUR_STEPS,
        int(value[3:5], 16) / UNIT_COLOUR_STEPS,
        int(value[5:7], 16) / UNIT_COLOUR_STEPS,
    )


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{round(_clamp(channel, 0.0, 1.0) * UNIT_COLOUR_STEPS):02x}" for channel in rgb)


def mix_hex(base: str, target: str, amount: float) -> str:
    (ar, ag, ab), (br, bg, bb) = hex_to_rgb(base), hex_to_rgb(target)
    return rgb_to_hex((ar + (br - ar) * amount, ag + (bg - ag) * amount, ab + (bb - ab) * amount))


def kelvin_to_hex(kelvin: float) -> str:
    """Same formula as the frontend's `kelvinToColor` (Tanner Helland), so HITL edits and baked specs agree."""
    temp = kelvin / 100
    red = 255.0 if temp <= 66 else 329.698727446 * (temp - 60) ** -0.1332047592  # noqa: PLR2004
    green = (
        99.4708025861 * math.log(temp) - 161.1195681661 if temp <= 66 else 288.1221695283 * (temp - 60) ** -0.0755148492  # noqa: PLR2004
    )
    if temp >= 66:  # noqa: PLR2004
        blue = 255.0
    elif temp <= 19:  # noqa: PLR2004
        blue = 0.0
    else:
        blue = 138.5177312231 * math.log(temp - 10) - 305.0447927307
    return rgb_to_hex((_clamp(red, 0, 255) / 255, _clamp(green, 0, 255) / 255, _clamp(blue, 0, 255) / 255))


def sun_direction(elevation_deg: float, azimuth_deg: float) -> Vec3:
    """Unit vector towards the sun; azimuth 180 deg is +z, matching the viewers' `sunPosition`."""
    elevation, azimuth = math.radians(elevation_deg), math.radians(azimuth_deg)
    return (
        round(math.cos(elevation) * math.sin(azimuth), 6),
        round(math.sin(elevation), 6),
        round(-math.cos(elevation) * math.cos(azimuth), 6),
    )


def sun_kelvin(elevation_deg: float) -> float:
    warmth = float((_clamp(elevation_deg, 0.0, SUN_WARM_UNTIL_DEG) / SUN_WARM_UNTIL_DEG) ** 0.6)
    return SUN_WARMEST_K + (SUN_COOLEST_K - SUN_WARMEST_K) * warmth


def sun_intensity(elevation_deg: float, preset: SkyPreset) -> float:
    return round(SUN_BASE_INTENSITY * preset.sun_multiplier * (0.35 + 0.65 * math.sin(math.radians(elevation_deg))), 4)


def preset_for(name: str) -> SkyPreset:
    preset = SKY_PRESETS.get(name)
    if preset is None:
        raise GuardrailViolationError("LIGHTING_PRESET", f"unknown HDRI preset '{name}'")
    return preset


def apply_rig(rig: RigInputs, mood: AmbientMood) -> tuple[Sun, Sky, float]:
    """The part of the spec that follows the rig; the frontend mirrors exactly this function for live HITL edits."""
    preset = preset_for(rig.hdri_preset)
    tint, amount = MOOD_TINTS[mood]
    sun = Sun(
        direction=sun_direction(rig.sun_elevation_deg, rig.sun_azimuth_deg),
        color=kelvin_to_hex(sun_kelvin(rig.sun_elevation_deg)),
        intensity=sun_intensity(rig.sun_elevation_deg, preset),
    )
    sky = Sky(
        background=mix_hex(preset.background, tint, amount),
        hemisphere_sky=mix_hex(preset.hemisphere_sky, tint, amount),
        hemisphere_ground=preset.hemisphere_ground,
        hemisphere_intensity=preset.hemisphere_intensity,
        environment_intensity=preset.environment_intensity,
    )
    return sun, sky, rig.exposure


def interior_lights(spec: DrawingSpec, rig: RigInputs, wall_height_m: float) -> list[InteriorLight]:
    """Lights for the entry storey's largest rooms, relative to that storey's floor; viewers move them per floor."""
    color = kelvin_to_hex(rig.room_light_kelvin)
    entry = spec.walkable_storeys()[0].id
    candidates = [room for room in spec.rooms if room.storey_id == entry]
    rooms = sorted(candidates, key=lambda room: (-room.area_sqm, room.id))[:MAX_INTERIOR_LIGHTS]
    return [
        InteriorLight(
            position=(
                round(room.centroid[0], 3),
                round((room.height_m or wall_height_m) - ROOM_LIGHT_HEIGHT_BELOW_CEILING_M, 3),
                round(room.centroid[1], 3),
            ),
            color=color,
            intensity=round(
                _clamp(
                    ROOM_LIGHT_BASE_CD + ROOM_LIGHT_CD_PER_SQM * room.area_sqm, ROOM_LIGHT_MIN_CD, ROOM_LIGHT_MAX_CD
                ),
                3,
            ),
            distance=round(ROOM_LIGHT_REACH_BASE_M + ROOM_LIGHT_REACH_PER_SQRT_SQM * math.sqrt(room.area_sqm), 3),
        )
        for room in rooms
    ]


def resolve_lighting(
    rig: LightingRig,
    mood: AmbientMood,
    spec: DrawingSpec,
    bounds: tuple[Vec3, Vec3],
    wall_height_m: float,
) -> LightingSpec:
    inputs = RigInputs(
        hdri_preset=rig.hdri_preset,
        sun_elevation_deg=rig.sun_elevation_deg,
        sun_azimuth_deg=rig.sun_azimuth_deg,
        room_light_kelvin=rig.room_light_kelvin,
        exposure=rig.exposure,
    )
    sun, sky, exposure = apply_rig(inputs, mood)
    bounds_min, bounds_max = bounds
    centre = (
        (bounds_min[0] + bounds_max[0]) / 2,
        (bounds_min[1] + bounds_max[1]) / 2,
        (bounds_min[2] + bounds_max[2]) / 2,
    )
    radius = math.dist(bounds_min, bounds_max) / 2 + SHADOW_MARGIN_M
    return LightingSpec(
        rig=inputs,
        mood=mood,
        sun=sun,
        sky=sky,
        exposure=exposure,
        interior_lights=interior_lights(spec, inputs, wall_height_m),
        shadow=Shadow(
            center=centre,
            radius=round(radius, 3),
            map_size=SHADOW_MAP_SIZE,
            bias=SHADOW_BIAS,
            normal_bias=SHADOW_NORMAL_BIAS,
        ),
        ao=AmbientOcclusion(enabled=True, radius=AO_RADIUS_M, intensity=AO_INTENSITY),
    )
