import json
import math
from pathlib import Path

import pytest

from strataiq_studio.errors import GuardrailViolationError
from strataiq_studio.geometry.compiler import compile_scene
from strataiq_studio.geometry.lighting import (
    MAX_INTERIOR_LIGHTS,
    SKY_PRESETS,
    LightingSpec,
    RigInputs,
    apply_rig,
    hex_to_rgb,
    kelvin_to_hex,
    resolve_lighting,
    sun_direction,
    sun_kelvin,
)
from strataiq_studio.geometry.plan import GeometryPlan
from strataiq_studio.geometry.viewer_config import AmbientMood
from strataiq_studio.ingestion.dwg_dxf_to_markdown import SpecArtifacts, convert_drawing_to_spec
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.models import HitlOverridePatch, LightingRig

VECTORS = Path(__file__).parent / "fixtures" / "lighting_vectors.json"


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> SpecArtifacts:
    root = tmp_path_factory.mktemp("lighting")
    return convert_drawing_to_spec(build_sample_floor_dxf(root / "plan.dxf", variant="2bhk"), root / "ws")


def rig(**changes: object) -> LightingRig:
    base = {
        "hdri_preset": "golden_hour",
        "sun_elevation_deg": 32.0,
        "sun_azimuth_deg": 235.0,
        "room_light_kelvin": 3200,
        "exposure": 1.1,
    }
    return LightingRig.model_validate({**base, **changes})


def resolved(artifacts: SpecArtifacts, mood: AmbientMood = AmbientMood.NEUTRAL, **changes: object) -> LightingSpec:
    scene = compile_scene(artifacts.spec, GeometryPlan(), HitlOverridePatch())
    return resolve_lighting(rig(**changes), mood, artifacts.spec, (scene.bounds_min, scene.bounds_max), 2.7)


def test_sun_direction_follows_the_viewers_convention() -> None:
    x, y, z = sun_direction(45.0, 180.0)
    assert (x, y, z) == pytest.approx((0.0, math.sqrt(0.5), math.sqrt(0.5)), abs=1e-5)
    assert math.dist(sun_direction(10.0, 70.0), (0, 0, 0)) == pytest.approx(1.0, abs=1e-5)
    assert sun_direction(30.0, 90.0)[0] > 0 and sun_direction(30.0, 270.0)[0] < 0


def test_kelvin_colours_run_from_warm_to_cool() -> None:
    warm, cool = hex_to_rgb(kelvin_to_hex(2700)), hex_to_rgb(kelvin_to_hex(7000))
    assert warm[0] > warm[2] and cool[2] >= cool[0] * 0.9
    assert hex_to_rgb(kelvin_to_hex(6500)) == pytest.approx((1.0, 1.0, 1.0), abs=0.02)
    assert sun_kelvin(5) < sun_kelvin(30) < sun_kelvin(80)


def test_low_sun_is_warmer_and_dimmer_than_high_sun() -> None:
    low = apply_rig(
        RigInputs(
            hdri_preset="clear_noon", sun_elevation_deg=8, sun_azimuth_deg=200, room_light_kelvin=4000, exposure=1
        ),
        AmbientMood.NEUTRAL,
    )[0]
    high = apply_rig(
        RigInputs(
            hdri_preset="clear_noon", sun_elevation_deg=75, sun_azimuth_deg=200, room_light_kelvin=4000, exposure=1
        ),
        AmbientMood.NEUTRAL,
    )[0]
    assert hex_to_rgb(low.color)[2] < hex_to_rgb(high.color)[2] and low.intensity < high.intensity


def test_every_catalog_preset_resolves_and_overcast_has_the_weakest_sun(artifacts: SpecArtifacts) -> None:
    sun = {name: resolved(artifacts, hdri_preset=name).sun.intensity for name in SKY_PRESETS}
    assert set(sun) == {"studio_soft", "overcast_day", "golden_hour", "clear_noon"}
    assert min(sun, key=lambda name: sun[name]) == "overcast_day"
    with pytest.raises(GuardrailViolationError, match="unknown HDRI preset"):
        apply_rig(
            RigInputs(hdri_preset="neon", sun_elevation_deg=30, sun_azimuth_deg=0, room_light_kelvin=4000, exposure=1),
            AmbientMood.NEUTRAL,
        )


def test_interior_lights_are_the_biggest_rooms_inside_the_ceiling(artifacts: SpecArtifacts) -> None:
    spec = resolved(artifacts, room_light_kelvin=2700)
    lights = spec.interior_lights
    assert 0 < len(lights) <= MAX_INTERIOR_LIGHTS and len(lights) == min(MAX_INTERIOR_LIGHTS, len(artifacts.spec.rooms))
    assert all(
        light.position[1] < 2.7 and 10 <= light.intensity <= 40 and light.color == kelvin_to_hex(2700)
        for light in lights
    )
    biggest = max(artifacts.spec.rooms, key=lambda room: room.area_sqm)
    assert any(light.position[0] == pytest.approx(biggest.centroid[0], abs=1e-3) for light in lights)


def test_shadow_volume_covers_the_whole_model_and_ao_is_on(artifacts: SpecArtifacts) -> None:
    scene = compile_scene(artifacts.spec, GeometryPlan(), HitlOverridePatch())
    spec = resolved(artifacts)
    assert spec.shadow.radius >= math.dist(scene.bounds_min, scene.bounds_max) / 2
    assert spec.ao.enabled and spec.ao.radius > 0


def test_mood_tints_the_sky_but_not_the_sun(artifacts: SpecArtifacts) -> None:
    neutral, warm = resolved(artifacts, AmbientMood.NEUTRAL), resolved(artifacts, AmbientMood.WARM)
    assert neutral.sky.background != warm.sky.background and neutral.sun == warm.sun
    assert hex_to_rgb(warm.sky.background)[2] < hex_to_rgb(neutral.sky.background)[2]


def test_resolution_is_deterministic_and_round_trips(artifacts: SpecArtifacts) -> None:
    first, second = resolved(artifacts), resolved(artifacts)
    assert first == second and LightingSpec.model_validate_json(first.model_dump_json()) == first


def rig_vectors() -> list[dict[str, object]]:
    rigs = [
        ("golden_hour", 32, 235, 3200, 1.1, "GOLDEN_HOUR"),
        ("clear_noon", 78, 180, 5600, 1.0, "NEUTRAL"),
        ("overcast_day", 40, 200, 6500, 0.9, "COOL"),
        ("studio_soft", 45, 215, 3500, 1.0, "WARM"),
        ("clear_noon", 5, 90, 2200, 2.0, "NEUTRAL"),
    ]
    out = []
    for preset, elevation, azimuth, kelvin, exposure, mood in rigs:
        inputs = RigInputs(
            hdri_preset=preset,
            sun_elevation_deg=elevation,
            sun_azimuth_deg=azimuth,
            room_light_kelvin=kelvin,
            exposure=exposure,
        )
        sun, sky, exp = apply_rig(inputs, AmbientMood(mood))
        out.append(
            {
                "rig": inputs.model_dump(),
                "mood": mood,
                "sun": sun.model_dump(),
                "sky": sky.model_dump(),
                "exposure": exp,
                "room_color": kelvin_to_hex(kelvin),
            }
        )
    return out


def test_parity_vectors_with_the_frontend_are_current() -> None:
    """The frontend mirrors `apply_rig`; this file is the shared contract (a copy lives in strataiq-frontend/scripts)."""
    assert json.loads(VECTORS.read_text()) == json.loads(json.dumps(rig_vectors())), (
        "lighting_vectors.json is stale: regenerate it and copy it to strataiq-frontend/scripts/"
    )
