from typing import Any

from strataiq_studio.agents.personas import PERSONAS
from strataiq_studio.errors import PipelineExecutionError
from strataiq_studio.llm.base import LlmCodeResponse
from strataiq_studio.models import AgentProvider

SPATIAL = (
    "sdk.set_camera_tour([1.5, 1.6, 1.5], ["
    "{'id': 'w1', 'label': 'Living', 'position_xyz': [2.5, 1.6, 2.0], 'look_at_xyz': [4.0, 1.6, 2.0]},"
    "{'id': 'w2', 'label': 'Window', 'position_xyz': [3.5, 1.6, 3.0], 'look_at_xyz': [0.5, 1.6, 3.0]}])"
)
MATERIAL = (
    "for target, surface, preset in [('floors', 'IfcSlab', 'oak_engineered'),"
    " ('facade', 'IfcWall', 'warm_grey_plaster'), ('ceilings', 'IfcCovering', 'matte_white_paint')]:\n"
    "    sdk.assign_material(target, surface, preset)"
)
LIGHTING = "sdk.set_lighting('golden_hour', 32, 235, 3200, 1.1)"
STAGING_BAD = "sdk.place_asset('living', 'coffee_table', 0.6, 2.0, 0)"
STAGING_GOOD = "sdk.place_asset('living', 'sofa_3_seater', 2.5, 2.0, 0)"
NOOP = "print('nothing to do')"
GOOD_SCRIPTS: dict[str, list[str]] = {
    "spatial_architect": [SPATIAL],
    "material_specifier": [MATERIAL],
    "lighting_director": [LIGHTING],
    "staging_specialist": [STAGING_GOOD],
}


class ScriptedLlm:
    """Mocked LlmRuntimeProvider: returns scripted code per persona, no network or CLI."""

    provider = AgentProvider.GEMINI_CLI

    def __init__(self, scripts: dict[str, list[str]], model_id: str = "mock-model") -> None:
        self._scripts = {persona: list(items) for persona, items in scripts.items()}
        self._model_id = model_id
        self.contexts: list[tuple[str, dict[str, Any]]] = []

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        persona = next(spec.persona_id for spec in PERSONAS if spec.title in system_prompt)
        self.contexts.append((persona, context))
        queue = self._scripts[persona]
        code = queue.pop(0) if len(queue) > 1 else queue[0]
        return LlmCodeResponse(code=code, model_id=self._model_id, latency_ms=1, prompt_tokens=10, completion_tokens=5)


class FailingLlm:
    provider = AgentProvider.GEMINI_CLI

    async def generate_code(self, system_prompt: str, user_prompt: str, context: dict[str, Any]) -> LlmCodeResponse:
        raise PipelineExecutionError("gemini-cli", "provider down", exit_code=1, stderr="boom")


DRAWING_SPATIAL = """
s = sdk.get_scene_summary()
d = sdk.get_drawing()
rooms = s["levels"][0]["rooms"]
sdk.configure_geometry(2.7, 2.1, 0.9, 2.1, True)
wps = []
stops = []
for i, r in enumerate(rooms):
    b = r["bounds_xz"]
    cx = (b[0] + b[2]) / 2
    cz = (b[1] + b[3]) / 2
    if r["room_type"] in ["living", "bedroom", "kitchen"] and len(wps) < 5:
        wps.append({"id": "wp" + str(i), "label": r["name"].title(), "position_xyz": [cx, 1.6, cz], "look_at_xyz": [cx + 1.0, 1.4, cz + 0.5]})
        stops.append({"id": "stop" + str(i), "label": r["name"].title(), "narration": "A calm space.", "room_id": r["id"]})
first = wps[0]["position_xyz"]
sdk.set_camera_tour([first[0], 1.6, first[2]], wps)
hot = []
for u in d["units"]:
    hot.append({"local_id": u["id"], "title": "The " + u["name"].title(), "blurb": "A planned home.", "accent_hex": "#9c7a3a"})
sdk.set_viewer_experience({"welcome": {"title": "Welcome", "subtitle": "Home", "body": "Walk the space."}, "tour_stops": stops, "unit_hotspots": hot, "room_labels": {}})
"""

DRAWING_LIGHTING = """
sdk.set_lighting("golden_hour", 28.0, 235.0, 3200, 1.1)
sdk.set_ambient_mood("GOLDEN_HOUR")
"""

DRAWING_SCRIPTS = {
    **GOOD_SCRIPTS,
    "spatial_architect": [DRAWING_SPATIAL],
    "lighting_director": [DRAWING_LIGHTING],
    "staging_specialist": [NOOP],
}
