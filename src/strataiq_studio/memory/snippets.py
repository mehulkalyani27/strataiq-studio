from strataiq_studio.code_mode.sandbox import CodeModeSandbox
from strataiq_studio.code_mode.sdk import StrataSceneSDK
from strataiq_studio.models import FloorPlan

_SYNTHETIC_FLOORPLAN = FloorPlan.model_validate(
    {
        "units": "meters",
        "origin_rebased": True,
        "levels": [
            {
                "id": "L0",
                "elevation": 0.0,
                "walls": [
                    {"start": [0, 0], "end": [6, 0], "thickness": 0.2, "height": 2.8},
                    {"start": [6, 0], "end": [6, 5], "thickness": 0.2, "height": 2.8},
                    {"start": [6, 5], "end": [0, 5], "thickness": 0.2, "height": 2.8},
                    {"start": [0, 5], "end": [0, 0], "thickness": 0.2, "height": 2.8},
                ],
                "openings": [],
                "rooms": [{"id": "living", "name": "Living", "polygon": [[0, 0], [6, 0], [6, 5], [0, 5]]}],
            }
        ],
    }
)


def validate_snippet(code: str) -> bool:
    """A snippet may be stored only if it passes AST validation and runs clean against the guardrails."""
    sdk = StrataSceneSDK(_SYNTHETIC_FLOORPLAN)
    sdk.bind("memory_validation", "snippet-check")
    result = CodeModeSandbox(timeout_secs=1.0).execute(code, sdk)
    return result.success and result.ast_valid and not result.guardrail_rejections
