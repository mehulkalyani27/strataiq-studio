from pathlib import Path
from typing import Final

CONTRACTS_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "contracts"
CENTROID_TOLERANCE_METERS: Final[float] = 0.05
AI_CONFIDENCE_THRESHOLD: Final[float] = 0.85
PREFLIGHT_FAST_TIMEOUT_SECS: Final[int] = 15
PREFLIGHT_DEEP_TIMEOUT_SECS: Final[int] = 600
MAX_LOD0_BYTES: Final[int] = 3 * 1024 * 1024
MAX_DRAW_CALLS: Final[int] = 120
MAX_KTX2_VRAM_BYTES: Final[int] = 90 * 1024 * 1024
BLENDER_HEADLESS_ARGS: Final[tuple[str, ...]] = (
    "--background",
    "--factory-startup",
    "--disable-autoexec",
)
API_INFERENCE_TIMEOUT_SECS: Final[int] = 10
LOCAL_VLLM_COLD_START_TTL_SECS: Final[int] = 600
FLOORPLAN_FILENAME: Final[str] = "floorplan.json"
HITL_PATCH_FILENAME: Final[str] = "hitl_override_patch.json"
JOB_DIR_ENV_VAR: Final[str] = "STRATAIQ_JOB_DIR"
SAFE_SUN_ELEVATION_DEG: Final[tuple[float, float]] = (0.0, 90.0)
SAFE_SUN_AZIMUTH_DEG: Final[tuple[float, float]] = (0.0, 360.0)
SAFE_ROOM_LIGHT_KELVIN: Final[tuple[int, int]] = (1800, 12000)
SAFE_EXPOSURE: Final[tuple[float, float]] = (0.1, 4.0)
CAMERA_EYE_HEIGHT_M: Final[tuple[float, float]] = (1.2, 1.9)
LINEAGE_FILENAME: Final[str] = "lineage.json"
LINEAGE_VERSION: Final[str] = "1.0"
CODE_SCRIPTS_DIRNAME: Final[str] = "code_mode_scripts"
MLFLOW_FALLBACK_FILENAME: Final[str] = "mlflow_fallback.jsonl"
MAX_SCRIPT_CHARS: Final[int] = 8000
CODE_MODE_TIMEOUT_SECS: Final[float] = 5.0
CODE_MODE_MAX_TRACE_EVENTS: Final[int] = 300_000
MAX_INT_LITERAL: Final[int] = 1_000_000
MIN_DOOR_CLEAR_PATH_M: Final[float] = 0.9
CRITIC_APPROVAL_THRESHOLD: Final[float] = 0.8
MAX_REFINEMENT_PASSES: Final[int] = 1
MAX_RECOVERY_PASSES: Final[int] = 1
PREFERENCE_EMA_ALPHA: Final[float] = 0.3
TOP_PREFERENCES_LIMIT: Final[int] = 3
FEEDBACK_QUEUE_NAME: Final[str] = "strataiq:studio:hitl-feedback"
