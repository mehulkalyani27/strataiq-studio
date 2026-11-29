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
DRAWING_SPEC_FILENAME: Final[str] = "drawing_spec.md"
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
EPISODE_TOP_K: Final[int] = 3
MIN_EPISODE_SIMILARITY: Final[float] = 0.35
HUMAN_SIGNOFF_BOOST: Final[float] = 1.25
SAME_TOWER_BOOST: Final[float] = 1.15
SLAB_THICKNESS_M: Final[float] = 0.3
RULE_ACTIVATION_EVIDENCE: Final[int] = 2
RULE_ACTIVE_CONFIDENCE: Final[float] = 0.6
RULE_MAX_CONFIDENCE: Final[float] = 0.95
RULE_REVERSAL_PENALTY: Final[float] = 0.3
RULE_REAFFIRM_RECOVERY: Final[float] = 0.05
MAX_RULES_PER_PERSONA: Final[int] = 5
EXPOSURE_TOLERANCE: Final[float] = 0.05
KELVIN_TOLERANCE: Final[int] = 100
ELEVATION_TOLERANCE_DEG: Final[float] = 2.0
REPOSITION_TOLERANCE_M: Final[float] = 0.05
COMPACT_AREA_SQM: Final[float] = 60.0
STANDARD_AREA_SQM: Final[float] = 110.0
HIGH_CEILING_M: Final[float] = 3.0
FEEDBACK_QUEUE_NAME: Final[str] = "strataiq:studio:hitl-feedback"
