from pydantic import BaseModel, ConfigDict, Field

from strataiq_studio.errors import GuardrailViolationError


class GeometryPlan(BaseModel):
    """Parameters the compiler needs to turn the drawing spec into 3D; every value is range-checked."""

    model_config = ConfigDict(frozen=True)

    wall_height_m: float = Field(default=2.7, ge=2.2, le=5.0)
    door_height_m: float = Field(default=2.1, ge=1.8, le=3.0)
    window_sill_m: float = Field(default=0.9, ge=0.3, le=1.4)
    window_head_m: float = Field(default=2.1, ge=1.2, le=4.0)
    floor_thickness_m: float = Field(default=0.15, ge=0.05, le=0.5)
    ceiling_thickness_m: float = Field(default=0.12, ge=0.05, le=0.5)
    ceiling_enabled: bool = True


MIN_WINDOW_HEIGHT_M = 0.4
MIN_LINTEL_M = 0.15


def validate_geometry_plan(plan: GeometryPlan) -> None:
    if plan.door_height_m > plan.wall_height_m - MIN_LINTEL_M:
        raise GuardrailViolationError("GEOMETRY_RANGE", "door_height_m must leave at least 0.15 m of wall above it.")
    if plan.window_head_m > plan.wall_height_m - MIN_LINTEL_M:
        raise GuardrailViolationError("GEOMETRY_RANGE", "window_head_m must leave at least 0.15 m of wall above it.")
    if plan.window_head_m - plan.window_sill_m < MIN_WINDOW_HEIGHT_M:
        raise GuardrailViolationError("GEOMETRY_RANGE", "windows must be at least 0.4 m tall (head minus sill).")
