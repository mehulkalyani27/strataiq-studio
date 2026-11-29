import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from strataiq_studio.errors import GuardrailViolationError

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,40}$")
FORBIDDEN_TEXT_CHARS = re.compile(r"[<>`\\\x00-\x08\x0b\x0c\x0e-\x1f]")
MAX_TOUR_STOPS = 12
MAX_HOTSPOTS = 24
MAX_ROOM_LABELS = 40


class AmbientMood(StrEnum):
    NEUTRAL = "NEUTRAL"
    WARM = "WARM"
    COOL = "COOL"
    GOLDEN_HOUR = "GOLDEN_HOUR"


def plain_text(value: str, limit: int) -> str:
    return FORBIDDEN_TEXT_CHARS.sub("", value).strip()[:limit]


def _clean(value: str, limit: int) -> str:
    stripped = value.strip()
    if FORBIDDEN_TEXT_CHARS.search(stripped):
        raise ValueError("text may not contain markup or control characters")
    if len(stripped) > limit:
        raise ValueError(f"text exceeds {limit} characters")
    return stripped


class Welcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str = Field(max_length=80)
    subtitle: str = Field(default="", max_length=120)
    body: str = Field(default="", max_length=320)

    @field_validator("title", "subtitle", "body")
    @classmethod
    def _text(cls, value: str) -> str:
        return _clean(value, 320)


class TourStopConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    label: str = Field(max_length=60)
    narration: str = Field(default="", max_length=240)
    room_id: str

    @field_validator("id", "room_id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not ID_PATTERN.fullmatch(value):
            raise ValueError("invalid id")
        return value

    @field_validator("label", "narration")
    @classmethod
    def _text(cls, value: str) -> str:
        return _clean(value, 240)


class UnitHotspot(BaseModel):
    model_config = ConfigDict(frozen=True)

    local_id: str
    title: str = Field(max_length=60)
    blurb: str = Field(default="", max_length=200)
    accent_hex: str = "#9c7a3a"

    @field_validator("local_id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not ID_PATTERN.fullmatch(value):
            raise ValueError("invalid id")
        return value

    @field_validator("title", "blurb")
    @classmethod
    def _text(cls, value: str) -> str:
        return _clean(value, 200)

    @field_validator("accent_hex")
    @classmethod
    def _color(cls, value: str) -> str:
        if not HEX_COLOR.fullmatch(value):
            raise ValueError("accent_hex must be #rrggbb")
        return value.lower()


class ViewerExperienceConfig(BaseModel):
    """What the Art Director decides about the walkable experience; plain data, never markup or code."""

    model_config = ConfigDict(frozen=True)

    welcome: Welcome
    ambient_mood: AmbientMood = AmbientMood.NEUTRAL
    tour_stops: list[TourStopConfig] = Field(default_factory=list, max_length=MAX_TOUR_STOPS)
    unit_hotspots: list[UnitHotspot] = Field(default_factory=list, max_length=MAX_HOTSPOTS)
    room_labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("room_labels")
    @classmethod
    def _labels(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > MAX_ROOM_LABELS:
            raise ValueError("too many room labels")
        return {key: _clean(label, 40) for key, label in value.items() if ID_PATTERN.fullmatch(key)}


def check_references(config: ViewerExperienceConfig, room_ids: set[str], unit_ids: set[str]) -> None:
    for stop in config.tour_stops:
        if stop.room_id not in room_ids:
            raise GuardrailViolationError(
                "VIEWER_CONFIG", f"tour stop '{stop.id}' references unknown room '{stop.room_id}'."
            )
    for hotspot in config.unit_hotspots:
        if hotspot.local_id not in unit_ids:
            raise GuardrailViolationError("VIEWER_CONFIG", f"hotspot references unknown unit '{hotspot.local_id}'.")
    if len({s.id for s in config.tour_stops}) != len(config.tour_stops):
        raise GuardrailViolationError("VIEWER_CONFIG", "tour stop ids must be unique.")
