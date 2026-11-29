from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel

type JsonObject = Mapping[str, object]


class AnchorTier(StrEnum):
    GLOBAL_ID = "GLOBAL_ID"
    SEMANTIC_PATH = "SEMANTIC_PATH"
    CENTROID = "CENTROID"


@dataclass(frozen=True)
class AnchorKey:
    global_id: str | None = None
    semantic_path: str | None = None
    centroid: tuple[float, float, float] | None = None


class OverridePatch(BaseModel):
    anchor_global_id: str | None = None
    anchor_semantic_path: str | None = None
    anchor_centroid: tuple[float, float, float] | None = None
    patch: dict[str, object]


def compile_runtime_bundle(
    base_geometry: JsonObject, overrides: Sequence[OverridePatch]
) -> JsonObject:
    raise NotImplementedError(f"{len(base_geometry)} / {len(overrides)}")


def rebind_override(anchor: AnchorKey, new_geometry: JsonObject) -> AnchorTier | None:
    raise NotImplementedError(f"{anchor} / {len(new_geometry)}")
