from dataclasses import dataclass

from strataiq_studio.constants import AI_CONFIDENCE_THRESHOLD


@dataclass(frozen=True)
class Tag:
    label: str
    confidence: float


def passes_gate(tag: Tag, allowed_ontology: frozenset[str]) -> bool:
    return tag.confidence >= AI_CONFIDENCE_THRESHOLD and tag.label in allowed_ontology


def classify(mesh_name: str, *, enabled: bool = False) -> Tag | None:
    if not enabled:
        return None
    raise NotImplementedError(mesh_name)
