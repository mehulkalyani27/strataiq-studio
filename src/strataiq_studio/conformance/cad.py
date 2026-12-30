import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import ezdxf
import yaml

from strataiq_studio.errors import Violation
from strataiq_studio.ingestion.cad_primitives import extract_primitives
from strataiq_studio.ingestion.scale import INSUNITS_TO_METERS

PROFILE_DIR: Final = Path(__file__).parent / "profiles"
PROFILE_FILES: Final = ("ncs-v1.yaml", "iso13567-v1.yaml", "iso13567-sfb-v1.yaml")
IGNORED_KINDS: Final = frozenset({"UNREADABLE"})


@dataclass(frozen=True)
class LayerProfile:
    id: str
    example: str
    layer_pattern: re.Pattern[str]
    exempt_layers: frozenset[str]
    roles: dict[str, str]
    presentation_roles: dict[str, str]
    required_roles: tuple[str, ...]
    allowed_entities: dict[str, frozenset[str]]

    def role_of(self, layer: str) -> str | None:
        matched = self.layer_pattern.fullmatch(layer)
        if matched is None:
            return None
        fields = matched.groupdict()
        presentation = fields.get("presentation")
        if presentation and presentation[0] in self.presentation_roles:
            return self.presentation_roles[presentation[0]]
        key = fields["key"]
        prefixes = [prefix for prefix in self.roles if key.startswith(prefix)]
        return self.roles[max(prefixes, key=len)] if prefixes else None


def _load(filename: str) -> LayerProfile:
    raw = yaml.safe_load((PROFILE_DIR / filename).read_text(encoding="utf-8"))
    return LayerProfile(
        id=raw["id"],
        example=raw["example"],
        layer_pattern=re.compile(raw["layer_pattern"]),
        exempt_layers=frozenset(raw["exempt_layers"]),
        roles={str(prefix): role for prefix, role in raw["roles"].items()},
        presentation_roles=dict(raw["presentation_roles"]),
        required_roles=tuple(raw["required_roles"]),
        allowed_entities={role: frozenset(kinds) for role, kinds in raw["allowed_entities"].items()},
    )


@cache
def load_layer_profiles() -> tuple[LayerProfile, ...]:
    return tuple(_load(filename) for filename in PROFILE_FILES)


def layer_profile(profile_id: str) -> LayerProfile:
    return next(profile for profile in load_layer_profiles() if profile.id == profile_id)


def _layer_violations(profile: LayerProfile, counts: dict[str, dict[str, int]]) -> list[Violation]:
    violations: list[Violation] = []
    for layer, kinds in sorted(counts.items()):
        if layer.upper() in profile.exempt_layers:
            continue
        total = sum(kinds.values())
        if not profile.layer_pattern.fullmatch(layer):
            violations.append(
                Violation(
                    "DXF-LAYER-NAME",
                    f"layer '{layer}' holds {total} entities; not a {profile.id} layer name (e.g. {profile.example})",
                )
            )
            continue
        allowed = profile.allowed_entities.get(profile.role_of(layer) or "")
        if allowed is None:
            continue
        stray = sorted(kind for kind in kinds if kind not in allowed and kind not in IGNORED_KINDS)
        if stray:
            violations.append(
                Violation(
                    "DXF-ENTITY-TYPE", f"layer '{layer}' holds {', '.join(stray)}; allowed {', '.join(sorted(allowed))}"
                )
            )
    return violations


def _role_violations(profile: LayerProfile, counts: dict[str, dict[str, int]]) -> list[Violation]:
    present = {profile.role_of(layer) for layer in counts if profile.layer_pattern.fullmatch(layer)}
    return [
        Violation("DXF-REQUIRED-LAYER", f"no '{role}' layer with geometry under {profile.id} (e.g. {profile.example})")
        for role in profile.required_roles
        if role not in present
    ]


def match_dxf(path: Path) -> tuple[LayerProfile, list[Violation]]:
    """The accepted layer standard the drawing follows; when none fits fully, the closest one with its violations."""
    profiles = load_layer_profiles()
    try:
        document = ezdxf.readfile(str(path))
    except (OSError, ezdxf.DXFError) as error:
        return profiles[0], [Violation("DXF-UNREADABLE", f"could not read the DXF: {error}")]
    shared: list[Violation] = []
    units = int(document.header.get("$INSUNITS", 0))
    if units not in INSUNITS_TO_METERS:
        shared.append(
            Violation("DXF-UNITS", f"$INSUNITS is {units}; set the drawing units to mm, cm, m, inches or feet")
        )
    counts = extract_primitives(document).counts
    results = [
        (profile, [*shared, *_layer_violations(profile, counts), *_role_violations(profile, counts)])
        for profile in profiles
    ]
    return min(results, key=lambda result: len(result[1]))


def check_dxf(path: Path) -> list[Violation]:
    return match_dxf(path)[1]
