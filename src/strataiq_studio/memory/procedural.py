import hashlib
import json
import os
import statistics
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from strataiq_studio.agents.personas import LIGHTING_DIRECTOR, MATERIAL_SPECIFIER, STAGING_SPECIALIST
from strataiq_studio.constants import (
    EXPOSURE_TOLERANCE,
    MAX_RULES_PER_PERSONA,
    RULE_ACTIVATION_EVIDENCE,
    RULE_ACTIVE_CONFIDENCE,
    RULE_MAX_CONFIDENCE,
    RULE_REAFFIRM_RECOVERY,
    RULE_REVERSAL_PENALTY,
)
from strataiq_studio.errors import StoragePathError
from strataiq_studio.memory.locking import file_lock
from strataiq_studio.memory.models import EpisodeRecord, ProceduralRule
from strataiq_studio.memory.signature import signature_tags
from strataiq_studio.memory.snippets import validate_snippet
from strataiq_studio.storage.local_store import ID_PATTERN

PROCEDURAL_FILENAME = "procedural.json"
EXPOSURE_BAND_HALF_WIDTH = 0.05


@dataclass
class DistillationReport:
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deactivated: list[str] = field(default_factory=list)
    reaffirmed: list[str] = field(default_factory=list)
    reversed: list[str] = field(default_factory=list)


class ProceduralMemoryStore:
    """Per-tenant playbook: `<memory_root>/<tenant_id>/procedural.json`."""

    def __init__(self, memory_root: Path) -> None:
        self._memory_root = memory_root

    def _path(self, tenant_id: str) -> Path:
        if not ID_PATTERN.fullmatch(tenant_id):
            raise StoragePathError(f"invalid tenant id: {tenant_id!r}")
        return self._memory_root / tenant_id / PROCEDURAL_FILENAME

    def load(self, tenant_id: str) -> list[ProceduralRule]:
        path = self._path(tenant_id)
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [rule for rule in (ProceduralRule.model_validate(item) for item in raw) if rule.tenant_id == tenant_id]

    def save(self, tenant_id: str, rules: list[ProceduralRule]) -> None:
        path = self._path(tenant_id)
        with file_lock(path):
            fd, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump([rule.model_dump(mode="json") for rule in rules], handle, indent=2, sort_keys=True)
            Path(temp_name).replace(path)

    def get_active_procedures(
        self, tenant_id: str, persona_id: str, project_tags: list[str] | None = None
    ) -> list[ProceduralRule]:
        tags = set(project_tags or [])
        matching = [
            rule
            for rule in self.load(tenant_id)
            if rule.active and rule.target_persona == persona_id and set(rule.condition_tags) <= tags
        ]
        matching.sort(key=lambda rule: rule.confidence_score, reverse=True)
        return matching[:MAX_RULES_PER_PERSONA]


def _rule_id(tenant_id: str, pattern_key: str) -> str:
    return "pr_" + hashlib.sha256(f"{tenant_id}|{pattern_key}".encode()).hexdigest()[:12]


def _final_preset(episode: EpisodeRecord, target: str) -> str | None:
    feedback = episode.human_feedback
    if feedback:
        swap = next((s for s in feedback.material_swaps if s.target == target), None)
        if swap:
            return swap.to_preset
    binding = next((b for b in episode.ai_patch_snapshot.material_bindings if b.anchor.semantic_path == target), None)
    return binding.preset_id if binding else None


def _final_exposure(episode: EpisodeRecord) -> float | None:
    feedback = episode.human_feedback
    if feedback and "final_exposure" in feedback.lighting_adjustments:
        return float(feedback.lighting_adjustments["final_exposure"])
    return None


def _outcome(rule: ProceduralRule, episode: EpisodeRecord) -> str | None:
    if rule.target_persona == MATERIAL_SPECIFIER:
        final = _final_preset(episode, str(rule.parameters.get("target")))
        if final is None:
            return None
        return "reaffirmed" if final == rule.parameters.get("preset_id") else "reversed"
    if rule.target_persona == LIGHTING_DIRECTOR and "lo" in rule.parameters:
        exposure = _final_exposure(episode)
        if exposure is None:
            return None
        inside = float(rule.parameters["lo"]) - 1e-9 <= exposure <= float(rule.parameters["hi"]) + 1e-9
        return "reaffirmed" if inside else "reversed"
    return None


def _apply_outcomes(rules: list[ProceduralRule], episode: EpisodeRecord, report: DistillationReport) -> None:
    by_id = {rule.rule_id: rule for rule in rules}
    for rule_id in episode.applied_procedural_rule_ids:
        rule = by_id.get(rule_id)
        outcome = _outcome(rule, episode) if rule else None
        if rule is None or outcome is None:
            continue
        if outcome == "reversed":
            rule.reversal_penalty = round(rule.reversal_penalty + RULE_REVERSAL_PENALTY, 4)
            report.reversed.append(rule_id)
        else:
            rule.reversal_penalty = round(max(0.0, rule.reversal_penalty - RULE_REAFFIRM_RECOVERY), 4)
            report.reaffirmed.append(rule_id)


@dataclass
class _Pattern:
    key: str
    persona: str
    parameters: dict[str, Any]
    episodes: list[EpisodeRecord] = field(default_factory=list)


def _collect_patterns(episodes: list[EpisodeRecord]) -> dict[str, _Pattern]:
    patterns: dict[str, _Pattern] = {}

    def add(key: str, persona: str, parameters: dict[str, Any], episode: EpisodeRecord) -> None:
        pattern = patterns.setdefault(key, _Pattern(key, persona, parameters))
        if all(e.episode_id != episode.episode_id for e in pattern.episodes):
            pattern.episodes.append(episode)

    for episode in episodes:
        feedback = episode.human_feedback
        if feedback is None:
            continue
        for swap in feedback.material_swaps:
            add(
                f"material:{swap.target}->{swap.to_preset}",
                MATERIAL_SPECIFIER,
                {"target": swap.target, "surface_class": swap.surface_class, "preset_id": swap.to_preset},
                episode,
            )
        delta = float(feedback.lighting_adjustments.get("exposure_delta", 0.0))
        if abs(delta) > EXPOSURE_TOLERANCE:
            direction = "up" if delta > 0 else "down"
            add(f"lighting:exposure:{direction}", LIGHTING_DIRECTOR, {"direction": direction}, episode)
        for move in feedback.asset_repositions:
            add(f"staging:reposition:{move['asset_id']}", STAGING_SPECIALIST, {"asset_id": move["asset_id"]}, episode)
    return patterns


def _describe(pattern: _Pattern, count: int) -> tuple[str, str | None, dict[str, Any]]:
    parameters = dict(pattern.parameters)
    if pattern.persona == MATERIAL_SPECIFIER:
        target, preset = parameters["target"], parameters["preset_id"]
        snippet = f"sdk.assign_material({target!r}, {parameters['surface_class']!r}, {preset!r})"
        return (
            f"Prefer `{preset}` for {target} surfaces (operators corrected the AI to it in {count} cases).",
            snippet,
            parameters,
        )
    if pattern.persona == LIGHTING_DIRECTOR:
        values = [v for v in (_final_exposure(e) for e in pattern.episodes) if v is not None]
        centre = statistics.median(values) if values else 1.0
        parameters.update(
            lo=round(centre - EXPOSURE_BAND_HALF_WIDTH, 2), hi=round(centre + EXPOSURE_BAND_HALF_WIDTH, 2)
        )
        rig = next(
            (
                e.human_feedback.final_lighting
                for e in reversed(pattern.episodes)
                if e.human_feedback and e.human_feedback.final_lighting
            ),
            None,
        )
        light_snippet = (
            f"sdk.set_lighting({rig['hdri_preset']!r}, {rig['sun_elevation_deg']}, {rig['sun_azimuth_deg']}, "
            f"{rig['room_light_kelvin']}, {round(centre, 2)})"
            if rig
            else None
        )
        text = (
            f"Keep exposure between {parameters['lo']} and {parameters['hi']} "
            f"(operators adjusted it {parameters['direction']} in {count} cases)."
        )
        return text, light_snippet, parameters
    asset = parameters["asset_id"]
    return (
        f"Operators repeatedly reposition `{asset}`; keep it at least 0.3 m clear of walls and doorways "
        "and prefer centred placement.",
        None,
        parameters,
    )


def _common_tags(episodes: list[EpisodeRecord]) -> list[str]:
    tag_sets = [set(signature_tags(e.architectural_signature, e.tower_id)) for e in episodes]
    return sorted(set.intersection(*tag_sets)) if tag_sets else []


def distill_procedures_from_feedback(
    store: ProceduralMemoryStore, tenant_id: str, episodes: list[EpisodeRecord], new_episode: EpisodeRecord
) -> DistillationReport:
    """Deterministic distillation: promote repeated human corrections, decay rules a human later reverses."""
    report = DistillationReport()
    rules = store.load(tenant_id)
    _apply_outcomes(rules, new_episode, report)
    by_id = {rule.rule_id: rule for rule in rules}

    for pattern in _collect_patterns(episodes).values():
        count = len(pattern.episodes)
        rule_id = _rule_id(tenant_id, pattern.key)
        directive, snippet, parameters = _describe(pattern, count)
        if snippet is not None and not validate_snippet(snippet):
            snippet = None
        rule = by_id.get(rule_id)
        evidence = sorted(e.episode_id for e in pattern.episodes)
        if rule is None:
            rule = ProceduralRule(
                rule_id=rule_id, tenant_id=tenant_id, target_persona=pattern.persona, directive=directive,
                confidence_score=0.0, pattern_key=pattern.key, parameters=parameters,
            )  # fmt: skip
            rules.append(rule)
            by_id[rule_id] = rule
            report.created.append(rule_id)
        elif rule.evidence_episode_ids != evidence or rule.parameters != parameters:
            rule.version += 1
            report.updated.append(rule_id)
        was_active = rule.active
        rule.evidence_episode_ids = evidence
        rule.parameters = parameters
        rule.condition_tags = _common_tags(pattern.episodes)
        rule.reference_code_snippet = snippet
        if not rule.enriched:
            rule.directive = directive
        rule.confidence_score = round(max(0.0, min(RULE_MAX_CONFIDENCE, 0.4 + 0.2 * count) - rule.reversal_penalty), 4)
        rule.active = count >= RULE_ACTIVATION_EVIDENCE and rule.confidence_score >= RULE_ACTIVE_CONFIDENCE
        if was_active and not rule.active:
            report.deactivated.append(rule_id)

    store.save(tenant_id, rules)
    return report
