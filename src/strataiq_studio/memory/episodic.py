import json
import logging
import os
import tempfile
from pathlib import Path

from strataiq_studio.constants import EPISODE_TOP_K, HUMAN_SIGNOFF_BOOST, MIN_EPISODE_SIMILARITY, SAME_TOWER_BOOST
from strataiq_studio.errors import StoragePathError
from strataiq_studio.memory.locking import file_lock
from strataiq_studio.memory.models import ArchitecturalSignature, EpisodeRecord, HumanFeedback
from strataiq_studio.storage.local_store import ID_PATTERN

logger = logging.getLogger(__name__)
EPISODIC_FILENAME = "episodic.jsonl"


def _relative_similarity(a: float, b: float) -> float:
    return 1.0 - abs(a - b) / max(a, b, 1.0)


def signature_similarity(a: ArchitecturalSignature, b: ArchitecturalSignature) -> float:
    types_a, types_b = set(a.room_types), set(b.room_types)
    overlap = len(types_a & types_b) / len(types_a | types_b) if types_a | types_b else 1.0
    return round(
        0.35 * _relative_similarity(a.room_count, b.room_count)
        + 0.35 * _relative_similarity(a.total_area_sqm, b.total_area_sqm)
        + 0.30 * overlap,
        4,
    )


class EpisodicMemoryStore:
    """Per-tenant case history: `<memory_root>/<tenant_id>/episodic.jsonl`; no call ever spans tenants."""

    def __init__(self, memory_root: Path) -> None:
        self._memory_root = memory_root

    def _path(self, tenant_id: str) -> Path:
        if not ID_PATTERN.fullmatch(tenant_id):
            raise StoragePathError(f"invalid tenant id: {tenant_id!r}")
        return self._memory_root / tenant_id / EPISODIC_FILENAME

    def load(self, tenant_id: str) -> list[EpisodeRecord]:
        path = self._path(tenant_id)
        if not path.exists():
            return []
        episodes: list[EpisodeRecord] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                episode = EpisodeRecord.model_validate_json(line)
            except ValueError:
                logger.warning("skipping a corrupt episode line for tenant %s", tenant_id)
                continue
            if episode.tenant_id == tenant_id:
                episodes.append(episode)
        return episodes

    def append(self, episode: EpisodeRecord) -> None:
        path = self._path(episode.tenant_id)
        line = episode.model_dump_json() + "\n"
        with file_lock(path), path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def find_by_lineage(self, tenant_id: str, lineage_id: str) -> EpisodeRecord | None:
        return next((e for e in reversed(self.load(tenant_id)) if e.lineage_id == lineage_id), None)

    def attach_feedback(self, tenant_id: str, episode_id: str, feedback: HumanFeedback) -> EpisodeRecord | None:
        path = self._path(tenant_id)
        with file_lock(path):
            episodes = self.load(tenant_id)
            target = next((e for e in episodes if e.episode_id == episode_id), None)
            if target is None:
                return None
            target.human_feedback = feedback
            fd, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.writelines(json.dumps(e.model_dump(mode="json")) + "\n" for e in episodes)
            Path(temp_name).replace(path)
            return target

    def retrieve_similar_episodes(
        self, tenant_id: str, signature: ArchitecturalSignature, top_k: int = EPISODE_TOP_K
    ) -> list[EpisodeRecord]:
        return [episode for episode, _ in self.retrieve_similar_scored(tenant_id, signature, top_k)]

    def retrieve_similar_scored(
        self, tenant_id: str, signature: ArchitecturalSignature, top_k: int = EPISODE_TOP_K, tower_id: str | None = None
    ) -> list[tuple[EpisodeRecord, float]]:
        scored: list[tuple[EpisodeRecord, float]] = []
        for episode in self.load(tenant_id):
            score = signature_similarity(signature, episode.architectural_signature)
            if score < MIN_EPISODE_SIMILARITY:
                continue
            if episode.human_feedback and episode.human_feedback.approved:
                score = min(1.0, round(score * HUMAN_SIGNOFF_BOOST, 4))
            if tower_id and episode.tower_id == tower_id:
                score = min(1.0, round(score * SAME_TOWER_BOOST, 4))
            scored.append((episode, score))
        scored.sort(key=lambda item: (item[1], item[0].timestamp_utc), reverse=True)
        return scored[:top_k]
