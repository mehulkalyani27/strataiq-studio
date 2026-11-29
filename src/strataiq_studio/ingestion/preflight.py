from pathlib import Path

from strataiq_studio.ingestion.source_format import SourceFormat, detect_source_format


def fast_structural_check(path: Path) -> SourceFormat:
    return detect_source_format(path)


def deep_geometric_check(path: Path) -> None:
    raise NotImplementedError(path.name)
