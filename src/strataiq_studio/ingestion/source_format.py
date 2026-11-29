from enum import StrEnum
from pathlib import Path

from strataiq_studio.errors import UnsupportedSourceFormatError


class SourceFormat(StrEnum):
    DXF = ".dxf"
    DWG = ".dwg"
    IFC = ".ifc"
    FBX = ".fbx"


def detect_source_format(path: Path) -> SourceFormat:
    try:
        return SourceFormat(path.suffix.lower())
    except ValueError as error:
        raise UnsupportedSourceFormatError(f"Unsupported source file: {path.name}") from error
