import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Final

from strataiq_studio.errors import SourceValidationError


class SourceFormat(StrEnum):
    DXF = "DXF"
    DWG = "DWG"
    IFC = "IFC"


EXTENSIONS: Final[dict[str, SourceFormat]] = {
    ".dxf": SourceFormat.DXF,
    ".dwg": SourceFormat.DWG,
    ".ifc": SourceFormat.IFC,
}
DWG_VERSIONS: Final[dict[str, str]] = {
    "AC1015": "AutoCAD 2000",
    "AC1018": "AutoCAD 2004",
    "AC1021": "AutoCAD 2007",
    "AC1024": "AutoCAD 2010",
    "AC1027": "AutoCAD 2013",
    "AC1032": "AutoCAD 2018",
}
IFC_SCHEMAS: Final[dict[str, str]] = {
    "IFC2X3": "IFC2X3",
    "IFC4": "IFC4",
    "IFC4X3": "IFC4X3",
    "IFC4X3_ADD1": "IFC4X3",
    "IFC4X3_ADD2": "IFC4X3",
}
ALLOWED_LABEL: Final = "ISO 16739-1 IFC (.ifc), DWG (.dwg) or DXF (.dxf)"
HEAD_BYTES: Final = 64 * 1024
TAIL_BYTES: Final = 4 * 1024
CHUNK_BYTES: Final = 1024 * 1024
STEP_MAGIC: Final = "ISO-10303-21;"
STEP_END: Final = "END-ISO-10303-21;"
BINARY_DXF_SENTINEL: Final = b"AutoCAD Binary DXF\r\n\x1a\x00"
UTF8_BOM: Final = b"\xef\xbb\xbf"
DWG_MAGIC: Final = re.compile(rb"AC\d{4}")
STEP_HEADER: Final = re.compile(r"HEADER;(?P<body>.*?)ENDSEC;", re.DOTALL)
STEP_SCHEMA: Final = re.compile(r"FILE_SCHEMA\s*\(\s*\(\s*'(?P<schema>[^']*)'", re.IGNORECASE)
STEP_REQUIRED_ENTRIES: Final = ("FILE_DESCRIPTION", "FILE_NAME", "FILE_SCHEMA")


@dataclass(frozen=True)
class SourceSignature:
    format: SourceFormat
    schema_version: str
    description: str


def _fail(name: str, message: str) -> SourceValidationError:
    return SourceValidationError(f"'{name}' {message}")


def _read_edges(stream: BinaryIO, size: int) -> tuple[bytes, bytes]:
    head = stream.read(HEAD_BYTES)
    stream.seek(max(0, size - TAIL_BYTES))
    return head, stream.read(TAIL_BYTES)


def _sniff(head: bytes) -> SourceFormat | None:
    text = head.removeprefix(UTF8_BOM).lstrip()
    if text.startswith(STEP_MAGIC.encode()):
        return SourceFormat.IFC
    if DWG_MAGIC.match(head[:6]):
        return SourceFormat.DWG
    if head.startswith(BINARY_DXF_SENTINEL) or re.match(rb"\s*0\s*\r?\n\s*SECTION\s*\r?\n", head):
        return SourceFormat.DXF
    return None


def _validate_ifc(name: str, head: bytes, tail: bytes) -> SourceSignature:
    text = head.removeprefix(UTF8_BOM).decode("latin-1").lstrip()
    if not text.startswith(STEP_MAGIC):
        raise _fail(name, f"is not an ISO 10303-21 STEP physical file: it must start with '{STEP_MAGIC}'")
    header = STEP_HEADER.search(text)
    if header is None:
        raise _fail(name, "has no complete ISO 10303-21 HEADER; ... ENDSEC; section in its first 64 KiB")
    missing = [entry for entry in STEP_REQUIRED_ENTRIES if entry not in header.group("body").upper()]
    if missing:
        raise _fail(name, f"has an incomplete STEP header: missing {', '.join(missing)}")
    schema = STEP_SCHEMA.search(header.group("body"))
    declared = schema.group("schema").strip().upper() if schema else ""
    if declared not in IFC_SCHEMAS:
        raise _fail(
            name,
            f"declares FILE_SCHEMA(('{declared}')); only IFC2X3, IFC4 and IFC4X3 (ISO 16739-1) are accepted",
        )
    if "DATA;" not in text[header.end() :]:
        raise _fail(name, "has no DATA; section after its STEP header")
    if STEP_END not in tail.decode("latin-1"):
        raise _fail(name, f"is truncated or corrupted: the '{STEP_END}' terminator is missing")
    schema_version = IFC_SCHEMAS[declared]
    return SourceSignature(SourceFormat.IFC, schema_version, f"ISO 16739-1 {declared} (ISO 10303-21 STEP)")


def _validate_dwg(name: str, head: bytes) -> SourceSignature:
    version = head[:6].decode("latin-1")
    if version not in DWG_VERSIONS:
        shown = version if DWG_MAGIC.fullmatch(head[:6]) else repr(head[:6])
        raise _fail(
            name,
            f"has DWG header {shown}; only AC1015-AC1032 (AutoCAD 2000 to 2018 file formats) are supported",
        )
    return SourceSignature(SourceFormat.DWG, version, f"DWG {DWG_VERSIONS[version]} ({version})")


def _group_pairs(stream: BinaryIO) -> Iterator[tuple[int, int, str]]:
    line_number = 0
    while True:
        code_line = stream.readline()
        if not code_line:
            return
        value_line = stream.readline()
        line_number += 2
        if not value_line:
            raise ValueError(f"line {line_number - 1} has a group code without a value")
        raw_code = code_line.strip()
        if not raw_code.lstrip(b"-").isdigit():
            raise ValueError(f"line {line_number - 1} has group code {raw_code[:20]!r}, which is not an integer")
        yield line_number - 1, int(raw_code), value_line.decode("latin-1").strip()


def _validate_ascii_dxf(name: str, stream: BinaryIO) -> SourceSignature:
    sections: list[str] = []
    version = ""
    last: tuple[int, str] = (-1, "")
    expect_section_name = False
    expect_version = False
    try:
        for line, code, value in _group_pairs(stream):
            if line == 1 and (code, value) != (0, "SECTION"):
                raise ValueError("it does not start with a 0/SECTION group")
            if expect_section_name:
                if code != 2:  # noqa: PLR2004
                    raise ValueError(f"line {line}: a SECTION is not followed by its name (group 2)")
                sections.append(value)
            if expect_version and code == 1:
                version = value
            expect_section_name = (code, value) == (0, "SECTION")
            expect_version = (code, value) == (9, "$ACADVER")
            last = (code, value)
    except ValueError as error:
        raise _fail(name, f"is not a valid ASCII DXF: {error}") from error
    if "ENTITIES" not in sections:
        raise _fail(name, f"is not a valid DXF: it has no ENTITIES section (sections found: {sections or 'none'})")
    if last != (0, "EOF"):
        raise _fail(name, "is truncated or corrupted: it does not end with the 0/EOF group")
    label = version or "no $ACADVER"
    return SourceSignature(SourceFormat.DXF, version or "DXF", f"DXF ASCII ({label})")


def _contains(stream: BinaryIO, needle: bytes) -> bool:
    stream.seek(0)
    carry = b""
    while chunk := stream.read(CHUNK_BYTES):
        if needle in carry + chunk:
            return True
        carry = chunk[-len(needle) :]
    return False


def _validate_binary_dxf(name: str, stream: BinaryIO, tail: bytes) -> SourceSignature:
    if not _contains(stream, b"ENTITIES\x00"):
        raise _fail(name, "is not a valid binary DXF: it has no ENTITIES section")
    if not tail.rstrip(b"\x00").endswith(b"EOF"):
        raise _fail(name, "is truncated or corrupted: the binary DXF does not end with EOF")
    return SourceSignature(SourceFormat.DXF, "DXF", "DXF binary")


def _validate_dxf(name: str, stream: BinaryIO, head: bytes, tail: bytes) -> SourceSignature:
    if head.startswith(BINARY_DXF_SENTINEL):
        return _validate_binary_dxf(name, stream, tail)
    stream.seek(0)
    if head.startswith(UTF8_BOM):
        stream.read(len(UTF8_BOM))
    return _validate_ascii_dxf(name, stream)


def format_for(path: Path) -> SourceFormat:
    """The approved format an extension claims; anything else (.obj, .fbx, .stl, .blend, ...) is rejected."""
    expected = EXTENSIONS.get(path.suffix.lower())
    if expected is None:
        raise _fail(path.name, f"is not an approved source format: only {ALLOWED_LABEL} files are accepted")
    return expected


def validate_source(path: Path) -> SourceSignature:
    """Checks magic bytes and file structure, not just the extension; a spoofed or corrupted file fails loudly."""
    expected = format_for(path)
    size = path.stat().st_size
    if size == 0:
        raise _fail(path.name, "is empty")
    with path.open("rb") as stream:
        head, tail = _read_edges(stream, size)
        actual = _sniff(head)
        if actual is not None and actual is not expected:
            raise _fail(
                path.name,
                f"has a {path.suffix.lower()} extension but its content is a {actual.value} file; "
                "rename it or export the intended format",
            )
        if expected is SourceFormat.IFC:
            return _validate_ifc(path.name, head, tail)
        if expected is SourceFormat.DWG:
            return _validate_dwg(path.name, head)
        return _validate_dxf(path.name, stream, head, tail)
