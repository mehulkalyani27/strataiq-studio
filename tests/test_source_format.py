from pathlib import Path

import ezdxf
import pytest

from strataiq_studio.errors import PipelineExecutionError, SourceValidationError
from strataiq_studio.ingestion.sample_dxf import build_sample_floor_dxf
from strataiq_studio.ingestion.sample_ifc import build_sample_building_ifc
from strataiq_studio.ingestion.source_format import SourceFormat, validate_source

STEP_HEADER = (
    "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n"
    "FILE_NAME('m.ifc','2026-01-01T00:00:00',(''),(''),'x','x','');\nFILE_SCHEMA(('{schema}'));\nENDSEC;\n"
)


def write(tmp_path: Path, name: str, content: bytes | str) -> Path:
    path = tmp_path / name
    path.write_bytes(content.encode("latin-1") if isinstance(content, str) else content)
    return path


def step(
    schema: str, *, body: str = "DATA;\n#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\nENDSEC;\n", end: bool = True
) -> str:
    return STEP_HEADER.format(schema=schema) + body + ("END-ISO-10303-21;\n" if end else "")


@pytest.mark.parametrize(("declared", "family"), [("IFC2X3", "IFC2X3"), ("IFC4", "IFC4"), ("IFC4X3_ADD2", "IFC4X3")])
def test_ifc_schemas_in_iso_16739_1_are_accepted(tmp_path: Path, declared: str, family: str) -> None:
    signature = validate_source(write(tmp_path, "m.ifc", step(declared)))
    assert (signature.format, signature.schema_version) == (SourceFormat.IFC, family)
    assert declared in signature.description


def test_a_real_ifc_model_is_accepted(tmp_path: Path) -> None:
    signature = validate_source(build_sample_building_ifc(tmp_path / "b.ifc"))
    assert signature.schema_version == "IFC4"


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("HEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n", "must start with 'ISO-10303-21;'"),
        (step("IFC4X1"), "FILE_SCHEMA(('IFC4X1'))"),
        (step("CONFIG_CONTROL_DESIGN"), "only IFC2X3, IFC4 and IFC4X3"),
        (step("IFC4", end=False), "'END-ISO-10303-21;' terminator is missing"),
        (step("IFC4", body=""), "no DATA; section"),
        ("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n", "FILE_NAME"),
        ("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\n", "HEADER; ... ENDSEC;"),
    ],
)
def test_malformed_ifc_fails_with_the_exact_violation(tmp_path: Path, content: str, reason: str) -> None:
    with pytest.raises(SourceValidationError, match=reason.replace("(", r"\(").replace(")", r"\)")) as raised:
        validate_source(write(tmp_path, "m.ifc", content))
    assert isinstance(raised.value, PipelineExecutionError) and raised.value.code == "SOURCE_VALIDATION_FAILED"


@pytest.mark.parametrize("version", ["AC1015", "AC1018", "AC1021", "AC1024", "AC1027", "AC1032"])
def test_supported_dwg_releases_are_accepted(tmp_path: Path, version: str) -> None:
    signature = validate_source(write(tmp_path, "p.dwg", version.encode() + b"\x00" * 120))
    assert (signature.format, signature.schema_version) == (SourceFormat.DWG, version)


@pytest.mark.parametrize(("head", "reason"), [(b"AC1014", "AC1014"), (b"AC9999", "AC9999"), (b"PK\x03\x04zz", "PK")])
def test_old_unknown_or_foreign_dwg_headers_are_rejected(tmp_path: Path, head: bytes, reason: str) -> None:
    with pytest.raises(SourceValidationError, match=reason):
        validate_source(write(tmp_path, "p.dwg", head + b"\x00" * 120))


def test_ascii_dxf_is_accepted_with_its_version(tmp_path: Path) -> None:
    signature = validate_source(build_sample_floor_dxf(tmp_path / "f.dxf"))
    assert signature.format is SourceFormat.DXF and signature.schema_version.startswith("AC")


def test_binary_dxf_is_accepted(tmp_path: Path) -> None:
    document = ezdxf.new("R2010")
    document.modelspace().add_line((0, 0), (1, 0))
    path = tmp_path / "b.dxf"
    document.saveas(str(path), fmt="bin")
    assert validate_source(path).description == "DXF binary"


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("0\nSECTION\n2\nHEADER\n0\nENDSEC\n0\nEOF\n", "no ENTITIES section"),
        ("0\nSECTION\n2\nENTITIES\n0\nENDSEC\n", "0/EOF"),
        ("0\nSECTION\n2\nENTITIES\nX\nLINE\n0\nEOF\n", "not an integer"),
        ("999\ncomment\n0\nSECTION\n", "0/SECTION"),
    ],
)
def test_malformed_dxf_fails_with_the_exact_violation(tmp_path: Path, content: str, reason: str) -> None:
    with pytest.raises(SourceValidationError, match=reason):
        validate_source(write(tmp_path, "f.dxf", content))


@pytest.mark.parametrize("name", ["mesh.obj", "mesh.fbx", "part.stl", "scene.blend", "plan.pdf", "noext"])
def test_unapproved_formats_are_rejected_loudly(tmp_path: Path, name: str) -> None:
    with pytest.raises(SourceValidationError, match="only ISO 16739-1 IFC"):
        validate_source(write(tmp_path, name, "solid x\n"))


def test_spoofed_extensions_are_caught_from_the_content(tmp_path: Path) -> None:
    dxf = build_sample_floor_dxf(tmp_path / "f.dxf").read_bytes()
    with pytest.raises(SourceValidationError, match="content is a DXF file"):
        validate_source(write(tmp_path, "model.ifc", dxf))
    with pytest.raises(SourceValidationError, match="content is a IFC file"):
        validate_source(write(tmp_path, "plan.dxf", step("IFC4")))
    with pytest.raises(SourceValidationError, match="content is a DWG file"):
        validate_source(write(tmp_path, "plan.dxf", b"AC1032" + b"\x00" * 64))


def test_empty_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceValidationError, match="is empty"):
        validate_source(write(tmp_path, "m.ifc", b""))
