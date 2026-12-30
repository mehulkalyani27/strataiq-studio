import re
from pathlib import Path
from typing import Any, Final

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.unit
import ifcopenshell.validate
from ifctester import ids

from strataiq_studio.errors import Violation

PROFILE_ID: Final = "ifc-strataiq-v1"
IDS_PATH: Final = Path(__file__).parent / "profiles" / f"{PROFILE_ID}.ids"
ACCEPTED_SCHEMA: Final = "IFC4"
LENGTH_SCALES: Final = (1.0, 0.001)
GEOMETRIC_CLASSES: Final = ("IfcWall", "IfcSpace")
MAX_PER_RULE: Final = 5
ACCEPTED_VIEWS: Final = ("referenceview", "designtransferview")
VIEW_DEFINITION: Final = re.compile(r"ViewDefinition\s*\[([^\]]*)\]", re.IGNORECASE)
GEOMETRY_THREADS: Final = 2


def _describe(element: Any) -> str:  # noqa: ANN401
    return f"{element.is_a()} '{element.Name or ''}' {element.GlobalId}"


def _capped(rule: str, message: str, locations: list[str]) -> list[Violation]:
    shown = [Violation(rule, message, location) for location in locations[:MAX_PER_RULE]]
    if len(locations) > MAX_PER_RULE:
        shown.append(Violation(rule, message, f"and {len(locations) - MAX_PER_RULE} more"))
    return shown


def _ids_violations(model: Any) -> list[Violation]:  # noqa: ANN401
    specs = ids.open(str(IDS_PATH))
    specs.validate(model)
    violations: list[Violation] = []
    for spec in specs.specifications:
        if spec.status:
            continue
        failed = [_describe(f["element"]) for requirement in spec.requirements for f in requirement.failures]
        if failed:
            violations += _capped("IFC-IDS", spec.name, failed)
        else:
            violations.append(Violation("IFC-IDS", f"{spec.name}: the model has none"))
    return violations


def _unit_violations(model: Any) -> list[Violation]:  # noqa: ANN401
    scale = round(float(ifcopenshell.util.unit.calculate_unit_scale(model)), 6)
    if scale in LENGTH_SCALES:
        return []
    return [Violation("IFC-UNITS", f"length unit is {scale} m; only metres or millimetres are accepted")]


def _representation_violations(model: Any) -> list[Violation]:  # noqa: ANN401
    violations: list[Violation] = []
    for ifc_class in GEOMETRIC_CLASSES:
        missing = [_describe(e) for e in model.by_type(ifc_class) if e.Representation is None]
        violations += _capped("IFC-REPRESENTATION", f"{ifc_class} has no geometric representation", missing)
    return violations


def _view_violations(model: Any) -> list[Violation]:  # noqa: ANN401
    declared = [
        name.strip()
        for text in model.header.file_description.description
        for match in VIEW_DEFINITION.finditer(text)
        for name in match.group(1).split(",")
    ]
    if any(name.lower().startswith(ACCEPTED_VIEWS) for name in declared):
        return []
    shown = ", ".join(declared) or "none"
    return [
        Violation(
            "IFC-VIEW-DEFINITION",
            f"FILE_DESCRIPTION declares ViewDefinition [{shown}]; needs an IFC4 Reference or Design Transfer View",
        )
    ]


def _validity_violations(model: Any) -> list[Violation]:  # noqa: ANN401
    logger = ifcopenshell.validate.json_logger()  # type: ignore[no-untyped-call]
    ifcopenshell.validate.validate(model, logger)
    errors = [statement for statement in logger.statements if statement["level"] == "error"]
    violations: list[Violation] = []
    for statement in errors[:MAX_PER_RULE]:
        reason = statement["message"].rsplit("Violated by:", 1)[-1].strip().splitlines()[0]
        instance = statement.get("instance")
        violations.append(
            Violation("IFC-SCHEMA-VALIDITY", reason, f"#{instance.id()} {instance.is_a()}" if instance else "")
        )
    if len(errors) > MAX_PER_RULE:
        violations.append(
            Violation("IFC-SCHEMA-VALIDITY", "more schema errors", f"and {len(errors) - MAX_PER_RULE} more")
        )
    return violations


def _geometry_violations(model: Any) -> list[Violation]:  # noqa: ANN401
    elements = [e for ifc_class in GEOMETRIC_CLASSES for e in model.by_type(ifc_class) if e.Representation is not None]
    produced: set[str] = set()
    try:
        settings = ifcopenshell.geom.settings()  # type: ignore[no-untyped-call]
        iterator: Any = ifcopenshell.geom.iterator(settings, model, GEOMETRY_THREADS, include=elements)
        if elements and iterator.initialize():
            while True:
                produced.add(iterator.get().guid)
                if not iterator.next():
                    break
    except (RuntimeError, ValueError) as error:
        return [Violation("IFC-GEOMETRY", f"geometry processing failed: {error}")]
    missing = [_describe(e) for e in elements if e.GlobalId not in produced]
    return _capped("IFC-GEOMETRY", "representation produces no 3D geometry", missing)


def check_ifc(path: Path) -> list[Violation]:
    try:
        model = ifcopenshell.open(str(path))
    except (OSError, RuntimeError, ValueError) as error:
        return [Violation("IFC-UNREADABLE", f"IfcOpenShell could not read the file: {error}")]
    if model.schema != ACCEPTED_SCHEMA:
        return [Violation("IFC-SCHEMA", f"schema is {model.schema}; the profile requires {ACCEPTED_SCHEMA}")]
    return [
        *_view_violations(model),
        *_ids_violations(model),
        *_unit_violations(model),
        *_representation_violations(model),
        *_validity_violations(model),
        *_geometry_violations(model),
    ]
