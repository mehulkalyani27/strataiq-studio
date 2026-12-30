from strataiq_studio.qto.models import QtoSchedule

QTO_HEADING = "## 20. Deterministic Material & Construction Quantity Schedule"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["_none_", ""]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def render_qto_markdown(qto: QtoSchedule) -> list[str]:
    table = qto.rule_table
    parts = [
        QTO_HEADING,
        f"Computed by pure code from the geometry above and rule table `{table.id}` v{table.version} "
        f"(sha256 `{table.sha256}`). Every row cites its formula and rule id. Units: m, m2, m3, kg, nos.",
        "",
        "### Classification counts",
        *_table(["class", "count"], [[label, str(count)] for label, count in qto.class_counts.items() if count]),
        "### Aggregated Bill of Quantities",
        *_table(
            ["item", "description", "quantity", "unit", "formulas", "elements"],
            [
                [i.item_id, i.description, f"{i.quantity:.3f}", i.unit, ", ".join(i.formula_ids), str(i.element_count)]
                for i in qto.aggregated
            ],
        ),
        "### Per-element schedule",
        *_table(
            ["element", "kind", "class", "rule", "basis", "gross m2", "deducted m2", "net m2", "volume m3"],
            [
                [
                    e.element_id,
                    e.kind,
                    e.classification,
                    e.classification_rule_id,
                    e.classification_basis,
                    f"{e.gross_area_sqm:.3f}",
                    f"{e.deducted_area_sqm:.3f}",
                    f"{e.net_area_sqm:.3f}",
                    f"{e.volume_m3:.3f}",
                ]
                for e in qto.elements
            ],
        ),
        "### Assembly layers and material items",
    ]
    for element in qto.elements:
        layers = " | ".join(
            f"{layer.name} {layer.thickness_m * 1000:.1f} mm ({layer.basis})" for layer in element.layers
        )
        parts.append(f"- **{element.element_id}** layers: {layers}")
        parts += [f"  - {i.item_id}: {i.quantity:.3f} {i.unit} [{i.formula_id}, {i.rule_id}]" for i in element.items]
    parts += ["", "### Assumptions (DEFAULT_CONST)", *([f"- {a}" for a in qto.assumptions] or ["_none_"]), ""]
    parts += ["### Checks", *([f"- {w}" for w in qto.warnings] or ["_all passed_"]), ""]
    return parts
