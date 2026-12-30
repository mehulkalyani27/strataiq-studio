from typing import Literal

from pydantic import BaseModel, Field

QTO_SCHEMA_VERSION = "1"
Unit = Literal["m", "m2", "m3", "kg", "nos"]
Basis = Literal["EXPLICIT_IFC", "MEASURED", "RULE", "DEFAULT_CONST"]
ElementKind = Literal["wall", "slab", "roof"]
CheckStatus = Literal["PASS", "FAIL"]


class RuleTableRef(BaseModel):
    id: str
    version: str
    sha256: str


class QtoLayer(BaseModel):
    name: str
    thickness_m: float
    basis: Basis


class MaterialItem(BaseModel):
    item_id: str
    description: str
    quantity: float
    unit: Unit
    formula_id: str
    rule_id: str


class QtoCheck(BaseModel):
    check_id: str
    status: CheckStatus
    detail: str


class ElementQto(BaseModel):
    element_id: str
    global_id: str | None
    kind: ElementKind
    storey_id: str
    classification: str
    classification_rule_id: str
    classification_basis: Basis
    thickness_m: float
    gross_area_sqm: float
    deducted_area_sqm: float
    net_area_sqm: float
    volume_m3: float
    slope_deg: float | None = None
    true_area_sqm: float | None = None
    layers: list[QtoLayer]
    items: list[MaterialItem]
    checks: list[QtoCheck] = Field(default_factory=list)


class AggregatedItem(BaseModel):
    item_id: str
    description: str
    quantity: float
    unit: Unit
    formula_ids: list[str]
    element_count: int


class QtoTotals(BaseModel):
    wall_net_area_sqm: float
    wall_volume_m3: float
    slab_net_area_sqm: float
    slab_volume_m3: float
    roof_true_area_sqm: float
    roof_volume_m3: float


class QtoSummary(BaseModel):
    """What the bundle manifest carries; the full schedule lives in qto.json."""

    rule_table: RuleTableRef
    wall_count: int
    slab_count: int
    roof_count: int
    item_count: int
    class_counts: dict[str, int]
    totals: QtoTotals
    assumption_count: int
    warning_count: int


class QtoSchedule(BaseModel):
    """Deterministic material and construction quantity schedule: a pure function of the spec and the rule table."""

    schema_version: str = QTO_SCHEMA_VERSION
    rule_table: RuleTableRef
    strict: bool
    elements: list[ElementQto]
    aggregated: list[AggregatedItem]
    class_counts: dict[str, int]
    totals: QtoTotals
    assumptions: list[str]
    warnings: list[str]

    def summary(self) -> QtoSummary:
        kinds = [element.kind for element in self.elements]
        return QtoSummary(
            rule_table=self.rule_table,
            wall_count=kinds.count("wall"),
            slab_count=kinds.count("slab"),
            roof_count=kinds.count("roof"),
            item_count=len(self.aggregated),
            class_counts=self.class_counts,
            totals=self.totals,
            assumption_count=len(self.assumptions),
            warning_count=len(self.warnings),
        )
