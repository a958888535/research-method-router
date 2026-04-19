from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class RegressionResult:
    estimator: str
    dependent_variable: str
    coefficients: dict[str, float]
    standard_errors: dict[str, float]
    metrics: dict[str, float]
    assumptions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PanelCausalResult:
    design: str
    treatment_variable: str
    outcome_variable: str
    identifying_assumptions: list[str]
    effect_estimates: dict[str, float]
    diagnostics: dict[str, float]
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class QCAResult:
    variant: str
    calibrated_conditions: dict[str, str]
    truth_table_rows: int
    solutions: list[str]
    consistency: float
    coverage: float
    robustness_checks: list[str] = field(default_factory=list)


@dataclass(slots=True)
class NCAResult:
    outcome: str
    necessary_conditions: list[str]
    effect_sizes: dict[str, float]
    bottleneck_table: list[dict[str, float]]
    ceiling_method: str
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PredictiveMLResult:
    task: str
    baseline_models: list[str]
    chosen_model: str
    metrics: dict[str, float]
    feature_importance: dict[str, float]
    validation_protocol: str
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DeepForecastResult:
    architecture: str
    horizon: str
    covariates: list[str]
    metrics: dict[str, float]
    calibration_notes: list[str] = field(default_factory=list)
    explainability_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class NLPResult:
    task: str
    model_family: str
    corpus_scope: str
    metrics: dict[str, float]
    extracted_fields: list[str] = field(default_factory=list)
    retrieval_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SNAResult:
    graph_type: str
    nodes: int
    edges: int
    centrality_summary: dict[str, float]
    communities: list[str]
    structural_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GNNResult:
    task: str
    model: str
    graph_schema: str
    metrics: dict[str, float]
    explainability_hooks: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class VisionDocumentResult:
    task: str
    detector: str
    page_count: int
    region_count: int
    region_labels: list[str]
    metrics: dict[str, float]
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class MixedMethodSynthesisResult:
    quantitative_stream: str
    qualitative_stream: str
    integration_logic: str
    convergences: list[str]
    divergences: list[str]
    synthesis_notes: list[str] = field(default_factory=list)
