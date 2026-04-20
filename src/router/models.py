from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class RouteStatus(StrEnum):
    READY = "ready"
    UNKNOWN = "unknown"
    NEED_CLARIFICATION = "need_clarification"


class WorkflowMode(StrEnum):
    DIAGNOSE_THEN_SCAFFOLD = "diagnose_then_scaffold"
    DIRECT_SCAFFOLD_AND_RUN = "direct_scaffold_and_run"


class InteractionMode(StrEnum):
    CONSULTATIVE_GUIDANCE = "consultative_guidance"
    EXECUTION_BLUEPRINT = "execution_blueprint"


class SpecificationLevel(StrEnum):
    IMPLICIT = "implicit"
    FAMILY_EXPLICIT = "family_explicit"
    MODEL_EXPLICIT = "model_explicit"


class RequestedEstimatorSupport(StrEnum):
    NATIVE = "native"
    MAPPED = "mapped"
    GUIDANCE_ONLY = "guidance_only"


@dataclass(slots=True)
class IntentProfile:
    raw_request: str
    normalized_request: str
    domain: str | None
    task_family: str
    data_types: list[str]
    output_style: str
    interpretability_required: bool = False
    deep_learning_requested: bool = False
    mixed_method_requested: bool = False
    small_sample_flag: bool = False
    explicit_family_matches: dict[str, list[str]] = field(default_factory=dict)
    cue_trace: dict[str, list[str]] = field(default_factory=dict)
    language_signals: list[str] = field(default_factory=list)
    matched_cues_count: int = 0
    missing_slots: list[str] = field(default_factory=list)
    conflicting_families: list[str] = field(default_factory=list)
    route_status: RouteStatus = RouteStatus.UNKNOWN
    active_task_families: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RoutingDecision:
    route_status: RouteStatus
    primary_family: str | None
    ranked_families: list[str]
    ambiguity_high: bool
    confidence: float | None
    domain: str | None
    task_family: str
    data_types: list[str]
    output_style: str
    preferred_outputs: list[str]
    rationale: list[str]
    warnings: list[str]
    clarification_reason: str | None = None
    clarification_questions: list[str] = field(default_factory=list)
    recommended_next_step: str | None = None
    missing_slots: list[str] = field(default_factory=list)
    conflicting_families: list[str] = field(default_factory=list)
    workflow_mode: WorkflowMode = WorkflowMode.DIAGNOSE_THEN_SCAFFOLD
    interaction_mode: InteractionMode = InteractionMode.CONSULTATIVE_GUIDANCE
    specification_level: SpecificationLevel = SpecificationLevel.IMPLICIT
    recommended_estimators: list[str] = field(default_factory=list)
    requested_estimator: str | None = None
    requested_estimator_support: RequestedEstimatorSupport = RequestedEstimatorSupport.NATIVE
    runtime_estimator: str | None = None
    recommended_preset_id: str | None = None
    recommended_preset_title: str | None = None
    recommended_preset_summary: str | None = None
    recommended_pipeline_name: str | None = None
    buildable_pipeline: str | None = None
    preset_pipeline_variant: str | None = None
    preset_execution_mode: str | None = None
    preset_required_inputs: list[str] = field(default_factory=list)
    preset_optional_inputs: list[str] = field(default_factory=list)
    setup_questions: list[str] = field(default_factory=list)
    setup_checklist: list[str] = field(default_factory=list)
    required_inputs: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
