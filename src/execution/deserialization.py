"""Deserialize RoutingDecision from JSON payloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from router.models import (
    InteractionMode,
    RequestedEstimatorSupport,
    RouteStatus,
    RoutingDecision,
    SpecificationLevel,
    WorkflowMode,
)


def routing_decision_from_payload(payload: dict[str, Any]) -> RoutingDecision:
    return RoutingDecision(
        route_status=RouteStatus(payload["route_status"]),
        primary_family=payload.get("primary_family"),
        ranked_families=list(payload.get("ranked_families", [])),
        ambiguity_high=bool(payload.get("ambiguity_high", False)),
        confidence=payload.get("confidence"),
        domain=str(payload.get("domain", "finance")),
        task_family=str(payload.get("task_family", "explanatory")),
        data_types=list(payload.get("data_types", [])),
        output_style=str(payload.get("output_style", "report")),
        preferred_outputs=list(payload.get("preferred_outputs", [])),
        rationale=list(payload.get("rationale", [])),
        warnings=list(payload.get("warnings", [])),
        clarification_reason=payload.get("clarification_reason"),
        clarification_questions=list(payload.get("clarification_questions", [])),
        recommended_next_step=payload.get("recommended_next_step"),
        missing_slots=list(payload.get("missing_slots", [])),
        conflicting_families=list(payload.get("conflicting_families", [])),
        workflow_mode=WorkflowMode(
            payload.get("workflow_mode", WorkflowMode.DIAGNOSE_THEN_SCAFFOLD.value)
        ),
        interaction_mode=InteractionMode(
            payload.get("interaction_mode", InteractionMode.CONSULTATIVE_GUIDANCE.value)
        ),
        specification_level=SpecificationLevel(
            payload.get("specification_level", SpecificationLevel.IMPLICIT.value)
        ),
        recommended_estimators=list(payload.get("recommended_estimators", [])),
        requested_estimator=payload.get("requested_estimator"),
        requested_estimator_support=RequestedEstimatorSupport(
            payload.get(
                "requested_estimator_support",
                RequestedEstimatorSupport.NATIVE.value,
            )
        ),
        runtime_estimator=payload.get("runtime_estimator"),
        recommended_preset_id=payload.get("recommended_preset_id"),
        recommended_preset_title=payload.get("recommended_preset_title"),
        recommended_preset_summary=payload.get("recommended_preset_summary"),
        recommended_pipeline_name=payload.get("recommended_pipeline_name"),
        buildable_pipeline=payload.get("buildable_pipeline"),
        preset_pipeline_variant=payload.get("preset_pipeline_variant"),
        preset_execution_mode=payload.get("preset_execution_mode"),
        preset_required_inputs=list(payload.get("preset_required_inputs", [])),
        preset_optional_inputs=list(payload.get("preset_optional_inputs", [])),
        setup_questions=list(payload.get("setup_questions", [])),
        setup_checklist=list(payload.get("setup_checklist", [])),
        required_inputs=list(payload.get("required_inputs", [])),
        next_actions=list(payload.get("next_actions", [])),
    )


def load_routing_decision(path: str | Path) -> RoutingDecision:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return routing_decision_from_payload(payload)
