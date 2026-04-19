from __future__ import annotations

from router.models import RoutingDecision


def render_diagnosis_markdown(prompt: str, decision: RoutingDecision) -> str:
    lines = [
        "# Research Diagnosis",
        "",
        f"- Prompt: {prompt}",
        f"- Route status: {decision.route_status.value}",
        f"- Workflow mode: {decision.workflow_mode.value}",
        f"- Interaction mode: {decision.interaction_mode.value}",
        f"- Specification level: {decision.specification_level.value}",
        f"- Domain: {decision.domain}",
        f"- Task family: {decision.task_family}",
        f"- Primary family: {decision.primary_family or 'none'}",
        f"- Ranked families: {', '.join(decision.ranked_families) or 'none'}",
        f"- Buildable pipeline: {decision.buildable_pipeline or 'none'}",
        "",
        "## Why this route",
        *[f"- {item}" for item in decision.rationale],
    ]

    if decision.recommended_preset_id:
        lines.extend(
            [
                "",
                "## Preset",
                f"- Preset ID: {decision.recommended_preset_id}",
                f"- Title: {decision.recommended_preset_title or 'none'}",
                f"- Pipeline: {decision.recommended_pipeline_name or 'none'}",
                f"- Variant: {decision.preset_pipeline_variant or 'none'}",
                f"- Execution mode: {decision.preset_execution_mode or 'none'}",
            ]
        )
        if decision.preset_required_inputs:
            lines.append(f"- Required inputs: {', '.join(decision.preset_required_inputs)}")

    if decision.recommended_estimators:
        lines.extend(
            [
                "",
                "## Recommended Estimators",
                *[f"- {item}" for item in decision.recommended_estimators],
                f"- Requested estimator: {decision.requested_estimator or 'none'}",
                f"- Requested estimator support: {decision.requested_estimator_support.value}",
                f"- Runtime estimator: {decision.runtime_estimator or 'none'}",
            ]
        )

    if decision.clarification_reason:
        lines.extend(
            [
                "",
                "## Clarification",
                f"- Reason: {decision.clarification_reason}",
                *[f"- {question}" for question in decision.clarification_questions],
            ]
        )

    if decision.required_inputs:
        lines.extend(
            [
                "",
                "## Required Inputs",
                *[f"- {item}" for item in decision.required_inputs],
            ]
        )

    if decision.next_actions:
        lines.extend(
            [
                "",
                "## Next Actions",
                *[f"- {item}" for item in decision.next_actions],
            ]
        )

    if decision.warnings:
        lines.extend(
            [
                "",
                "## Leakage / Design Warnings",
                *[f"- {warning}" for warning in decision.warnings],
            ]
        )

    return "\n".join(lines).strip() + "\n"
