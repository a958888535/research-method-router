"""Run configuration builder — assembles config.yaml content."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from router.models import RoutingDecision

from .estimator_selection import select_estimator


def build_config(
    *,
    package_dir: Path,
    run_id: str,
    created_at: str,
    prompt: str,
    decision: RoutingDecision,
    prepared_manifest: dict[str, Any],
    pipeline_name: str,
) -> dict[str, Any]:
    tabular = prepared_manifest.get("tabular") or {}
    text = prepared_manifest.get("text") or {}
    vision = prepared_manifest.get("vision") or {}
    derived_files = prepared_manifest.get("derived_files") or {}
    prepared_dir = Path(prepared_manifest["prepared_dir"])
    edge_list_path = prepared_dir / "edge_list_clean.csv"
    selected_estimator = select_estimator(
        pipeline_name,
        prepared_manifest,
        tabular.get("target_column"),
        prompt,
        decision,
    )

    return {
        "run": {
            "run_id": run_id,
            "created_at": created_at,
            "package_root": str(package_dir),
            "prompt": prompt,
        },
        "task": {
            "route_status": decision.route_status.value,
            "primary_family": decision.primary_family,
            "pipeline_name": pipeline_name,
            "pipeline_variant": decision.preset_pipeline_variant,
            "task_family": decision.task_family,
            "domain": decision.domain,
            "data_types": decision.data_types,
            "workflow_mode": decision.workflow_mode.value,
            "interaction_mode": decision.interaction_mode.value,
            "preset_id": decision.recommended_preset_id,
            "preset_title": decision.recommended_preset_title,
            "preset_execution_mode": decision.preset_execution_mode,
            "preset_required_inputs": decision.preset_required_inputs,
            "preset_optional_inputs": decision.preset_optional_inputs,
            "buildable_pipeline": decision.buildable_pipeline,
        },
        "data": {
            "prepared_dir": str(prepared_dir),
            "tabular_path": tabular.get("cleaned_path"),
            "text_path": text.get("cleaned_path"),
            "vision_path": vision.get("cleaned_path"),
            "edge_list_path": str(edge_list_path) if edge_list_path.exists() else None,
            "split_assignment_path": derived_files.get("split_assignment_path"),
            "split_recommendation_path": derived_files.get("split_recommendation_path"),
            "label_profile_path": derived_files.get("label_profile_path"),
            "text_chunks_path": derived_files.get("text_chunks_path"),
        },
        "columns": {
            "target_column": tabular.get("target_column"),
            "entity_column": tabular.get("entity_column"),
            "time_column": tabular.get("time_column"),
            "text_column": text.get("text_column", "text"),
            "document_id_column": text.get("document_id_column", "document_id"),
            "label_column": text.get("label_column"),
            "vision_document_id_column": vision.get("document_id_column", "document_id"),
            "page_id_column": vision.get("page_id_column", "page_id"),
            "image_path_column": vision.get("image_path_column", "image_path"),
            "prepared_image_path_column": vision.get("prepared_image_path_column", "prepared_image_path"),
            "vision_label_column": vision.get("label_column"),
        },
        "modeling": {
            "estimator": selected_estimator,
            "requested_estimator": decision.requested_estimator,
            "requested_estimator_support": decision.requested_estimator_support.value,
            "runtime_estimator": decision.runtime_estimator or selected_estimator,
            "recommended_estimators": decision.recommended_estimators,
            "random_state": 42,
        },
        "guidance": {
            "required_inputs": decision.required_inputs,
            "next_actions": decision.next_actions,
            "setup_questions": decision.setup_questions,
        },
        "outputs": {
            "reports_dir": str(package_dir / "reports"),
            "artifacts_dir": str(package_dir / "artifacts"),
        },
    }
