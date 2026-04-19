from __future__ import annotations

from typing import Any


def validate_prepared_assets(config: dict[str, Any]) -> list[str]:
    pipeline_name = str(config.get("task", {}).get("pipeline_name", ""))
    pipeline_variant = str(config.get("task", {}).get("pipeline_variant") or "")
    data = config.get("data", {})
    columns = config.get("columns", {})
    errors: list[str] = []

    if pipeline_name == "regression":
        if not data.get("tabular_path"):
            errors.append("regression pipeline requires prepared tabular data.")
        if not columns.get("target_column"):
            errors.append("regression pipeline requires a target_column.")

    if pipeline_name == "tabular_prediction":
        if not data.get("tabular_path"):
            errors.append("tabular_prediction pipeline requires prepared tabular data.")
        if pipeline_variant == "supervised_prediction" and not columns.get("target_column"):
            errors.append("supervised tabular_prediction requires a target_column.")

    if pipeline_name == "text_classification":
        if not data.get("text_path"):
            errors.append("text_classification pipeline requires prepared text data.")
        if not columns.get("label_column"):
            errors.append("text_classification pipeline requires a label_column.")
        if not data.get("split_assignment_path"):
            errors.append("text_classification pipeline requires split_assignment.csv.")

    if pipeline_name == "text_retrieval":
        if not data.get("text_path"):
            errors.append("text_retrieval pipeline requires prepared text data.")
        if not data.get("text_chunks_path"):
            errors.append("text_retrieval pipeline requires text_chunks.csv.")

    if pipeline_name == "vision_document" and not data.get("vision_path"):
        errors.append("vision_document pipeline requires prepared vision data.")

    if pipeline_name == "deep_learning" and not any([data.get("tabular_path"), data.get("text_path")]):
        errors.append("deep_learning pipeline requires prepared tabular or text data.")

    if pipeline_name == "graph_learning" and not any([data.get("edge_list_path"), data.get("tabular_path")]):
        errors.append("graph_learning pipeline requires graph or edge-list data.")

    if pipeline_name == "social_network_analysis" and not any([data.get("edge_list_path"), data.get("tabular_path")]):
        errors.append("social_network_analysis pipeline requires edge-list style prepared data.")

    if pipeline_name == "mixed_method_synthesis" and not any([data.get("tabular_path"), data.get("text_path")]):
        errors.append("mixed_method_synthesis pipeline requires at least one prepared modality.")

    return errors
