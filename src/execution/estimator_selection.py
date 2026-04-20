"""Estimator selection logic for pipeline configurations."""

from __future__ import annotations

from typing import Any

from router.models import RoutingDecision


def select_deep_learning_estimator(
    prepared_manifest: dict[str, Any], prompt: str
) -> str:
    tabular = prepared_manifest.get("tabular") or {}
    text = prepared_manifest.get("text") or {}
    normalized_prompt = prompt.casefold()
    sequence_cues = (
        "lstm",
        "gru",
        "rnn",
        "tcn",
        "seq2seq",
        "deepar",
        "tft",
        "informer",
        "autoformer",
        "patchtst",
        "forecast",
    )

    if text.get("label_column"):
        return "torch_text_mlp"
    if tabular.get("time_column") and any(cue in normalized_prompt for cue in sequence_cues):
        return "torch_lstm"
    return "torch_tabular_mlp"


def select_estimator(
    pipeline_name: str,
    prepared_manifest: dict[str, Any],
    target_column: str | None,
    prompt: str,
    decision: RoutingDecision,
) -> str:
    if decision.runtime_estimator:
        return decision.runtime_estimator

    tabular = prepared_manifest.get("tabular") or {}
    if pipeline_name == "regression":
        if target_column and tabular.get("entity_column") and tabular.get("time_column"):
            return "fixed_effects"
        return "ols"
    if pipeline_name == "deep_learning":
        return select_deep_learning_estimator(prepared_manifest, prompt)
    mapping = {
        "tabular_prediction": "baseline_plus_tree",
        "text_classification": "tfidf_logistic_regression",
        "text_retrieval": "tfidf_sparse_retrieval",
        "configurational_qca": "fsQCA",
        "necessity_nca": "ceiling_line_baseline",
        "social_network_analysis": "centrality_community",
        "graph_learning": "link_prediction",
        "vision_document": "layout",
        "mixed_method_synthesis": "cross_modal_synthesis_brief",
        "unsupported": "manual_followup",
        "needs_clarification": "clarification_required",
    }
    return mapping.get(pipeline_name, "generic")
