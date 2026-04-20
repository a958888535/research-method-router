from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from router.intent import normalize_text
from router.models import RequestedEstimatorSupport


def _normalize_token(value: str | None) -> str:
    return normalize_text(value or "")


@dataclass(slots=True)
class ResearchPreset:
    preset_id: str
    family: str
    title: str
    summary: str
    task_families: list[str]
    data_types: list[str]
    prompt_cues: list[str]
    estimator_preferences: list[str]
    runtime_estimator: str | None
    pipeline_name: str | None
    pipeline_variant: str | None
    execution_mode: str
    required_inputs: list[str]
    optional_inputs: list[str]
    native_estimators: list[str] = field(default_factory=list)
    mapped_estimators: list[str] = field(default_factory=list)
    guidance_only_estimators: list[str] = field(default_factory=list)


def _contains_cjk(text: str) -> bool:
    return any("\u3400" <= char <= "\u9fff" for char in text)


def _contains(normalized_prompt: str, cue: str) -> bool:
    normalized_cue = _normalize_token(cue)
    if not normalized_cue:
        return False
    if _contains_cjk(normalized_cue):
        return normalized_cue in normalized_prompt
    if " " not in normalized_cue and len(normalized_cue) <= 4:
        return f" {normalized_cue} " in f" {normalized_prompt} "
    return normalized_cue in normalized_prompt


def _normalize_runtime_estimator(
    *,
    family: str | None,
    requested_estimator: str | None,
    preset: ResearchPreset | None,
    task_family: str,
    data_types: list[str],
) -> str | None:
    if family is None:
        return None

    normalized_request = _normalize_token(requested_estimator)
    if family == "econometrics":
        if any(token in normalized_request for token in ("did", "event study", "policy shock")):
            return "did_event_study_baseline"
        if any(token in normalized_request for token in ("arima", "sarimax")) or (
            "time_series" in data_types and task_family == "predictive"
        ):
            return "arima_sarimax_baseline"
        if "two way fixed effects" in normalized_request or "two_way_fixed_effects" in normalized_request:
            return "two_way_fixed_effects"
        if "fixed effects" in normalized_request or "fixed_effects" in normalized_request:
            return "fixed_effects"
        if "probit" in normalized_request:
            return "probit"
        if "quantile" in normalized_request:
            return "quantile_regression"
        if "tobit" in normalized_request:
            return "tobit_scaffold"
        if any(token in normalized_request for token in ("logit", "logistic regression", "logistic_regression")):
            return "logit"
        return (preset.runtime_estimator if preset else None) or "ols"

    if family == "classical_ml":
        if any(token in normalized_request for token in ("cluster", "clustering", "k means", "kmeans")):
            return "kmeans_clustering"
        if "hierarchical" in normalized_request:
            return "hierarchical_clustering"
        if any(token in normalized_request for token in ("anomaly", "outlier", "isolation forest")):
            return "isolation_forest"
        if "local outlier factor" in normalized_request or "lof" in normalized_request:
            return "local_outlier_factor"
        if "one class svm" in normalized_request or "one_class_svm" in normalized_request:
            return "one_class_svm"
        if any(token in normalized_request for token in ("xgboost", "lightgbm", "catboost")):
            return "xgboost_or_gradient_boosting"
        if "random forest" in normalized_request or "random_forest" in normalized_request:
            return "random_forest"
        if any(token in normalized_request for token in ("logistic", "linear regression", "lasso", "ridge", "elastic net")):
            return "logistic_or_linear_regression"
        return (preset.runtime_estimator if preset else None) or "baseline_plus_tree"

    if family == "deep_learning":
        if any(
            token in normalized_request
            for token in ("lstm", "gru", "rnn", "tcn", "seq2seq", "deepar", "patchtst", "informer", "autoformer", "tft")
        ):
            return "torch_lstm"
        return (preset.runtime_estimator if preset else None) or "torch_tabular_mlp"

    if family == "nlp_document_ai":
        if any(token in normalized_request for token in ("retrieve", "retrieval", "extract", "rerank", "similarity")):
            return "tfidf_sparse_retrieval"
        return (preset.runtime_estimator if preset else None) or "tfidf_logistic_regression"

    if family == "configurational_qca":
        if "csqca" in normalized_request:
            return "csQCA"
        if "mvqca" in normalized_request:
            return "mvQCA"
        return (preset.runtime_estimator if preset else None) or "fsQCA"

    if family == "necessity_nca":
        if "bottleneck" in normalized_request:
            return "bottleneck_table"
        return (preset.runtime_estimator if preset else None) or "ceiling_line_baseline"

    if family == "social_network_analysis":
        if "ego" in normalized_request:
            return "ego_network"
        if "community" in normalized_request or "louvain" in normalized_request or "leiden" in normalized_request:
            return "community"
        if "centrality" in normalized_request or "pagerank" in normalized_request:
            return "centrality"
        return (preset.runtime_estimator if preset else None) or "centrality_community"

    if family == "graph_learning":
        if "node classification" in normalized_request:
            return "node_classification_scaffold"
        if "graph classification" in normalized_request:
            return "graph_classification_scaffold"
        return (preset.runtime_estimator if preset else None) or "link_prediction"

    if family == "vision_document":
        if "page level" in normalized_request:
            return "page_level_classification"
        if "region" in normalized_request or "table region" in normalized_request or "signature block" in normalized_request:
            return "region"
        return (preset.runtime_estimator if preset else None) or "layout"

    if family == "mixed_method_synthesis":
        return (preset.runtime_estimator if preset else None) or "cross_modal_synthesis_brief"

    return preset.runtime_estimator if preset else None


class TaskPresetLibrary:
    def __init__(self, presets: list[ResearchPreset]) -> None:
        self.presets = presets

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "TaskPresetLibrary":
        return cls(
            [
                ResearchPreset(
                    preset_id=entry["preset_id"],
                    family=entry["family"],
                    title=entry["title"],
                    summary=entry["summary"],
                    task_families=list(entry.get("task_families", [])),
                    data_types=list(entry.get("data_types", [])),
                    prompt_cues=list(entry.get("prompt_cues", [])),
                    estimator_preferences=list(entry.get("estimator_preferences", [])),
                    runtime_estimator=entry.get("runtime_estimator"),
                    pipeline_name=entry.get("pipeline_name"),
                    pipeline_variant=entry.get("pipeline_variant"),
                    execution_mode=str(entry.get("execution_mode", "runnable")),
                    required_inputs=list(entry.get("required_inputs", [])),
                    optional_inputs=list(entry.get("optional_inputs", [])),
                    native_estimators=list(entry.get("native_estimators", [])),
                    mapped_estimators=list(entry.get("mapped_estimators", [])),
                    guidance_only_estimators=list(entry.get("guidance_only_estimators", [])),
                )
                for entry in payload.get("presets", [])
            ]
        )

    def select(
        self,
        *,
        prompt: str,
        family: str | None,
        task_family: str,
        data_types: list[str],
    ) -> ResearchPreset | None:
        if family is None:
            return None

        normalized_prompt = _normalize_token(prompt)
        best_score = -1
        best_preset: ResearchPreset | None = None
        for preset in self.presets:
            if preset.family != family:
                continue

            score = 0
            if task_family in preset.task_families:
                score += 5
            elif preset.task_families:
                score -= 1

            overlap = set(data_types) & set(preset.data_types)
            score += len(overlap) * 3
            if "panel_data" in data_types and "panel_data" in preset.data_types:
                score += 6
            if "time_series" in data_types and "time_series" in preset.data_types:
                score += 6
            if "text_corpus" in data_types and "text_corpus" in preset.data_types:
                score += 4
            if "document_images" in data_types and "document_images" in preset.data_types:
                score += 4
            if "edge_list" in data_types and "edge_list" in preset.data_types:
                score += 4

            cue_matches = sum(1 for cue in preset.prompt_cues if _contains(normalized_prompt, cue))
            score += cue_matches * 4

            if preset.execution_mode == "runnable":
                score += 1

            if score > best_score:
                best_score = score
                best_preset = preset

        return best_preset

    def runtime_estimator_for(
        self,
        *,
        family: str | None,
        requested_estimator: str | None,
        preset: ResearchPreset | None,
        task_family: str,
        data_types: list[str],
    ) -> str | None:
        return _normalize_runtime_estimator(
            family=family,
            requested_estimator=requested_estimator,
            preset=preset,
            task_family=task_family,
            data_types=data_types,
        )

    def classify_estimator_support(
        self,
        *,
        requested_estimator: str | None,
        runtime_estimator: str | None,
        preset: ResearchPreset | None,
        explicit_matches: list[str] | None = None,
    ) -> RequestedEstimatorSupport:
        if preset is None:
            return RequestedEstimatorSupport.NATIVE

        explicit_matches = explicit_matches or []
        requested = _normalize_token(requested_estimator)
        runtime = _normalize_token(runtime_estimator)
        if not requested:
            return RequestedEstimatorSupport.NATIVE

        if requested in {_normalize_token(value) for value in preset.guidance_only_estimators}:
            return RequestedEstimatorSupport.GUIDANCE_ONLY
        if requested in {_normalize_token(value) for value in preset.native_estimators}:
            return RequestedEstimatorSupport.NATIVE
        if requested in {_normalize_token(value) for value in preset.mapped_estimators}:
            return RequestedEstimatorSupport.MAPPED

        normalized_explicit = {_normalize_token(value) for value in explicit_matches}
        if requested in normalized_explicit:
            if requested == runtime:
                return RequestedEstimatorSupport.NATIVE
            if preset.execution_mode == "guidance_only":
                return RequestedEstimatorSupport.GUIDANCE_ONLY
            return RequestedEstimatorSupport.MAPPED

        if runtime and requested != runtime:
            return RequestedEstimatorSupport.MAPPED
        return RequestedEstimatorSupport.NATIVE
