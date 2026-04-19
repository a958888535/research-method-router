from __future__ import annotations

from router.models import RoutingDecision, RouteStatus


def select_pipeline(decision: RoutingDecision) -> str:
    if decision.route_status != RouteStatus.READY:
        return "needs_clarification"
    if decision.buildable_pipeline:
        return decision.buildable_pipeline
    if decision.recommended_pipeline_name:
        return decision.recommended_pipeline_name
    if decision.primary_family == "econometrics":
        return "regression"
    if decision.primary_family == "classical_ml":
        return "tabular_prediction"
    if decision.primary_family == "deep_learning":
        return "deep_learning"
    if decision.primary_family == "nlp_document_ai" and decision.requested_estimator == "tfidf_sparse_retrieval":
        return "text_retrieval"
    if decision.primary_family == "nlp_document_ai":
        return "text_classification"
    if decision.primary_family == "configurational_qca":
        return "configurational_qca"
    if decision.primary_family == "necessity_nca":
        return "necessity_nca"
    if decision.primary_family == "social_network_analysis":
        return "social_network_analysis"
    if decision.primary_family == "graph_learning":
        return "graph_learning"
    if decision.primary_family == "vision_document":
        return "vision_document"
    if decision.primary_family == "mixed_method_synthesis":
        return "mixed_method_synthesis"
    return "unsupported"
