from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EngineAdapter:
    name: str
    libraries: list[str]
    supported_families: list[str]
    notes: str


ENGINE_ADAPTERS = {
    "python": EngineAdapter(
        name="python",
        libraries=[
            "statsmodels",
            "linearmodels",
            "scikit-learn",
            "xgboost",
            "lightgbm",
            "catboost",
            "pytorch",
            "pytorch-geometric",
        ],
        supported_families=[
            "econometrics",
            "classical_ml",
            "deep_learning",
            "nlp_document_ai",
            "social_network_analysis",
            "graph_learning",
            "vision_document",
            "mixed_method_synthesis",
        ],
        notes="Default backend for quantitative, predictive, NLP, SNA, and GNN workflows.",
    ),
    "r": EngineAdapter(
        name="r",
        libraries=["QCA", "QCApro", "SetMethods", "NCA"],
        supported_families=["configurational_qca", "necessity_nca"],
        notes="Preferred backend for QCA and NCA because the method ecosystem is most mature in R.",
    ),
    "shell": EngineAdapter(
        name="shell",
        libraries=["bash", "powershell"],
        supported_families=["mixed_method_synthesis", "vision_document"],
        notes="Deterministic wrapper layer for validation, report generation, and orchestration hooks.",
    ),
}


def recommend_backend(family: str) -> EngineAdapter:
    for adapter in ENGINE_ADAPTERS.values():
        if family in adapter.supported_families:
            return adapter
    return ENGINE_ADAPTERS["python"]
