from __future__ import annotations

import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from router.router import MethodRouter  # noqa: E402
from router.models import RouteStatus  # noqa: E402


SKILL_ROOT = ROOT / ".agents" / "skills" / "research-method-router"


def load_examples() -> list[dict[str, str]]:
    payload = yaml.safe_load(
        (SKILL_ROOT / "examples" / "routing_examples.yaml").read_text(encoding="utf-8")
    )
    return payload["examples"]


def test_router_loads_default_assets() -> None:
    router = MethodRouter.load_default(ROOT)
    assert router.registry.method_families
    assert router.intent_schema
    assert router.method_rules
    assert router.domain_rules


def test_router_maps_curated_examples_to_expected_primary_family() -> None:
    router = MethodRouter.load_default(ROOT)

    for example in load_examples():
        decision = router.route(example["prompt"])
        assert decision.primary_family == example["expected_method_family"], example["prompt"]


def test_router_never_defaults_to_run_everything() -> None:
    router = MethodRouter.load_default(ROOT)
    decision = router.route("I have a messy ESG dataset. Help me choose a method.")

    assert decision.primary_family != "all_methods"
    assert decision.route_status == RouteStatus.NEED_CLARIFICATION
    assert len(decision.ranked_families) <= 3


def test_router_prefers_interpretable_explanatory_methods() -> None:
    router = MethodRouter.load_default(ROOT)
    decision = router.route(
        "Test whether governance affects carbon disclosure quality with interpretable coefficients."
    )

    assert decision.primary_family == "econometrics"


def test_router_distinguishes_sna_from_gnn() -> None:
    router = MethodRouter.load_default(ROOT)

    sna_decision = router.route("Analyze board interlock network centrality and communities.")
    gnn_decision = router.route("Use a GNN to predict links in an ownership network.")

    assert sna_decision.primary_family == "social_network_analysis"
    assert gnn_decision.primary_family == "graph_learning"


def test_router_handles_true_ambiguity_with_shortlist() -> None:
    router = MethodRouter.load_default(ROOT)
    decision = router.route(
        "I want to study ESG disclosure using both causal inference and disclosure text signals."
    )

    assert decision.primary_family in {
        "econometrics",
        "nlp_document_ai",
        "mixed_method_synthesis",
    }
    assert len(decision.ranked_families) <= 3
    assert decision.ranked_families[0] == decision.primary_family
