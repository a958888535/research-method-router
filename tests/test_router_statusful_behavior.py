from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from router.models import RouteStatus  # noqa: E402
from router.router import MethodRouter  # noqa: E402


def test_router_routes_pure_chinese_prompt_to_econometrics() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("检验公司治理是否影响碳信息披露质量，并输出可解释的回归系数表。")

    assert decision.route_status == RouteStatus.READY
    assert decision.primary_family == "econometrics"
    assert decision.confidence is not None


def test_router_routes_mixed_language_prompt_to_nlp() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("请用 annual report 文本识别 greenwashing 风险，并生成分类报告。")

    assert decision.route_status == RouteStatus.READY
    assert decision.primary_family == "nlp_document_ai"
    assert decision.ranked_families == ["nlp_document_ai"]


def test_router_returns_unknown_when_no_meaningful_cues_are_present() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("帮我看看这个东西，先给点建议。")

    assert decision.route_status == RouteStatus.UNKNOWN
    assert decision.primary_family is None
    assert decision.confidence is None
    assert decision.ranked_families == []
    assert decision.recommended_next_step


def test_router_requests_clarification_for_cross_family_conflict() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route(
        "我想研究 ESG 披露，既要识别政策因果效应，又要从 disclosure text 做分类预测。"
    )

    assert decision.route_status == RouteStatus.NEED_CLARIFICATION
    assert decision.primary_family in decision.ranked_families
    assert decision.confidence is None
    assert len(decision.ranked_families) <= 3
    assert "econometrics" in decision.ranked_families
    assert "nlp_document_ai" in decision.ranked_families
    assert len(decision.clarification_questions) == 3


def test_router_requests_clarification_when_key_data_shape_is_missing() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("我想做企业碳风险研究，请帮我选最合适的方法。")

    assert decision.route_status == RouteStatus.NEED_CLARIFICATION
    assert decision.primary_family in decision.ranked_families
    assert decision.confidence is None
    assert decision.clarification_reason
    assert decision.missing_slots
