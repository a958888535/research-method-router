from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CLI = ROOT / "scripts" / "research_cli.py"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from router.models import (  # noqa: E402
    InteractionMode,
    RequestedEstimatorSupport,
    SpecificationLevel,
    WorkflowMode,
)
from router.router import MethodRouter  # noqa: E402


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def test_implicit_effect_prompt_enters_consultative_guidance_mode() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("Analyze how governance affects carbon disclosure quality.")

    assert decision.primary_family == "econometrics"
    assert decision.workflow_mode == WorkflowMode.DIAGNOSE_THEN_SCAFFOLD
    assert decision.interaction_mode == InteractionMode.CONSULTATIVE_GUIDANCE
    assert decision.specification_level == SpecificationLevel.IMPLICIT
    assert decision.buildable_pipeline == "regression"
    assert decision.requested_estimator_support == RequestedEstimatorSupport.NATIVE
    assert decision.recommended_estimators
    assert decision.required_inputs
    assert decision.next_actions


def test_explicit_qca_prompt_enters_execution_blueprint_mode() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("Use fsQCA to analyze pathways to strong ESG disclosure.")

    assert decision.primary_family == "configurational_qca"
    assert decision.workflow_mode == WorkflowMode.DIRECT_SCAFFOLD_AND_RUN
    assert decision.interaction_mode == InteractionMode.EXECUTION_BLUEPRINT
    assert decision.specification_level == SpecificationLevel.MODEL_EXPLICIT
    assert decision.requested_estimator_support == RequestedEstimatorSupport.NATIVE
    assert decision.buildable_pipeline == "configurational_qca"
    assert decision.recommended_estimators[0] == "fsQCA"


def test_explicit_ml_model_prompt_is_marked_as_mapped_when_runtime_is_normalized() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("Use XGBoost to predict financial distress from firm-level data.")

    assert decision.primary_family == "classical_ml"
    assert decision.workflow_mode == WorkflowMode.DIRECT_SCAFFOLD_AND_RUN
    assert decision.interaction_mode == InteractionMode.EXECUTION_BLUEPRINT
    assert decision.specification_level == SpecificationLevel.MODEL_EXPLICIT
    assert decision.requested_estimator_support == RequestedEstimatorSupport.MAPPED
    assert "XGBoost" in decision.recommended_estimators


def test_diagnose_cli_writes_compact_structured_output(tmp_path: Path) -> None:
    output_path = tmp_path / "diagnosis.json"
    report_path = tmp_path / "diagnosis.md"

    _run_cli(
        "diagnose",
        "--prompt",
        "Analyze board governance effects on carbon disclosure quality.",
        "--output",
        str(output_path),
        "--report-output",
        str(report_path),
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")

    assert payload["workflow_mode"] == "diagnose_then_scaffold"
    assert payload["interaction_mode"] == "consultative_guidance"
    assert payload["specification_level"] == "implicit"
    assert payload["recommended_estimators"]
    assert "Research Diagnosis" in report
    assert "Recommended Estimators" in report
    assert "Next Actions" in report


def test_clarification_keeps_default_primary_family_for_follow_on_scaffolding() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route(
        "I want to study ESG disclosure using both causal inference and disclosure text classification."
    )

    assert decision.route_status.value == "need_clarification"
    assert decision.primary_family is not None
    assert decision.primary_family == decision.ranked_families[0]
    assert decision.interaction_mode == InteractionMode.CONSULTATIVE_GUIDANCE
    assert decision.preferred_outputs


def test_hidden_extension_request_can_be_guidance_only() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("Use HGT for heterogeneous graph classification in a fraud network.")

    assert decision.primary_family == "graph_learning"
    assert decision.interaction_mode == InteractionMode.EXECUTION_BLUEPRINT
    assert decision.requested_estimator_support == RequestedEstimatorSupport.GUIDANCE_ONLY
    assert decision.requested_estimator is not None
