from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CLI = ROOT / "scripts" / "research_cli.py"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from router.router import MethodRouter  # noqa: E402


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def _write_tabular_dataset(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "firm_id": ["A", "A", "B", "B", "C", "C", "D", "D"],
            "year": [2021, 2022, 2021, 2022, 2021, 2022, 2021, 2022],
            "governance": [72, 74, 61, 63, 80, 82, 55, 58],
            "leverage": [0.20, 0.24, 0.51, 0.49, 0.18, 0.22, 0.60, 0.57],
            "disclosure_score": [81.0, 84.0, 61.0, 64.0, 88.0, 90.0, 57.0, 59.0],
            "distress_label": [0, 0, 1, 1, 0, 0, 1, 1],
        }
    )
    path = tmp_path / "firms.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_text_dataset(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "document_id": [f"d{i}" for i in range(1, 9)],
            "text": [
                "verified emissions and audited transition target",
                "ambitious green claims without baseline data",
                "science based targets and third party assurance",
                "vague sustainability leadership statements",
                "audited carbon metrics and detailed pathway",
                "marketing style climate language without evidence",
                "clear disclosure of emissions inventory",
                "broad eco friendly claims without methodology",
            ],
        }
    )
    path = tmp_path / "reports.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_router_assigns_panel_preset_for_effect_analysis() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("Estimate the effect of governance on carbon disclosure using panel data.")

    assert decision.primary_family == "econometrics"
    assert decision.recommended_preset_id == "econ_panel_effect_analysis"
    assert decision.recommended_pipeline_name == "regression"
    assert decision.runtime_estimator == "fixed_effects"


def test_router_assigns_guidance_only_preset_for_retrieval_requests() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route("Retrieve and rerank carbon disclosure passages from annual reports.")

    assert decision.primary_family == "nlp_document_ai"
    assert decision.recommended_preset_id == "nlp_disclosure_retrieval_setup"
    assert decision.recommended_pipeline_name == "text_retrieval"
    assert decision.preset_execution_mode == "runnable"


def test_build_run_package_keeps_explicit_xgboost_request(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Use XGBoost to predict financial distress from firm-level data.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "distress_label",
        "--run-id",
        "xgboost-preset",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["task"]["preset_id"] == "ml_financial_distress_prediction"
    assert config["modeling"]["requested_estimator"] == "XGBoost"
    assert config["modeling"]["estimator"] == "xgboost_or_gradient_boosting"

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["requested_estimator"] == "XGBoost"
    assert metrics["runtime_estimator"] == "xgboost_or_gradient_boosting"


def test_build_run_package_uses_text_retrieval_pipeline_for_retrieval_preset(tmp_path: Path) -> None:
    text_path = _write_text_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Retrieve and rerank carbon disclosure passages from annual reports.",
        "--text-input",
        str(text_path),
        "--run-id",
        "retrieval-guidance",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    route_summary = (package_dir / "reports" / "route_summary.md").read_text(encoding="utf-8")
    research_brief = (package_dir / "reports" / "research_brief.md").read_text(encoding="utf-8")

    assert manifest["pipeline_name"] == "text_retrieval"
    assert config["task"]["pipeline_name"] == "text_retrieval"
    assert config["task"]["preset_id"] == "nlp_disclosure_retrieval_setup"
    assert "text_retrieval" in route_summary
    assert "NLPResult" in research_brief
