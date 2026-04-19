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

from router.hints import RouteContextHints  # noqa: E402
from router.router import MethodRouter  # noqa: E402


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def _write_panel_dataset(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "firm_id": ["A", "A", "B", "B", "C", "C", "D", "D"],
            "year": [2021, 2022, 2021, 2022, 2021, 2022, 2021, 2022],
            "governance": [72, 74, 61, 63, 80, 82, 55, 58],
            "disclosure_score": [81.0, 84.0, 61.0, 64.0, 88.0, 90.0, 57.0, 59.0],
        }
    )
    path = tmp_path / "panel.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_text_dataset(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "document_id": [f"d{i}" for i in range(1, 7)],
            "text": [
                "audited transition plan and verified emissions",
                "broad green marketing statement without metrics",
                "clear emissions inventory and external assurance",
                "ambiguous sustainability slogans without baseline",
                "quantified pathway with carbon targets",
                "vague eco-friendly claims in disclosure",
            ],
            "label": [0, 1, 0, 1, 0, 1],
        }
    )
    path = tmp_path / "text.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_router_uses_context_hints_to_resolve_vague_panel_prompt() -> None:
    router = MethodRouter.load_default(ROOT)

    decision = router.route(
        "分析公司治理对碳披露质量的影响。",
        hints=RouteContextHints(
            has_tabular_input=True,
            target_column="disclosure_score",
            entity_column="firm_id",
            time_column="year",
        ),
    )

    assert decision.route_status.value == "ready"
    assert decision.primary_family == "econometrics"
    assert decision.recommended_preset_id == "econ_panel_effect_analysis"
    assert decision.runtime_estimator == "fixed_effects"


def test_diagnose_cli_uses_input_hints_for_vague_text_prompt(tmp_path: Path) -> None:
    text_path = _write_text_dataset(tmp_path)
    output_path = tmp_path / "diagnosis.json"

    _run_cli(
        "diagnose",
        "--prompt",
        "帮我做漂绿文本研究。",
        "--text-input",
        str(text_path),
        "--label-column",
        "label",
        "--output",
        str(output_path),
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["route_status"] == "ready"
    assert payload["primary_family"] == "nlp_document_ai"
    assert payload["recommended_preset_id"] == "nlp_disclosure_text_classification"


def test_build_run_package_uses_context_hints_for_vague_effect_prompt(tmp_path: Path) -> None:
    tabular_path = _write_panel_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "分析公司治理对碳披露质量的影响。",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "disclosure_score",
        "--entity-column",
        "firm_id",
        "--time-column",
        "year",
        "--run-id",
        "hinted-panel",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    routing = json.loads((package_dir / "routing_decision.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))

    assert routing["route_status"] == "ready"
    assert routing["recommended_preset_id"] == "econ_panel_effect_analysis"
    assert config["task"]["pipeline_name"] == "regression"
    assert config["modeling"]["estimator"] == "fixed_effects"
