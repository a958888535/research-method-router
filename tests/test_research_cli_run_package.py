from __future__ import annotations

import json
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "research_cli.py"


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
            "size": [11.2, 11.4, 10.1, 10.3, 11.8, 12.0, 9.9, 10.0],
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
            "label": [0, 1, 0, 1, 0, 1, 0, 1],
            "entity_id": ["A", "B", "C", "D", "E", "F", "G", "H"],
        }
    )
    path = tmp_path / "reports.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_qca_dataset(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "firm_id": ["A", "B", "C", "D", "E", "F"],
            "governance": [0.9, 0.8, 0.4, 0.3, 0.7, 0.2],
            "assurance": [1, 1, 0, 0, 1, 0],
            "stakeholder_pressure": [0.8, 0.6, 0.3, 0.4, 0.9, 0.2],
            "high_carbon_performance": [1, 1, 0, 0, 1, 0],
        }
    )
    path = tmp_path / "qca.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_nca_dataset(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "firm_id": ["A", "B", "C", "D", "E", "F"],
            "board_independence": [0.85, 0.80, 0.75, 0.40, 0.35, 0.20],
            "assurance": [0.90, 0.82, 0.70, 0.45, 0.33, 0.15],
            "esg_disclosure": [0.88, 0.84, 0.78, 0.50, 0.38, 0.22],
        }
    )
    path = tmp_path / "nca.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_edge_list_dataset(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "source": ["A", "A", "B", "C", "D", "E", "F"],
            "target": ["B", "C", "C", "D", "E", "F", "A"],
            "weight": [1, 1, 2, 1, 1, 1, 1],
            "year": [2023, 2023, 2023, 2023, 2023, 2023, 2023],
        }
    )
    path = tmp_path / "edges.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_time_series_dataset(tmp_path: Path) -> Path:
    rows = []
    for day in range(1, 25):
        rows.append(
            {
                "asset_id": "EUA",
                "trade_date": f"2024-01-{day:02d}",
                "allowance_price": 80 + day * 0.7 + (day % 3) * 1.1,
                "volume": 1000 + day * 15,
                "temperature_index": 12 + (day % 5),
            }
        )
    path = tmp_path / "carbon_prices.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_policy_panel_dataset(tmp_path: Path) -> Path:
    rows = []
    for firm_id, treated in [("A", 1), ("B", 1), ("C", 0), ("D", 0)]:
        for year in [2019, 2020, 2021, 2022]:
            post = int(year >= 2021)
            governance = 60 + (ord(firm_id) - ord("A")) * 4 + year - 2019
            outcome = 50 + governance * 0.2 + treated * post * 6 + post * 1.5
            rows.append(
                {
                    "firm_id": firm_id,
                    "year": year,
                    "treated": treated,
                    "post_period": post,
                    "governance": governance,
                    "policy_outcome": outcome,
                }
            )
    path = tmp_path / "policy_panel.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_vision_manifest(tmp_path: Path) -> Path:
    image_dir = tmp_path / "vision_pages"
    image_dir.mkdir(parents=True, exist_ok=True)

    table_path = image_dir / "table_page.png"
    signature_path = image_dir / "signature_page.png"

    table_image = Image.new("RGB", (320, 420), "white")
    table_draw = ImageDraw.Draw(table_image)
    for x in [40, 120, 200, 280]:
        table_draw.line((x, 60, x, 260), fill="black", width=2)
    for y in [60, 110, 160, 210, 260]:
        table_draw.line((40, y, 280, y), fill="black", width=2)
    table_image.save(table_path)

    signature_image = Image.new("RGB", (320, 420), "white")
    signature_draw = ImageDraw.Draw(signature_image)
    signature_draw.rectangle((20, 300, 300, 380), outline="black", width=1)
    signature_draw.line((50, 340, 90, 320, 140, 360, 200, 330, 250, 350), fill="black", width=3)
    signature_image.save(signature_path)

    manifest = pd.DataFrame(
        [
            {"document_id": "doc-1", "page_id": "p1", "image_path": str(table_path)},
            {"document_id": "doc-2", "page_id": "p1", "image_path": str(signature_path)},
        ]
    )
    manifest_path = tmp_path / "vision_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return manifest_path


def test_build_run_package_and_execute_regression(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Estimate the effect of governance on carbon disclosure using panel data.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "disclosure_score",
        "--entity-column",
        "firm_id",
        "--time-column",
        "year",
        "--run-id",
        "regression-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    assert package_dir.exists()
    assert (package_dir / "request.json").exists()
    assert (package_dir / "routing_decision.json").exists()
    assert (package_dir / "manifest.json").exists()
    assert (package_dir / "config.yaml").exists()
    assert (package_dir / "prepared" / "tabular_clean.csv").exists()
    assert (package_dir / "pipeline" / "task.py").exists()
    assert (package_dir / "run.py").exists()
    assert (package_dir / "reports" / "route_summary.md").exists()

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    coefficients = pd.read_csv(package_dir / "artifacts" / "coefficients.csv")
    assert metrics["task_type"] == "regression"
    assert metrics["estimator"] == "fixed_effects"
    assert manifest["pipeline_name"] == "regression"
    assert config["modeling"]["estimator"] == "fixed_effects"
    assert config["data"]["split_recommendation_path"].endswith("split_recommendation.csv")
    assert config["data"]["split_assignment_path"].endswith("split_assignment.csv")
    assert coefficients["feature"].str.startswith("firm_id_").any()
    assert coefficients["feature"].str.startswith("year_").any()
    assert (package_dir / "reports" / "result_report.md").exists()


def test_build_run_package_and_execute_tabular_prediction(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Predict financial distress from tabular financial ratios.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "distress_label",
        "--run-id",
        "prediction-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(package_dir / "artifacts" / "predictions.csv")
    feature_importance = pd.read_csv(package_dir / "artifacts" / "feature_importance.csv")
    assert metrics["task_type"] == "classification"
    assert metrics["split_source"] == "prepared_split_assignment"
    assert not predictions.empty
    assert not feature_importance.empty
    assert (package_dir / "reports" / "model_card.md").exists()


def test_build_run_package_and_execute_text_classification(tmp_path: Path) -> None:
    text_path = _write_text_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Classify greenwashing risk from disclosure text.",
        "--text-input",
        str(text_path),
        "--label-column",
        "label",
        "--run-id",
        "text-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "label_metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(package_dir / "artifacts" / "text_predictions.csv")
    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    assert metrics["task_type"] == "text_classification"
    assert metrics["split_source"] == "prepared_split_assignment"
    assert not predictions.empty
    assert config["data"]["split_assignment_path"].endswith("split_assignment.csv")
    assert config["data"]["text_chunks_path"].endswith("text_chunks.csv")
    assert config["data"]["label_profile_path"].endswith("label_profile.csv")
    assert (package_dir / "reports" / "text_classification_report.md").exists()


def test_build_run_package_and_execute_text_retrieval(tmp_path: Path) -> None:
    text_path = _write_text_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Retrieve climate-risk passages about audited emissions and transition targets.",
        "--text-input",
        str(text_path),
        "--run-id",
        "retrieval-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "retrieval_metrics.json").read_text(encoding="utf-8"))
    retrieval = pd.read_csv(package_dir / "artifacts" / "retrieval_results.csv")
    extraction = pd.read_csv(package_dir / "artifacts" / "extraction_scaffold.csv")
    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    assert metrics["task_type"] == "text_retrieval"
    assert metrics["backend"] in {"tfidf_sparse_retrieval", "embedding_rerank"}
    assert not retrieval.empty
    assert not extraction.empty
    assert config["data"]["text_chunks_path"].endswith("text_chunks.csv")
    assert (package_dir / "reports" / "text_retrieval_report.md").exists()


def test_build_run_package_renders_need_clarification_report(tmp_path: Path) -> None:
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "我想做企业碳风险研究，请帮我选最合适的方法。",
        "--run-id",
        "clarify-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    routing = json.loads((package_dir / "routing_decision.json").read_text(encoding="utf-8"))
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    report = (package_dir / "reports" / "clarification_report.md").read_text(encoding="utf-8")
    research_brief = (package_dir / "reports" / "research_brief.md").read_text(encoding="utf-8")

    assert routing["route_status"] == "need_clarification"
    assert manifest["route_status"] == "need_clarification"
    assert config["task"]["route_status"] == "need_clarification"
    assert "Clarification" in report
    assert "- " in report
    assert "Research Question" in research_brief


def test_build_run_package_and_execute_qca(tmp_path: Path) -> None:
    tabular_path = _write_qca_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Find configurations leading to high carbon performance.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "high_carbon_performance",
        "--run-id",
        "qca-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    calibrated_sets = pd.read_csv(package_dir / "artifacts" / "calibrated_sets.csv")
    truth_table = pd.read_csv(package_dir / "artifacts" / "truth_table.csv")
    solution_terms = pd.read_csv(package_dir / "artifacts" / "solution_terms.csv")
    metrics = json.loads((package_dir / "artifacts" / "qca_metrics.json").read_text(encoding="utf-8"))
    fit_metrics = json.loads((package_dir / "artifacts" / "fit_metrics.json").read_text(encoding="utf-8"))
    assert manifest["pipeline_name"] == "configurational_qca"
    assert not calibrated_sets.empty
    assert not truth_table.empty
    assert "term" in solution_terms.columns
    assert metrics["task_type"] == "configurational_qca"
    assert fit_metrics["task_type"] == "configurational_qca"
    assert metrics["variant"] in {"fsQCA", "csQCA", "mvQCA"}
    assert (package_dir / "reports" / "qca_report.md").exists()


def test_build_run_package_and_execute_nca(tmp_path: Path) -> None:
    tabular_path = _write_nca_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Identify necessary conditions for high ESG disclosure.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "esg_disclosure",
        "--run-id",
        "nca-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    bottleneck = pd.read_csv(package_dir / "artifacts" / "bottleneck_table.csv")
    metrics = json.loads((package_dir / "artifacts" / "nca_metrics.json").read_text(encoding="utf-8"))
    assert not bottleneck.empty
    assert metrics["task_type"] == "necessity_nca"
    assert metrics["variant"] in {"ceiling_line_baseline", "bottleneck_table"}
    assert (package_dir / "reports" / "nca_report.md").exists()


def test_build_run_package_and_execute_sna(tmp_path: Path) -> None:
    edge_path = _write_edge_list_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Analyze board interlock network centrality and communities.",
        "--tabular-input",
        str(edge_path),
        "--run-id",
        "sna-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    assert (package_dir / "prepared" / "edge_list_clean.csv").exists()
    node_metrics = pd.read_csv(package_dir / "artifacts" / "node_metrics.csv")
    communities = pd.read_csv(package_dir / "artifacts" / "community_assignments.csv")
    summary = json.loads((package_dir / "artifacts" / "network_summary.json").read_text(encoding="utf-8"))
    assert not node_metrics.empty
    assert not communities.empty
    assert summary["task_type"] == "social_network_analysis"
    assert summary["variant"] in {"centrality_community", "centrality", "community", "ego_network"}
    assert (package_dir / "reports" / "network_report.md").exists()


def test_build_run_package_and_execute_graph_learning(tmp_path: Path) -> None:
    edge_path = _write_edge_list_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Use a GNN to predict links in an ownership network.",
        "--tabular-input",
        str(edge_path),
        "--run-id",
        "gnn-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    assert (package_dir / "prepared" / "edge_list_clean.csv").exists()
    predictions = pd.read_csv(package_dir / "artifacts" / "link_predictions.csv")
    split_manifest = json.loads((package_dir / "artifacts" / "split_manifest.json").read_text(encoding="utf-8"))
    train_history = pd.read_csv(package_dir / "artifacts" / "train_history.csv")
    metrics = json.loads((package_dir / "artifacts" / "graph_metrics.json").read_text(encoding="utf-8"))
    assert not predictions.empty
    assert not train_history.empty
    assert split_manifest["task_type"] == "graph_learning"
    assert metrics["task_type"] == "graph_learning"
    assert metrics["variant"] == "link_prediction"
    assert "torch_geometric_available" in metrics
    assert metrics["model_backend"] in {"pyg", "fallback"}
    assert (package_dir / "reports" / "graph_learning_report.md").exists()


def test_stepwise_cli_route_prepare_scaffold_run_regression(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    output_root = tmp_path / "exports"
    package_dir = output_root / "stepwise-regression"
    route_path = package_dir / "routing_decision.json"

    _run_cli(
        "route",
        "--prompt",
        "Estimate the effect of governance on carbon disclosure using panel data.",
        "--output",
        str(route_path),
    )
    _run_cli(
        "prepare",
        "--run-id",
        "stepwise-regression",
        "--output-root",
        str(output_root),
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "disclosure_score",
        "--entity-column",
        "firm_id",
        "--time-column",
        "year",
    )
    _run_cli(
        "scaffold",
        "--package-dir",
        str(package_dir),
        "--prompt",
        "Estimate the effect of governance on carbon disclosure using panel data.",
        "--routing-decision",
        str(route_path),
        "--prepared-manifest",
        str(package_dir / "prepared_manifest.json"),
    )
    _run_cli("run", "--package-dir", str(package_dir))

    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["pipeline_name"] == "regression"
    assert config["task"]["pipeline_name"] == "regression"
    assert (package_dir / "reports" / "result_report.md").exists()


def test_build_run_package_and_execute_deep_learning_scaffold(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Use TabNet to predict green bond default from structured issuer data.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "distress_label",
        "--run-id",
        "deep-learning-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(package_dir / "artifacts" / "predictions.csv")
    history = pd.read_csv(package_dir / "artifacts" / "training_history.csv")
    assert metrics["task_type"] == "deep_learning"
    if importlib.util.find_spec("torch") is not None:
        assert metrics["framework"] == "pytorch"
        assert metrics["backend"].startswith("torch_")
        assert (package_dir / "artifacts" / "model_state.pt").exists()
    else:
        assert metrics["framework"] == "sklearn_fallback"
    assert not predictions.empty
    assert not history.empty
    assert (package_dir / "reports" / "deep_learning_report.md").exists()


def test_build_run_package_and_execute_lstm_forecast(tmp_path: Path) -> None:
    tabular_path = _write_time_series_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Use LSTM to forecast carbon allowance prices from daily data.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "allowance_price",
        "--entity-column",
        "asset_id",
        "--time-column",
        "trade_date",
        "--run-id",
        "lstm-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(package_dir / "artifacts" / "predictions.csv")
    assert metrics["task_type"] == "deep_learning"
    assert metrics["backend"] in {"torch_lstm", "sklearn_fallback"}
    assert not predictions.empty
    assert (package_dir / "reports" / "deep_learning_report.md").exists()


def test_build_run_package_and_execute_did_event_study_baseline(tmp_path: Path) -> None:
    tabular_path = _write_policy_panel_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Estimate the DID effect of a disclosure policy shock on firm outcomes.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "policy_outcome",
        "--entity-column",
        "firm_id",
        "--time-column",
        "year",
        "--run-id",
        "did-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["task_type"] == "regression"
    assert metrics["estimator"] == "did_event_study_baseline"
    assert (package_dir / "artifacts" / "coefficients.csv").exists()


def test_build_run_package_and_execute_arima_sarimax_baseline(tmp_path: Path) -> None:
    tabular_path = _write_time_series_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Use ARIMA to forecast carbon allowance prices from daily data.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "allowance_price",
        "--entity-column",
        "asset_id",
        "--time-column",
        "trade_date",
        "--run-id",
        "arima-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["task_type"] == "regression"
    assert metrics["estimator"] == "arima_sarimax_baseline"
    assert (package_dir / "artifacts" / "coefficients.csv").exists()


def test_build_run_package_normalizes_gru_request_to_supported_runtime_estimator(tmp_path: Path) -> None:
    tabular_path = _write_time_series_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Use GRU to forecast carbon allowance prices from daily data.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "allowance_price",
        "--entity-column",
        "asset_id",
        "--time-column",
        "trade_date",
        "--run-id",
        "gru-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    config = yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["modeling"]["estimator"] == "torch_lstm"


def test_build_run_package_and_execute_clustering_variant(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Cluster firms based on governance, leverage, and disclosure patterns.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "disclosure_score",
        "--run-id",
        "cluster-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assignments = pd.read_csv(package_dir / "artifacts" / "cluster_assignments.csv")
    assert metrics["task_type"] == "clustering"
    assert not assignments.empty


def test_build_run_package_and_execute_anomaly_detection_variant(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Detect anomalous firms using financial ratios.",
        "--tabular-input",
        str(tabular_path),
        "--target-column",
        "distress_label",
        "--run-id",
        "anomaly-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(package_dir / "artifacts" / "anomaly_scores.csv")
    assert metrics["task_type"] == "anomaly_detection"
    assert not scores.empty


def test_build_run_package_and_execute_mixed_method_synthesis(tmp_path: Path) -> None:
    tabular_path = _write_tabular_dataset(tmp_path)
    text_path = _write_text_dataset(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Produce a mixed-method synthesis combining archival evidence and qualitative case notes.",
        "--tabular-input",
        str(tabular_path),
        "--text-input",
        str(text_path),
        "--target-column",
        "disclosure_score",
        "--label-column",
        "label",
        "--run-id",
        "mixed-method-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    _run_cli("run", "--package-dir", str(package_dir))

    evidence = pd.read_csv(package_dir / "artifacts" / "evidence_inventory.csv")
    alignment = pd.read_csv(package_dir / "artifacts" / "entity_alignment.csv")
    triangulation = pd.read_csv(package_dir / "artifacts" / "triangulation_matrix.csv")
    summary = json.loads((package_dir / "artifacts" / "synthesis_summary.json").read_text(encoding="utf-8"))
    assert not evidence.empty
    assert not alignment.empty
    assert not triangulation.empty
    assert summary["task_type"] == "mixed_method_synthesis"
    assert summary["integration_readiness"] in {"ready", "partial"}
    assert "convergence_count" in summary
    assert (package_dir / "reports" / "mixed_method_report.md").exists()


def test_build_run_package_and_execute_vision_document(tmp_path: Path) -> None:
    vision_manifest = _write_vision_manifest(tmp_path)
    output_root = tmp_path / "exports"

    result = _run_cli(
        "build-run-package",
        "--prompt",
        "Use scanned filings to detect table regions and signature blocks.",
        "--vision-input",
        str(vision_manifest),
        "--run-id",
        "vision-smoke",
        "--output-root",
        str(output_root),
    )
    package_dir = Path(result.stdout.strip())

    run_result = _run_cli("run", "--package-dir", str(package_dir))
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(package_dir / "artifacts" / "vision_predictions.csv")
    metrics = json.loads((package_dir / "artifacts" / "vision_metrics.json").read_text(encoding="utf-8"))

    assert run_result.stdout.strip() == "completed"
    assert manifest["pipeline_name"] == "vision_document"
    assert not predictions.empty
    assert metrics["task_type"] == "vision_document"
    assert metrics["variant"] in {"layout", "region", "page_level_classification"}
    assert (package_dir / "reports" / "vision_document_report.md").exists()
