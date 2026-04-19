from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from execution.tasks import (  # noqa: E402
    deep_learning,
    mixed_method_synthesis,
    regression,
    tabular_prediction,
    text_classification,
)


def _prepare_package_dir(tmp_path: Path) -> Path:
    package_dir = tmp_path / "package"
    (package_dir / "prepared").mkdir(parents=True, exist_ok=True)
    (package_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (package_dir / "reports").mkdir(parents=True, exist_ok=True)
    return package_dir


def _write_panel_dataset(path: Path) -> None:
    frame = pd.DataFrame(
        {
            "firm_id": ["A", "A", "B", "B", "C", "C", "D", "D"],
            "year": [2021, 2022, 2021, 2022, 2021, 2022, 2021, 2022],
            "governance": [72, 74, 61, 63, 80, 82, 55, 58],
            "leverage": [0.20, 0.24, 0.51, 0.49, 0.18, 0.22, 0.60, 0.57],
            "disclosure_score": [81.0, 84.0, 61.0, 64.0, 88.0, 90.0, 57.0, 59.0],
        }
    )
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _write_text_dataset(path: Path, *, with_label: bool) -> None:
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
            "entity_id": ["A", "B", "C", "D", "A", "B", "C", "D"],
        }
    )
    if with_label:
        frame["label"] = [0, 1, 0, 1, 0, 1, 0, 1]
    frame["text_length_chars"] = frame["text"].map(len)
    frame["text_length_words"] = frame["text"].map(lambda value: len(value.split()))
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _write_prediction_dataset(path: Path) -> None:
    frame = pd.DataFrame(
        {
            "firm_id": ["A", "B", "C", "D", "E", "F"],
            "governance": [72, 61, 80, 55, 68, 59],
            "leverage": [0.20, 0.45, 0.18, 0.60, 0.31, 0.52],
            "distress_label": [0, 1, 0, 1, 0, 1],
        }
    )
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def test_regression_fixed_effects_includes_entity_and_time_dummies(tmp_path: Path) -> None:
    package_dir = _prepare_package_dir(tmp_path)
    _write_panel_dataset(package_dir / "prepared" / "tabular_clean.csv")

    config = {
        "columns": {
            "target_column": "disclosure_score",
            "entity_column": "firm_id",
            "time_column": "year",
        },
        "modeling": {"estimator": "fixed_effects"},
    }

    regression.run_regression_package(package_dir, config)

    coefficients = pd.read_csv(package_dir / "artifacts" / "coefficients.csv")
    assert coefficients["feature"].str.startswith("firm_id_").any()
    assert coefficients["feature"].str.startswith("year_").any()


def test_deep_learning_text_fallback_uses_text_pipeline_when_torch_is_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    package_dir = _prepare_package_dir(tmp_path)
    _write_text_dataset(package_dir / "prepared" / "text_clean.csv", with_label=True)

    config = {
        "data": {"text_path": str(package_dir / "prepared" / "text_clean.csv"), "tabular_path": None},
        "columns": {
            "text_column": "text",
            "label_column": "label",
            "document_id_column": "document_id",
            "target_column": None,
            "time_column": None,
        },
        "modeling": {"estimator": "torch_text_mlp"},
    }
    monkeypatch.setattr(deep_learning, "_torch_available", lambda: False)

    deep_learning.run_deep_learning_package(package_dir, config)

    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(package_dir / "artifacts" / "predictions.csv")
    assert metrics["framework"] == "sklearn_fallback"
    assert metrics["backend"] == "sklearn_text_fallback"
    assert "document_id" in predictions.columns
    assert not predictions.empty


def test_mixed_method_without_text_labels_keeps_text_signal_unknown(tmp_path: Path) -> None:
    package_dir = _prepare_package_dir(tmp_path)
    _write_panel_dataset(package_dir / "prepared" / "tabular_clean.csv")
    _write_text_dataset(package_dir / "prepared" / "text_clean.csv", with_label=False)

    config = {
        "data": {
            "tabular_path": str(package_dir / "prepared" / "tabular_clean.csv"),
            "text_path": str(package_dir / "prepared" / "text_clean.csv"),
        },
        "columns": {
            "target_column": "disclosure_score",
            "entity_column": "firm_id",
            "label_column": None,
        },
    }

    mixed_method_synthesis.run_mixed_method_package(package_dir, config)

    triangulation = pd.read_csv(package_dir / "artifacts" / "triangulation_matrix.csv")
    summary = json.loads((package_dir / "artifacts" / "synthesis_summary.json").read_text(encoding="utf-8"))
    assert set(triangulation["text_signal"]) == {"unknown"}
    assert set(triangulation["alignment_status"]) == {"partial"}
    assert summary["integration_readiness"] == "partial"


def test_mixed_method_requires_overlap_for_ready_integration(tmp_path: Path) -> None:
    package_dir = _prepare_package_dir(tmp_path)
    _write_panel_dataset(package_dir / "prepared" / "tabular_clean.csv")

    text = pd.DataFrame(
        {
            "document_id": ["x1", "x2", "x3", "x4"],
            "text": ["a", "b", "c", "d"],
            "entity_id": ["X", "Y", "Z", "W"],
            "label": [1, 0, 1, 0],
            "text_length_chars": [10, 12, 14, 16],
            "text_length_words": [1, 1, 1, 1],
        }
    )
    text.to_csv(package_dir / "prepared" / "text_clean.csv", index=False, encoding="utf-8-sig")

    config = {
        "data": {
            "tabular_path": str(package_dir / "prepared" / "tabular_clean.csv"),
            "text_path": str(package_dir / "prepared" / "text_clean.csv"),
        },
        "columns": {
            "target_column": "disclosure_score",
            "entity_column": "firm_id",
            "label_column": "label",
        },
    }

    mixed_method_synthesis.run_mixed_method_package(package_dir, config)

    summary = json.loads((package_dir / "artifacts" / "synthesis_summary.json").read_text(encoding="utf-8"))
    assert summary["overlap_entity_count"] == 0
    assert summary["integration_readiness"] == "partial"


def test_tabular_prediction_uses_precomputed_split_assignment(tmp_path: Path) -> None:
    package_dir = _prepare_package_dir(tmp_path)
    _write_prediction_dataset(package_dir / "prepared" / "tabular_clean.csv")
    pd.DataFrame(
        [
            {"source_modality": "tabular", "split_name": "train", "split_strategy": "manual_override", "row_position": 0},
            {"source_modality": "tabular", "split_name": "train", "split_strategy": "manual_override", "row_position": 1},
            {"source_modality": "tabular", "split_name": "train", "split_strategy": "manual_override", "row_position": 2},
            {"source_modality": "tabular", "split_name": "train", "split_strategy": "manual_override", "row_position": 3},
            {"source_modality": "tabular", "split_name": "test", "split_strategy": "manual_override", "row_position": 4},
            {"source_modality": "tabular", "split_name": "test", "split_strategy": "manual_override", "row_position": 5},
        ]
    ).to_csv(package_dir / "prepared" / "split_assignment.csv", index=False, encoding="utf-8-sig")

    config = {
        "data": {"split_assignment_path": str(package_dir / "prepared" / "split_assignment.csv")},
        "columns": {"target_column": "distress_label"},
        "modeling": {"estimator": "baseline_plus_tree", "runtime_estimator": "baseline_plus_tree"},
    }

    tabular_prediction.run_prediction_package(package_dir, config)

    predictions = pd.read_csv(package_dir / "artifacts" / "predictions.csv")
    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert set(predictions["row_id"]) == {4, 5}
    assert metrics["split_source"] == "prepared_split_assignment"
    assert metrics["split_strategy"] == "manual_override"


def test_text_classification_uses_precomputed_split_assignment(tmp_path: Path) -> None:
    package_dir = _prepare_package_dir(tmp_path)
    _write_text_dataset(package_dir / "prepared" / "text_clean.csv", with_label=True)
    pd.DataFrame(
        [
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d1"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d2"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d3"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d4"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d5"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d6"},
            {"source_modality": "text", "split_name": "test", "split_strategy": "manual_override", "document_id": "d7"},
            {"source_modality": "text", "split_name": "test", "split_strategy": "manual_override", "document_id": "d8"},
        ]
    ).to_csv(package_dir / "prepared" / "split_assignment.csv", index=False, encoding="utf-8-sig")

    config = {
        "data": {"split_assignment_path": str(package_dir / "prepared" / "split_assignment.csv")},
        "columns": {
            "text_column": "text",
            "label_column": "label",
            "document_id_column": "document_id",
        },
        "modeling": {"estimator": "tfidf_logistic_regression", "runtime_estimator": "tfidf_logistic_regression"},
    }

    text_classification.run_text_classification_package(package_dir, config)

    predictions = pd.read_csv(package_dir / "artifacts" / "text_predictions.csv")
    metrics = json.loads((package_dir / "artifacts" / "label_metrics.json").read_text(encoding="utf-8"))
    assert set(predictions["document_id"]) == {"d7", "d8"}
    assert metrics["split_source"] == "prepared_split_assignment"
    assert metrics["split_strategy"] == "manual_override"


def test_deep_learning_text_fallback_uses_precomputed_split_assignment(tmp_path: Path, monkeypatch) -> None:
    package_dir = _prepare_package_dir(tmp_path)
    _write_text_dataset(package_dir / "prepared" / "text_clean.csv", with_label=True)
    pd.DataFrame(
        [
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d1"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d2"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d3"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d4"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d5"},
            {"source_modality": "text", "split_name": "train", "split_strategy": "manual_override", "document_id": "d6"},
            {"source_modality": "text", "split_name": "test", "split_strategy": "manual_override", "document_id": "d7"},
            {"source_modality": "text", "split_name": "test", "split_strategy": "manual_override", "document_id": "d8"},
        ]
    ).to_csv(package_dir / "prepared" / "split_assignment.csv", index=False, encoding="utf-8-sig")

    config = {
        "data": {
            "text_path": str(package_dir / "prepared" / "text_clean.csv"),
            "split_assignment_path": str(package_dir / "prepared" / "split_assignment.csv"),
        },
        "columns": {
            "text_column": "text",
            "label_column": "label",
            "document_id_column": "document_id",
            "target_column": None,
            "time_column": None,
        },
        "modeling": {"estimator": "torch_text_mlp"},
    }
    monkeypatch.setattr(deep_learning, "_torch_available", lambda: False)

    deep_learning.run_deep_learning_package(package_dir, config)

    predictions = pd.read_csv(package_dir / "artifacts" / "predictions.csv")
    metrics = json.loads((package_dir / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    assert set(predictions["document_id"]) == {"d7", "d8"}
    assert metrics["split_source"] == "prepared_split_assignment"
    assert metrics["split_strategy"] == "manual_override"
