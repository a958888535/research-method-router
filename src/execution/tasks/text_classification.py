from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from execution.tasks.shared import (
    default_index_split,
    load_split_assignment,
    load_text_data,
    split_indices_from_assignment,
    write_json,
    write_markdown,
)


def _transformers_available() -> bool:
    return importlib.util.find_spec("transformers") is not None


def run_text_classification_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_text_data(package_dir)
    text_column = config["columns"]["text_column"]
    label_column = config["columns"]["label_column"]
    requested_estimator = str(config["modeling"].get("requested_estimator") or config["modeling"]["estimator"])
    runtime_estimator = str(config["modeling"].get("runtime_estimator") or config["modeling"]["estimator"])
    assignment = load_split_assignment(
        package_dir,
        override_path=config.get("data", {}).get("split_assignment_path"),
        source_modality="text",
    )
    split_payload = split_indices_from_assignment(
        assignment,
        identifier_column=config["columns"]["document_id_column"],
        frame=frame,
    )
    if split_payload is None:
        train_idx, test_idx, split_meta = default_index_split(frame.index, frame[label_column])
    else:
        train_idx, test_idx, split_meta = split_payload

    X_train = frame.loc[train_idx, text_column]
    X_test = frame.loc[test_idx, text_column]
    y_train = frame.loc[train_idx, label_column]
    y_test = frame.loc[test_idx, label_column]

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train_features, y_train)
    predictions = model.predict(X_test_features)

    metrics = {
        "task_type": "text_classification",
        "requested_estimator": requested_estimator,
        "runtime_estimator": runtime_estimator,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "transformer_scaffold_available": _transformers_available() and len(frame) >= 100,
        **split_meta,
    }

    prediction_frame = pd.DataFrame(
        {
            "document_id": frame.loc[test_idx, config["columns"]["document_id_column"]].to_numpy(),
            "actual": y_test.to_numpy(),
            "prediction": predictions,
        }
    )

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    prediction_frame.to_csv(
        artifacts_dir / "text_predictions.csv", index=False, encoding="utf-8-sig"
    )
    write_json(artifacts_dir / "label_metrics.json", metrics)
    write_markdown(
        reports_dir / "text_classification_report.md",
        [
            "# Text Classification Report",
            "",
            f"- Requested estimator: {requested_estimator}",
            f"- Runtime estimator: {runtime_estimator}",
            f"- Split source: {metrics['split_source']}",
            f"- Split strategy: {metrics['split_strategy']}",
            "- Baseline: TF-IDF + LogisticRegression",
            f"- Transformer scaffold available: {metrics['transformer_scaffold_available']}",
            "",
            "## Metrics",
            f"- Accuracy: {metrics['accuracy']}",
            f"- F1: {metrics['f1']}",
        ],
    )
    return {
        "status": "completed",
        "artifact_files": ["artifacts/text_predictions.csv", "artifacts/label_metrics.json"],
        "report_files": ["reports/text_classification_report.md", "reports/route_summary.md"],
    }
