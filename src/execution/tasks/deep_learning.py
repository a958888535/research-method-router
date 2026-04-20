from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.neural_network import MLPClassifier, MLPRegressor

from execution.tasks.shared import (
    default_index_split,
    is_binary_target,
    load_tabular_data,
    load_text_data,
    load_split_assignment,
    rmse,
    split_indices_from_assignment,
    split_positions_from_assignment,
    split_features,
    write_json,
    write_markdown,
)


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _transformers_available() -> bool:
    return importlib.util.find_spec("transformers") is not None


def _sklearn_fallback_tabular(package_dir: Path, config: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], None]:
    frame = load_tabular_data(package_dir)
    target_column = str(config["columns"]["target_column"])
    X, y = split_features(frame, target_column=target_column)
    assignment = load_split_assignment(
        package_dir,
        override_path=config.get("data", {}).get("split_assignment_path"),
        source_modality="tabular",
    )
    split_payload = split_positions_from_assignment(assignment)
    if split_payload is None:
        train_idx, test_idx, split_meta = default_index_split(X.index, y)
    else:
        train_idx, test_idx, split_meta = split_payload
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    if is_binary_target(y):
        model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=400, random_state=42)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = {
            "task_type": "deep_learning",
            "framework": "sklearn_fallback",
            "backend": "sklearn_fallback",
            "target_column": target_column,
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "f1": round(float(f1_score(y_test, predictions)), 4),
            "torch_available": False,
            "transformers_available": _transformers_available(),
            **split_meta,
        }
    else:
        model = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = {
            "task_type": "deep_learning",
            "framework": "sklearn_fallback",
            "backend": "sklearn_fallback",
            "target_column": target_column,
            "rmse": round(rmse(y_test, predictions), 4),
            "r_squared": round(float(r2_score(y_test, predictions)), 4),
            "torch_available": False,
            "transformers_available": _transformers_available(),
            **split_meta,
        }

    prediction_frame = pd.DataFrame(
        {
            "row_id": X_test.index,
            "actual": y_test.to_numpy(),
            "prediction": predictions,
        }
    )
    history = pd.DataFrame([{"epoch": 1, "loss": 0.0, "backend": "sklearn_fallback"}])
    return prediction_frame, history, metrics, None


def _sklearn_fallback_text(package_dir: Path, config: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], None]:
    frame = load_text_data(package_dir)
    text_column = str(config["columns"]["text_column"])
    label_column = str(config["columns"]["label_column"])
    document_id_column = str(config["columns"]["document_id_column"])

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    features = vectorizer.fit_transform(frame[text_column])
    labels = frame[label_column]
    document_ids = frame[document_id_column]
    assignment = load_split_assignment(
        package_dir,
        override_path=config.get("data", {}).get("split_assignment_path"),
        source_modality="text",
    )
    split_payload = split_indices_from_assignment(
        assignment,
        identifier_column=document_id_column,
        frame=frame,
    )
    if split_payload is None:
        train_idx, test_idx, split_meta = default_index_split(frame.index, labels)
    else:
        train_idx, test_idx, split_meta = split_payload

    X_train = features[train_idx]
    X_test = features[test_idx]
    y_train = labels.iloc[train_idx]
    y_test = labels.iloc[test_idx]
    doc_id_test = document_ids.iloc[test_idx]

    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    prediction_frame = pd.DataFrame(
        {
            "document_id": doc_id_test.to_numpy(),
            "actual": y_test.to_numpy(),
            "prediction": predictions,
        }
    )
    history = pd.DataFrame([{"epoch": 1, "loss": 0.0, "backend": "sklearn_text_fallback"}])
    metrics = {
        "task_type": "deep_learning",
        "framework": "sklearn_fallback",
        "backend": "sklearn_text_fallback",
        "label_column": label_column,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "torch_available": False,
        "transformers_available": _transformers_available(),
        **split_meta,
    }
    return prediction_frame, history, metrics, None


def _torch_train_tabular(package_dir: Path, config: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], object]:
    import torch
    from torch import nn

    frame = load_tabular_data(package_dir)
    target_column = str(config["columns"]["target_column"])
    X, y = split_features(frame, target_column=target_column)
    assignment = load_split_assignment(
        package_dir,
        override_path=config.get("data", {}).get("split_assignment_path"),
        source_modality="tabular",
    )
    split_payload = split_positions_from_assignment(assignment)
    if split_payload is None:
        train_idx, test_idx, split_meta = default_index_split(X.index, y)
    else:
        train_idx, test_idx, split_meta = split_payload
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    torch.manual_seed(42)
    X_train_tensor = torch.tensor(X_train.to_numpy(dtype=np.float32), dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test.to_numpy(dtype=np.float32), dtype=torch.float32)
    binary_target = is_binary_target(y)

    if binary_target:
        y_train_tensor = torch.tensor(y_train.to_numpy(dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
        model = nn.Sequential(
            nn.Linear(X_train_tensor.shape[1], 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        y_train_tensor = torch.tensor(y_train.to_numpy(dtype=np.float32).reshape(-1, 1), dtype=torch.float32)
        model = nn.Sequential(
            nn.Linear(X_train_tensor.shape[1], 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        loss_fn = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    history_rows: list[dict[str, float | int | str]] = []
    for epoch in range(1, 31):
        model.train()
        optimizer.zero_grad()
        output = model(X_train_tensor)
        loss = loss_fn(output, y_train_tensor)
        loss.backward()
        optimizer.step()
        history_rows.append({"epoch": epoch, "loss": round(float(loss.item()), 6), "backend": "torch_tabular_mlp"})

    model.eval()
    with torch.no_grad():
        raw_predictions = model(X_test_tensor).cpu().numpy().reshape(-1)
    if binary_target:
        probabilities = 1 / (1 + np.exp(-raw_predictions))
        predictions = (probabilities >= 0.5).astype(int)
        metrics = {
            "task_type": "deep_learning",
            "framework": "pytorch",
            "backend": "torch_tabular_mlp",
            "target_column": target_column,
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "f1": round(float(f1_score(y_test, predictions)), 4),
            "torch_available": True,
            "transformers_available": _transformers_available(),
            **split_meta,
        }
    else:
        predictions = raw_predictions
        metrics = {
            "task_type": "deep_learning",
            "framework": "pytorch",
            "backend": "torch_tabular_mlp",
            "target_column": target_column,
            "rmse": round(rmse(y_test, predictions), 4),
            "r_squared": round(float(r2_score(y_test, predictions)), 4),
            "torch_available": True,
            "transformers_available": _transformers_available(),
            **split_meta,
        }

    prediction_frame = pd.DataFrame(
        {
            "row_id": X_test.index,
            "actual": y_test.to_numpy(),
            "prediction": predictions,
        }
    )
    return prediction_frame, pd.DataFrame(history_rows), metrics, model


def _build_lstm_sequences(
    frame: pd.DataFrame,
    *,
    target_column: str,
    entity_column: str,
    time_column: str,
    window: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    feature_frame, target = split_features(
        frame,
        target_column=target_column,
        drop_columns=[entity_column, time_column],
    )
    working = feature_frame.copy()
    working[entity_column] = frame[entity_column].astype(str).to_numpy()
    working[time_column] = pd.to_datetime(frame[time_column], errors="coerce")
    working[target_column] = pd.to_numeric(target, errors="coerce")
    working = working.dropna(subset=[time_column, target_column]).sort_values([entity_column, time_column])

    sequences: list[np.ndarray] = []
    labels: list[float] = []
    feature_columns = [column for column in feature_frame.columns]
    for _, group in working.groupby(entity_column):
        values = group[feature_columns].to_numpy(dtype=np.float32)
        targets = group[target_column].to_numpy(dtype=np.float32)
        if len(group) <= window:
            continue
        for index in range(window, len(group)):
            sequences.append(values[index - window : index])
            labels.append(float(targets[index]))
    return np.asarray(sequences, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def _torch_train_lstm(package_dir: Path, config: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], object]:
    import torch
    from torch import nn

    frame = load_tabular_data(package_dir)
    target_column = str(config["columns"]["target_column"])
    entity_column = str(config["columns"]["entity_column"])
    time_column = str(config["columns"]["time_column"])
    sequences, labels = _build_lstm_sequences(
        frame,
        target_column=target_column,
        entity_column=entity_column,
        time_column=time_column,
    )
    if len(sequences) < 4:
        raise RuntimeError("LSTM pipeline requires enough sequential observations to build training windows.")

    split_index = max(1, int(len(sequences) * 0.75))
    X_train = torch.tensor(sequences[:split_index], dtype=torch.float32)
    X_test = torch.tensor(sequences[split_index:], dtype=torch.float32)
    y_train = torch.tensor(labels[:split_index].reshape(-1, 1), dtype=torch.float32)
    y_test = labels[split_index:]

    torch.manual_seed(42)

    class LSTMForecaster(nn.Module):
        def __init__(self, input_size: int, dropout: float = 0.2) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=32, batch_first=True)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(32, 1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            outputs, _ = self.lstm(inputs)
            return self.head(self.dropout(outputs[:, -1, :]))

    model = LSTMForecaster(X_train.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    history_rows: list[dict[str, float | int | str]] = []

    best_val_loss = float("inf")
    patience_counter = 0
    patience = 5
    y_test_tensor = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32)

    for epoch in range(1, 41):
        model.train()
        optimizer.zero_grad()
        prediction = model(X_train)
        loss = loss_fn(prediction, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_prediction = model(X_test)
            val_loss = loss_fn(val_prediction, y_test_tensor)

        history_rows.append(
            {
                "epoch": epoch,
                "loss": round(float(loss.item()), 6),
                "val_loss": round(float(val_loss.item()), 6),
                "backend": "torch_lstm",
            }
        )

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.eval()
    with torch.no_grad():
        predictions = model(X_test).cpu().numpy().reshape(-1)

    prediction_frame = pd.DataFrame(
        {
            "sequence_id": list(range(len(predictions))),
            "actual": y_test,
            "prediction": predictions,
        }
    )
    metrics = {
        "task_type": "deep_learning",
        "framework": "pytorch",
        "backend": "torch_lstm",
        "target_column": target_column,
        "sequence_count": int(len(sequences)),
        "rmse": round(rmse(y_test, predictions), 4),
        "torch_available": True,
        "transformers_available": _transformers_available(),
    }
    return prediction_frame, pd.DataFrame(history_rows), metrics, model


def _torch_train_text(package_dir: Path, config: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], object]:
    import torch
    from torch import nn

    frame = load_text_data(package_dir)
    text_column = str(config["columns"]["text_column"])
    label_column = str(config["columns"]["label_column"])
    document_id_column = str(config["columns"]["document_id_column"])

    if len(frame) < 2:
        raise RuntimeError("Deep-learning text pipeline requires at least two labeled documents.")

    vectorizer = TfidfVectorizer(max_features=500)
    features = vectorizer.fit_transform(frame[text_column]).toarray().astype(np.float32)
    labels = frame[label_column].to_numpy()
    assignment = load_split_assignment(
        package_dir,
        override_path=config.get("data", {}).get("split_assignment_path"),
        source_modality="text",
    )
    split_payload = split_indices_from_assignment(
        assignment,
        identifier_column=document_id_column,
        frame=frame,
    )
    if split_payload is None:
        train_idx, test_idx, split_meta = default_index_split(frame.index, frame[label_column])
    else:
        train_idx, test_idx, split_meta = split_payload

    X_train = torch.tensor(features[train_idx], dtype=torch.float32)
    X_test = torch.tensor(features[test_idx], dtype=torch.float32)
    y_train = torch.tensor(labels[train_idx].reshape(-1, 1), dtype=torch.float32)
    y_test = labels[test_idx]

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 64),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    history_rows: list[dict[str, float | int | str]] = []

    for epoch in range(1, 31):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()
        history_rows.append({"epoch": epoch, "loss": round(float(loss.item()), 6), "backend": "torch_text_mlp"})

    model.eval()
    with torch.no_grad():
        logits = model(X_test).cpu().numpy().reshape(-1)
    probabilities = 1 / (1 + np.exp(-logits))
    predictions = (probabilities >= 0.5).astype(int)

    prediction_frame = pd.DataFrame(
        {
            "document_id": frame.loc[test_idx, document_id_column].to_numpy(),
            "actual": y_test,
            "prediction": predictions,
        }
    )
    metrics = {
        "task_type": "deep_learning",
        "framework": "pytorch",
        "backend": "torch_text_mlp",
        "label_column": label_column,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "torch_available": True,
        "transformers_available": _transformers_available(),
        **split_meta,
    }
    return prediction_frame, pd.DataFrame(history_rows), metrics, model


def run_deep_learning_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    estimator = str(config["modeling"]["estimator"])
    requested_estimator = str(config["modeling"].get("requested_estimator") or estimator)
    text_path = config["data"].get("text_path")
    label_column = config["columns"].get("label_column")
    tabular_path = config["data"].get("tabular_path")
    target_column = config["columns"].get("target_column")

    if _torch_available():
        if estimator == "torch_lstm" and tabular_path and target_column and config["columns"].get("time_column"):
            predictions, history, metrics, model = _torch_train_lstm(package_dir, config)
        elif text_path and label_column:
            predictions, history, metrics, model = _torch_train_text(package_dir, config)
        elif tabular_path and target_column:
            predictions, history, metrics, model = _torch_train_tabular(package_dir, config)
        else:
            raise RuntimeError("Deep-learning pipeline requires either labeled text data or tabular data with a target column.")
    else:
        if text_path and label_column:
            predictions, history, metrics, model = _sklearn_fallback_text(package_dir, config)
        elif tabular_path and target_column:
            predictions, history, metrics, model = _sklearn_fallback_tabular(package_dir, config)
        else:
            raise RuntimeError("Deep-learning fallback requires either labeled text data or tabular data with a target column.")

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    predictions.to_csv(artifacts_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    history.to_csv(artifacts_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    metrics["requested_estimator"] = requested_estimator
    metrics["runtime_estimator"] = estimator
    write_json(artifacts_dir / "metrics.json", metrics)

    if model is not None and metrics["framework"] == "pytorch":
        import torch

        torch.save(model.state_dict(), artifacts_dir / "model_state.pt")

    write_markdown(
        reports_dir / "deep_learning_report.md",
        [
            "# Deep Learning Report",
            "",
            f"- Requested estimator: {requested_estimator}",
            f"- Runtime estimator: {estimator}",
            f"- Split source: {metrics.get('split_source', 'sequence_default_split')}",
            f"- Split strategy: {metrics.get('split_strategy', 'sequence_holdout')}",
            f"- Framework: {metrics['framework']}",
            f"- Backend: {metrics['backend']}",
            f"- Torch available: {metrics['torch_available']}",
            f"- Transformers available: {metrics['transformers_available']}",
            "",
            "## Metrics",
            *[
                f"- {key}: {value}"
                for key, value in metrics.items()
                if key not in {"task_type", "framework", "backend", "torch_available", "transformers_available"}
            ],
        ],
    )
    artifact_files = [
        "artifacts/predictions.csv",
        "artifacts/training_history.csv",
        "artifacts/metrics.json",
    ]
    if metrics["framework"] == "pytorch":
        artifact_files.append("artifacts/model_state.pt")
    return {
        "status": "completed",
        "artifact_files": artifact_files,
        "report_files": ["reports/deep_learning_report.md", "reports/route_summary.md"],
    }
