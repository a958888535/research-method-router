from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, r2_score, silhouette_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from execution.tasks.shared import (
    default_index_split,
    is_binary_target,
    load_split_assignment,
    load_tabular_data,
    rmse,
    split_features,
    split_positions_from_assignment,
    write_json,
    write_markdown,
)


def _xgboost_available() -> bool:
    return importlib.util.find_spec("xgboost") is not None


def _candidate_models(binary_target: bool, runtime_estimator: str) -> dict[str, object]:
    if runtime_estimator == "logistic_or_linear_regression":
        if binary_target:
            return {"logistic_regression": LogisticRegression(max_iter=500, random_state=42)}
        return {"linear_regression": LinearRegression()}

    if runtime_estimator == "random_forest":
        if binary_target:
            return {"random_forest": RandomForestClassifier(n_estimators=80, random_state=42)}
        return {"random_forest": RandomForestRegressor(n_estimators=80, random_state=42)}

    if runtime_estimator == "xgboost_or_gradient_boosting":
        if _xgboost_available():
            import xgboost as xgb

            if binary_target:
                return {
                    "xgboost": xgb.XGBClassifier(
                        n_estimators=80,
                        max_depth=4,
                        learning_rate=0.08,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=42,
                    )
                }
            return {
                "xgboost": xgb.XGBRegressor(
                    n_estimators=80,
                    max_depth=4,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=42,
                )
            }
        if binary_target:
            return {"gradient_boosting": GradientBoostingClassifier(random_state=42)}
        return {"gradient_boosting": GradientBoostingRegressor(random_state=42)}

    if binary_target:
        candidates = {
            "logistic_regression": LogisticRegression(max_iter=500, random_state=42),
            "random_forest": RandomForestClassifier(n_estimators=60, random_state=42),
            "gradient_boosting": GradientBoostingClassifier(random_state=42),
        }
        if _xgboost_available():
            import xgboost as xgb

            candidates["xgboost"] = xgb.XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
            )
        return candidates

    candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=60, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }
    if _xgboost_available():
        import xgboost as xgb

        candidates["xgboost"] = xgb.XGBRegressor(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
    return candidates


def _supervised_prediction(
    package_dir: Path,
    config: dict[str, object],
    frame: pd.DataFrame,
) -> dict[str, object]:
    target_column = str(config["columns"]["target_column"])
    runtime_estimator = str(config["modeling"].get("runtime_estimator") or config["modeling"]["estimator"])
    requested_estimator = str(config["modeling"].get("requested_estimator") or runtime_estimator)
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

    binary_target = is_binary_target(y)
    candidates = _candidate_models(binary_target, runtime_estimator)
    scorer = (lambda truth, pred: float(f1_score(truth, pred))) if binary_target else (lambda truth, pred: -rmse(truth, pred))

    model_scores: dict[str, float] = {}
    fitted_models: dict[str, object] = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        model_scores[name] = scorer(y_test, predictions)
        fitted_models[name] = model

    best_model_name = max(model_scores.items(), key=lambda item: item[1])[0]
    best_model = fitted_models[best_model_name]
    best_predictions = best_model.predict(X_test)

    if binary_target:
        metrics = {
            "task_type": "classification",
            "requested_estimator": requested_estimator,
            "runtime_estimator": runtime_estimator,
            "best_model": best_model_name,
            "f1": round(float(f1_score(y_test, best_predictions)), 4),
            "accuracy": round(float(accuracy_score(y_test, best_predictions)), 4),
            "xgboost_available": _xgboost_available(),
            **split_meta,
        }
    else:
        metrics = {
            "task_type": "regression",
            "requested_estimator": requested_estimator,
            "runtime_estimator": runtime_estimator,
            "best_model": best_model_name,
            "rmse": round(rmse(y_test, best_predictions), 4),
            "r_squared": round(float(r2_score(y_test, best_predictions)), 4),
            "xgboost_available": _xgboost_available(),
            **split_meta,
        }

    predictions_frame = pd.DataFrame({"row_id": X_test.index, "actual": y_test.to_numpy(), "prediction": best_predictions})

    if hasattr(best_model, "feature_importances_"):
        importance_values = best_model.feature_importances_
    else:
        coefficients = getattr(best_model, "coef_", None)
        importance_values = (
            coefficients[0]
            if coefficients is not None and hasattr(coefficients, "__len__") and hasattr(coefficients[0], "__len__")
            else coefficients
        )
        if importance_values is None:
            importance_values = [0.0] * len(X.columns)

    feature_importance = pd.DataFrame({"feature": X.columns, "importance": list(importance_values)}).sort_values(
        "importance", ascending=False
    )

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    predictions_frame.to_csv(artifacts_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    feature_importance.to_csv(artifacts_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    write_json(artifacts_dir / "metrics.json", metrics)
    write_markdown(
        reports_dir / "model_card.md",
        [
            "# Tabular Prediction Model Card",
            "",
            f"- Requested estimator: {requested_estimator}",
            f"- Runtime estimator: {runtime_estimator}",
            f"- Split source: {metrics['split_source']}",
            f"- Split strategy: {metrics['split_strategy']}",
            f"- Best model: {best_model_name}",
            f"- Compared models: {', '.join(candidates)}",
            "",
            "## Metrics",
            *[f"- {key}: {value}" for key, value in metrics.items() if key not in {"task_type", "best_model"}],
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/predictions.csv",
            "artifacts/feature_importance.csv",
            "artifacts/metrics.json",
        ],
        "report_files": ["reports/model_card.md", "reports/route_summary.md"],
    }


def _clustering(package_dir: Path, config: dict[str, object], frame: pd.DataFrame) -> dict[str, object]:
    requested_estimator = str(config["modeling"].get("requested_estimator") or config["modeling"]["estimator"])
    runtime_estimator = str(config["modeling"].get("runtime_estimator") or config["modeling"]["estimator"])
    target_column = config["columns"].get("target_column")
    X, _ = split_features(frame, target_column=target_column) if target_column else (split_features(frame.assign(_dummy=0), target_column="_dummy"))

    if runtime_estimator == "hierarchical_clustering":
        model = AgglomerativeClustering(n_clusters=min(3, max(2, len(X) // 2)))
        labels = model.fit_predict(X)
        model_name = "agglomerative_clustering"
    else:
        model = KMeans(n_clusters=min(3, max(2, len(X) // 2)), random_state=42, n_init=10)
        labels = model.fit_predict(X)
        model_name = "kmeans"

    assignments = pd.DataFrame({"row_id": frame.index, "cluster_id": labels})
    profile = X.copy()
    profile["cluster_id"] = labels
    cluster_profile = profile.groupby("cluster_id").mean(numeric_only=True).reset_index()
    metrics = {
        "task_type": "clustering",
        "requested_estimator": requested_estimator,
        "runtime_estimator": runtime_estimator,
        "model_name": model_name,
        "cluster_count": int(len(set(labels))),
        "silhouette": round(float(silhouette_score(X, labels)), 4) if len(set(labels)) > 1 else 0.0,
    }

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    assignments.to_csv(artifacts_dir / "cluster_assignments.csv", index=False, encoding="utf-8-sig")
    cluster_profile.to_csv(artifacts_dir / "cluster_profile.csv", index=False, encoding="utf-8-sig")
    write_json(artifacts_dir / "metrics.json", metrics)
    write_markdown(
        reports_dir / "model_card.md",
        [
            "# Clustering Report",
            "",
            f"- Requested estimator: {requested_estimator}",
            f"- Runtime estimator: {runtime_estimator}",
            f"- Cluster count: {metrics['cluster_count']}",
            f"- Silhouette: {metrics['silhouette']}",
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/cluster_assignments.csv",
            "artifacts/cluster_profile.csv",
            "artifacts/metrics.json",
        ],
        "report_files": ["reports/model_card.md", "reports/route_summary.md"],
    }


def _anomaly_detection(package_dir: Path, config: dict[str, object], frame: pd.DataFrame) -> dict[str, object]:
    requested_estimator = str(config["modeling"].get("requested_estimator") or config["modeling"]["estimator"])
    runtime_estimator = str(config["modeling"].get("runtime_estimator") or config["modeling"]["estimator"])
    target_column = config["columns"].get("target_column")
    X, _ = split_features(frame, target_column=target_column) if target_column else (split_features(frame.assign(_dummy=0), target_column="_dummy"))

    if runtime_estimator == "one_class_svm":
        model = OneClassSVM(gamma="scale", nu=0.25)
        model.fit(X)
        raw_scores = -model.score_samples(X)
        anomaly_label = model.predict(X)
    elif runtime_estimator == "local_outlier_factor":
        model = LocalOutlierFactor(n_neighbors=min(5, max(2, len(X) - 1)), novelty=False)
        anomaly_label = model.fit_predict(X)
        raw_scores = -model.negative_outlier_factor_
    else:
        model = IsolationForest(random_state=42, contamination=0.25)
        model.fit(X)
        raw_scores = -model.score_samples(X)
        anomaly_label = model.predict(X)

    threshold = float(np.quantile(raw_scores, 0.75))
    scores = pd.DataFrame(
        {
            "row_id": frame.index,
            "anomaly_score": raw_scores,
            "is_anomaly": (raw_scores >= threshold).astype(int),
            "raw_label": anomaly_label,
        }
    ).sort_values("anomaly_score", ascending=False)
    metrics = {
        "task_type": "anomaly_detection",
        "requested_estimator": requested_estimator,
        "runtime_estimator": runtime_estimator,
        "row_count": int(len(scores)),
        "flagged_count": int(scores["is_anomaly"].sum()),
        "score_threshold": round(threshold, 6),
    }

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    scores.to_csv(artifacts_dir / "anomaly_scores.csv", index=False, encoding="utf-8-sig")
    write_json(artifacts_dir / "metrics.json", metrics)
    write_markdown(
        reports_dir / "model_card.md",
        [
            "# Anomaly Detection Report",
            "",
            f"- Requested estimator: {requested_estimator}",
            f"- Runtime estimator: {runtime_estimator}",
            f"- Flagged rows: {metrics['flagged_count']}",
            f"- Score threshold: {metrics['score_threshold']}",
        ],
    )
    return {
        "status": "completed",
        "artifact_files": ["artifacts/anomaly_scores.csv", "artifacts/metrics.json"],
        "report_files": ["reports/model_card.md", "reports/route_summary.md"],
    }


def run_prediction_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_tabular_data(package_dir)
    variant = str(config.get("task", {}).get("pipeline_variant") or "supervised_prediction")

    if variant == "clustering":
        return _clustering(package_dir, config, frame)
    if variant == "anomaly_detection":
        return _anomaly_detection(package_dir, config, frame)
    return _supervised_prediction(package_dir, config, frame)
