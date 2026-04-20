from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

from execution.tasks.shared import is_binary_target, load_tabular_data, rmse, split_features, write_json, write_markdown


def _statsmodels_available() -> bool:
    return importlib.util.find_spec("statsmodels") is not None


def _candidate_column(frame: pd.DataFrame, names: list[str]) -> str | None:
    available = {column.casefold(): column for column in frame.columns}
    for name in names:
        if name.casefold() in available:
            return available[name.casefold()]
    return None


def _prepare_regression_design(
    frame: pd.DataFrame,
    *,
    target_column: str,
    estimator_name: str,
    entity_column: str | None,
    time_column: str | None,
) -> tuple[pd.DataFrame, pd.Series]:
    if estimator_name in {"fixed_effects", "two_way_fixed_effects", "did_event_study_baseline"} and entity_column:
        working = frame.copy()
        working[entity_column] = working[entity_column].astype(str)
        # Generate n-1 entity dummies to avoid dummy variable trap
        entity_dummies = pd.get_dummies(working[entity_column], prefix=entity_column, drop_first=True)
        working = pd.concat([working.drop(columns=[entity_column]), entity_dummies], axis=1)
        if time_column and estimator_name in {"two_way_fixed_effects", "did_event_study_baseline", "fixed_effects"}:
            working[time_column] = working[time_column].astype(str)
            if estimator_name in {"two_way_fixed_effects", "did_event_study_baseline"}:
                # Generate n-1 time dummies for two-way fixed effects
                time_dummies = pd.get_dummies(working[time_column], prefix=time_column, drop_first=True)
                working = pd.concat([working.drop(columns=[time_column]), time_dummies], axis=1)
            else:
                # For one-way fixed effects, drop time column to avoid treating it as categorical
                working = working.drop(columns=[time_column])
        drop_columns = []
        return split_features(working, target_column=target_column, drop_columns=drop_columns)

    drop_columns = [column for column in [entity_column, time_column] if column]
    return split_features(frame, target_column=target_column, drop_columns=drop_columns)


def _ols_like_estimation(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    estimator_name: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if estimator_name in {"logit", "logistic_regression"} or (estimator_name == "probit" and not _statsmodels_available()):
        model = LogisticRegression(max_iter=500, random_state=42)
        model.fit(X, y)
        predictions = model.predict(X)
        coefficients = pd.DataFrame({"feature": X.columns, "coefficient": model.coef_[0]})
        metrics = {
            "accuracy": round(float(accuracy_score(y, predictions)), 4),
            "design_matrix": "standard_features",
        }
        return coefficients, metrics

    if estimator_name == "probit" and _statsmodels_available():
        import statsmodels.api as sm

        result = sm.Probit(y, sm.add_constant(X, has_constant="add")).fit(disp=False)
        coefficients = pd.DataFrame({"feature": result.params.index, "coefficient": result.params.values})
        metrics = {
            "pseudo_r_squared": round(float(getattr(result, "prsquared", 0.0)), 4),
            "aic": round(float(result.aic), 4),
            "design_matrix": "standard_features",
        }
        return coefficients, metrics

    if estimator_name == "quantile_regression" and _statsmodels_available():
        import statsmodels.api as sm

        result = sm.QuantReg(y, sm.add_constant(X, has_constant="add")).fit(q=0.5)
        predictions = result.predict(sm.add_constant(X, has_constant="add"))
        coefficients = pd.DataFrame({"feature": result.params.index, "coefficient": result.params.values})
        metrics = {
            "rmse": round(rmse(y, predictions), 4),
            "mae": round(float(mean_absolute_error(y, predictions)), 4),
            "design_matrix": "standard_features",
        }
        return coefficients, metrics

    model = LinearRegression()
    model.fit(X, y)
    predictions = model.predict(X)
    coefficients = pd.DataFrame({"feature": X.columns, "coefficient": model.coef_})
    metrics = {
        "r_squared": round(float(r2_score(y, predictions)), 4),
        "rmse": round(rmse(y, predictions), 4),
        "design_matrix": "standard_features",
    }
    if estimator_name == "tobit_scaffold":
        metrics["censoring_note"] = "tobit request mapped to linear scaffold with censoring review note"
    return coefficients, metrics


def _did_event_study(
    frame: pd.DataFrame,
    *,
    target_column: str,
    entity_column: str | None,
    time_column: str | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    treatment_column = _candidate_column(frame, ["treated", "treatment", "treated_group"])
    post_column = _candidate_column(frame, ["post_period", "post", "after_policy"])
    if treatment_column is None or post_column is None:
        X, y = _prepare_regression_design(
            frame,
            target_column=target_column,
            estimator_name="fixed_effects",
            entity_column=entity_column,
            time_column=time_column,
        )
        coefficients, metrics = _ols_like_estimation(X, y, estimator_name="fixed_effects")
        metrics["event_study_note"] = "no explicit treatment/post columns detected; used fixed-effects scaffold"
        return coefficients, metrics

    working = frame.copy()
    working["treatment_post"] = pd.to_numeric(working[treatment_column], errors="coerce").fillna(0) * pd.to_numeric(
        working[post_column], errors="coerce"
    ).fillna(0)
    X, y = _prepare_regression_design(
        working,
        target_column=target_column,
        estimator_name="did_event_study_baseline",
        entity_column=entity_column,
        time_column=time_column,
    )
    coefficients, metrics = _ols_like_estimation(X, y, estimator_name="fixed_effects")
    metrics["parallel_trends_review"] = "required"
    metrics["treatment_column"] = treatment_column
    metrics["post_column"] = post_column
    return coefficients, metrics


def _arima_sarimax(
    frame: pd.DataFrame,
    *,
    target_column: str,
    entity_column: str | None,
    time_column: str | None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    working = frame.copy()
    if time_column:
        working[time_column] = pd.to_datetime(working[time_column], errors="coerce")
        working = working.dropna(subset=[time_column]).sort_values(time_column)
    if entity_column and entity_column in working.columns:
        first_entity = working[entity_column].astype(str).iloc[0]
        working = working.loc[working[entity_column].astype(str) == first_entity].copy()

    series = pd.to_numeric(working[target_column], errors="coerce").dropna().reset_index(drop=True)
    if len(series) < 5:
        raise RuntimeError("ARIMA scaffold requires at least five sequential observations.")

    if _statsmodels_available():
        import statsmodels.api as sm

        exog_columns = [column for column in working.columns if column not in {target_column, entity_column, time_column}]
        exog = working[exog_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0) if exog_columns else None
        model = sm.tsa.SARIMAX(
            series,
            exog=exog.iloc[: len(series)] if exog is not None else None,
            order=(1, 0, 0),
            seasonal_order=(0, 0, 0, 0),
            trend="c",
        )
        result = model.fit(disp=False)
        fitted = result.fittedvalues
        coefficients = pd.DataFrame({"feature": result.param_names, "coefficient": result.params})
        metrics = {
            "rmse": round(rmse(series.iloc[-len(fitted) :], fitted), 4),
            "mae": round(float(mean_absolute_error(series.iloc[-len(fitted) :], fitted)), 4),
            "aic": round(float(result.aic), 4),
            "bic": round(float(result.bic), 4),
            "time_series_length": int(len(series)),
        }
        return coefficients, metrics

    lagged = pd.DataFrame({"lag_1": series.shift(1), "value": series}).dropna()
    model = LinearRegression()
    model.fit(lagged[["lag_1"]], lagged["value"])
    predictions = model.predict(lagged[["lag_1"]])
    coefficients = pd.DataFrame({"feature": ["lag_1"], "coefficient": model.coef_})
    metrics = {
        "rmse": round(rmse(lagged["value"], predictions), 4),
        "mae": round(float(mean_absolute_error(lagged["value"], predictions)), 4),
        "time_series_length": int(len(series)),
        "fallback_note": "statsmodels unavailable; used lag regression scaffold",
    }
    return coefficients, metrics


def run_regression_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_tabular_data(package_dir)
    columns = config["columns"]
    target_column = str(columns["target_column"])
    estimator_name = str(config["modeling"]["estimator"])
    requested_estimator = str(config["modeling"].get("requested_estimator") or estimator_name)
    entity_column = columns.get("entity_column")
    time_column = columns.get("time_column")

    if estimator_name == "did_event_study_baseline":
        coefficients, metric_payload = _did_event_study(
            frame,
            target_column=target_column,
            entity_column=entity_column,
            time_column=time_column,
        )
    elif estimator_name == "arima_sarimax_baseline":
        coefficients, metric_payload = _arima_sarimax(
            frame,
            target_column=target_column,
            entity_column=entity_column,
            time_column=time_column,
        )
    else:
        X, y = _prepare_regression_design(
            frame,
            target_column=target_column,
            estimator_name=estimator_name,
            entity_column=entity_column,
            time_column=time_column,
        )
        binary_target = is_binary_target(y)
        normalized_estimator = estimator_name
        if binary_target and estimator_name == "ols":
            normalized_estimator = "logit"
        coefficients, metric_payload = _ols_like_estimation(X, y, estimator_name=normalized_estimator)
        if estimator_name in {"fixed_effects", "two_way_fixed_effects"}:
            metric_payload["design_matrix"] = "entity_time_dummies" if time_column else "entity_dummies"

    metric_payload.update(
        {
            "task_type": "regression",
            "requested_estimator": requested_estimator,
            "runtime_estimator": estimator_name,
            "estimator": estimator_name,
            "statsmodels_available": _statsmodels_available(),
        }
    )

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    write_json(artifacts_dir / "metrics.json", metric_payload)
    coefficients.to_csv(artifacts_dir / "coefficients.csv", index=False, encoding="utf-8-sig")
    write_markdown(
        reports_dir / "result_report.md",
        [
            "# Regression Result Report",
            "",
            f"- Requested estimator: {requested_estimator}",
            f"- Estimator: {metric_payload['estimator']}",
            f"- Target: {target_column}",
            f"- Features: {len(coefficients)}",
            "",
            "## Metrics",
            *[f"- {key}: {value}" for key, value in metric_payload.items() if key not in {"task_type", "estimator"}],
        ],
    )
    return {
        "status": "completed",
        "artifact_files": ["artifacts/coefficients.csv", "artifacts/metrics.json"],
        "report_files": ["reports/result_report.md", "reports/route_summary.md"],
    }
