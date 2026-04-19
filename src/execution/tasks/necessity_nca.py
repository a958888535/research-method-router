from __future__ import annotations

from pathlib import Path

import pandas as pd

from execution.tasks.shared import load_tabular_data, write_json, write_markdown


def _normalize(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0)
    min_value = float(numeric.min())
    max_value = float(numeric.max())
    if max_value == min_value:
        return pd.Series([0.0] * len(numeric), index=numeric.index)
    return (numeric - min_value) / (max_value - min_value)


def run_nca_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_tabular_data(package_dir)
    target_column = str(config["columns"]["target_column"])
    variant = str(config.get("modeling", {}).get("runtime_estimator") or config.get("modeling", {}).get("estimator") or "ceiling_line_baseline")
    drop_columns = {
        target_column,
        config["columns"].get("entity_column"),
        config["columns"].get("time_column"),
    } - {None}

    target = _normalize(frame[target_column])
    candidate_columns = [
        column
        for column in frame.columns
        if column not in drop_columns and pd.api.types.is_numeric_dtype(frame[column])
    ]

    results = []
    bottleneck_rows = []
    for column in candidate_columns:
        condition = _normalize(frame[column])
        slack = (condition - target).clip(lower=0.0)
        necessity_consistency = float((condition >= target).mean())
        effect_size = float(slack.mean())
        results.append(
            {
                "condition": column,
                "necessity_consistency": round(necessity_consistency, 4),
                "effect_size": round(effect_size, 4),
            }
        )
        for outcome_level in [0.5, 0.7, 0.9]:
            eligible = condition[target >= outcome_level]
            required = float(eligible.min()) if len(eligible) else 0.0
            bottleneck_rows.append(
                {
                    "condition": column,
                    "outcome_level": outcome_level,
                    "required_condition_level": round(required, 4),
                }
            )

    metrics = {
        "task_type": "necessity_nca",
        "variant": "bottleneck_table" if "bottleneck" in variant else "ceiling_line_baseline",
        "condition_count": len(candidate_columns),
        "top_condition": max(results, key=lambda item: item["necessity_consistency"])["condition"] if results else None,
        "top_consistency": max((item["necessity_consistency"] for item in results), default=0.0),
    }

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    pd.DataFrame(bottleneck_rows).to_csv(
        artifacts_dir / "bottleneck_table.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(results).to_csv(
        artifacts_dir / "condition_summary.csv", index=False, encoding="utf-8-sig"
    )
    write_json(artifacts_dir / "nca_metrics.json", metrics)
    write_markdown(
        reports_dir / "nca_report.md",
        [
            "# NCA Report",
            "",
            f"- Conditions evaluated: {len(candidate_columns)}",
            f"- Top necessary condition: {metrics['top_condition']}",
            f"- Top consistency: {metrics['top_consistency']}",
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/bottleneck_table.csv",
            "artifacts/condition_summary.csv",
            "artifacts/nca_metrics.json",
        ],
        "report_files": ["reports/nca_report.md", "reports/route_summary.md"],
    }
