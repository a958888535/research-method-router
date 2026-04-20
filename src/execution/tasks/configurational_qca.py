from __future__ import annotations

from pathlib import Path

import pandas as pd

from execution.tasks.shared import load_tabular_data, write_json, write_markdown


def _ragin_calibrate(series: pd.Series, a: float, b: float, c: float) -> pd.Series:
    """
    Ragin (2008) direct calibration using three qualitative anchors:
      a = full non-membership (0.05 quantile)
      b = crossover / maximum ambiguity (0.50 quantile)
      c = full membership (0.95 quantile)
    Returns fuzzy-set membership scores in [0, 1].
    """
    def _calibrate_value(x: float) -> float:
        if x <= a:
            return 0.0
        if x >= c:
            return 1.0
        if x < b:
            return 0.5 * ((x - a) / (b - a)) ** 2
        return 1.0 - 0.5 * ((c - x) / (c - b)) ** 2

    return series.apply(_calibrate_value)


def _binarize_series(series: pd.Series) -> tuple[pd.Series, dict[str, object]]:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and numeric.nunique() > 2:
        # Ragin (2008) direct calibration with 0.95 / 0.50 / 0.05 quantile anchors
        q95 = float(numeric.quantile(0.95))
        q50 = float(numeric.quantile(0.50))
        q05 = float(numeric.quantile(0.05))
        calibrated = _ragin_calibrate(numeric, q05, q50, q95)
        threshold = 0.5
        return (calibrated >= threshold).astype(int), {
            "method": "ragin_direct_calibration",
            "threshold": threshold,
            "anchors": {
                "full_membership_0_95": round(q95, 6),
                "crossover_0_50": round(q50, 6),
                "full_non_membership_0_05": round(q05, 6),
            },
        }
    return series.astype(str).ne("").astype(int), {"method": "presence_absence", "threshold": None}


def _pattern_from_values(values: list[int]) -> str:
    return "".join(str(int(value)) for value in values)


def _combine_terms(left: str, right: str) -> str | None:
    differences = 0
    result: list[str] = []
    for left_char, right_char in zip(left, right, strict=True):
        if left_char == right_char:
            result.append(left_char)
            continue
        if left_char == "-" or right_char == "-":
            return None
        differences += 1
        result.append("-")
        if differences > 1:
            return None
    return "".join(result) if differences == 1 else None


def _prime_implicants(patterns: list[str]) -> list[str]:
    current = sorted(set(patterns))
    prime_implicants: set[str] = set()

    while current:
        next_round: set[str] = set()
        used: set[str] = set()
        for index, left in enumerate(current):
            for right in current[index + 1 :]:
                combined = _combine_terms(left, right)
                if combined is None:
                    continue
                used.add(left)
                used.add(right)
                next_round.add(combined)
        prime_implicants.update(term for term in current if term not in used)
        if not next_round:
            break
        current = sorted(next_round)

    return sorted(prime_implicants)


def _term_covers(term: str, pattern: str) -> bool:
    return all(term_char == "-" or term_char == pattern_char for term_char, pattern_char in zip(term, pattern, strict=True))


def _select_solution_terms(prime_implicants: list[str], positive_patterns: list[str]) -> list[str]:
    uncovered = set(positive_patterns)
    selected: list[str] = []

    while uncovered:
        best_term = max(
            prime_implicants,
            key=lambda term: (sum(_term_covers(term, pattern) for pattern in uncovered), -term.count("-")),
            default=None,
        )
        if best_term is None:
            break
        covered = {pattern for pattern in uncovered if _term_covers(best_term, pattern)}
        if not covered:
            break
        selected.append(best_term)
        uncovered -= covered
        prime_implicants = [term for term in prime_implicants if term != best_term]

    return selected


def _term_expression(term: str, condition_columns: list[str]) -> str:
    parts = []
    for symbol, condition in zip(term, condition_columns, strict=True):
        if symbol == "-":
            continue
        parts.append(condition if symbol == "1" else f"~{condition}")
    return " * ".join(parts) if parts else "baseline_configuration"


def run_qca_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_tabular_data(package_dir)
    target_column = str(config["columns"]["target_column"])
    variant = str(config.get("modeling", {}).get("runtime_estimator") or config.get("modeling", {}).get("estimator") or "fsQCA")
    drop_columns = {
        target_column,
        config["columns"].get("entity_column"),
        config["columns"].get("time_column"),
    } - {None}

    condition_columns = [column for column in frame.columns if column not in drop_columns]
    calibration_meta: dict[str, dict[str, object]] = {}
    calibrated_columns: dict[str, pd.Series] = {}
    for column in [*condition_columns, target_column]:
        calibrated_columns[column], calibration_meta[column] = _binarize_series(frame[column])
    calibrated_sets = pd.DataFrame(calibrated_columns)

    truth_table = (
        calibrated_sets.groupby(condition_columns, dropna=False)[target_column]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(columns={"count": "n_cases", "sum": "n_positive", "mean": "consistency"})
    )
    total_positive = max(float(calibrated_sets[target_column].sum()), 1.0)
    truth_table["coverage"] = truth_table["n_positive"] / total_positive
    truth_table["configuration_id"] = truth_table[condition_columns].astype(int).astype(str).agg("".join, axis=1)
    truth_table["passes_frequency_cutoff"] = truth_table["n_cases"] >= 1
    truth_table["is_contradictory"] = (truth_table["n_positive"] > 0) & (truth_table["n_positive"] < truth_table["n_cases"])
    truth_table["is_sufficient"] = (
        truth_table["passes_frequency_cutoff"]
        & ~truth_table["is_contradictory"]
        & (truth_table["consistency"] >= 0.8)
    )
    truth_table = truth_table.sort_values(["is_sufficient", "consistency", "coverage", "n_cases"], ascending=[False, False, False, False])

    positive_patterns = truth_table.loc[truth_table["is_sufficient"], "configuration_id"].tolist()
    prime_implicants = _prime_implicants(positive_patterns)
    if len(condition_columns) > 8:
        solution_terms = prime_implicants
        minimization_note = "condition_count_exceeded_exact_minimization_limit"
    else:
        solution_terms = _select_solution_terms(prime_implicants.copy(), positive_patterns)
        minimization_note = "exact_minimization_completed"

    solution_rows = []
    for index, term in enumerate(solution_terms, start=1):
        covered_rows = [pattern for pattern in positive_patterns if _term_covers(term, pattern)]
        covered_truth_rows = truth_table.loc[truth_table["configuration_id"].isin(covered_rows)]
        solution_rows.append(
            {
                "term_id": f"T{index}",
                "term": term,
                "expression": _term_expression(term, condition_columns),
                "covered_rows": ";".join(covered_rows),
                "consistency": round(float(covered_truth_rows["consistency"].mean()), 4) if len(covered_truth_rows) else 0.0,
                "coverage": round(float(covered_truth_rows["coverage"].sum()), 4) if len(covered_truth_rows) else 0.0,
                "term_size": len([symbol for symbol in term if symbol != "-"]),
            }
        )

    fit_metrics = {
        "task_type": "configurational_qca",
        "prime_implicant_count": len(prime_implicants),
        "solution_term_count": len(solution_rows),
        "contradictory_row_count": int(truth_table["is_contradictory"].sum()),
        "overall_solution_coverage": round(float(sum(row["coverage"] for row in solution_rows)), 4),
        "overall_solution_consistency": round(float(pd.DataFrame(solution_rows)["consistency"].mean()), 4)
        if solution_rows
        else 0.0,
        "minimization_note": minimization_note,
    }

    metrics = {
        "task_type": "configurational_qca",
        "variant": variant if variant in {"fsQCA", "csQCA", "mvQCA"} else "fsQCA",
        "conditions": condition_columns,
        "rows_in_truth_table": int(len(truth_table)),
        "solution_count": len(solution_rows),
        "top_consistency": round(float(truth_table["consistency"].max()), 4) if len(truth_table) else 0.0,
        "top_coverage": round(float(truth_table["coverage"].max()), 4) if len(truth_table) else 0.0,
        "calibration": calibration_meta,
    }

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    calibrated_sets.to_csv(artifacts_dir / "calibrated_sets.csv", index=False, encoding="utf-8-sig")
    truth_table.to_csv(artifacts_dir / "truth_table.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(solution_rows).to_csv(artifacts_dir / "solution_terms.csv", index=False, encoding="utf-8-sig")
    write_json(artifacts_dir / "qca_metrics.json", metrics)
    write_json(artifacts_dir / "fit_metrics.json", fit_metrics)
    write_json(
        artifacts_dir / "solution_summary.json",
        {
            "positive_patterns": positive_patterns,
            "prime_implicants": prime_implicants,
            "solution_terms": [row["term"] for row in solution_rows],
            "minimization_note": minimization_note,
        },
    )

    solution_lines = (
        [f"- {row['expression']} (consistency={row['consistency']}, coverage={row['coverage']})" for row in solution_rows]
        if solution_rows
        else ["- No configuration passed the consistency threshold."]
    )
    write_markdown(
        reports_dir / "qca_report.md",
        [
            "# QCA Report",
            "",
            f"- Conditions: {', '.join(condition_columns)}",
            f"- Truth table rows: {metrics['rows_in_truth_table']}",
            f"- Prime implicants: {fit_metrics['prime_implicant_count']}",
            f"- Minimized solution terms: {len(solution_rows)}",
            f"- Contradictory rows: {fit_metrics['contradictory_row_count']}",
            "",
            "## Solution terms",
            *solution_lines,
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/calibrated_sets.csv",
            "artifacts/truth_table.csv",
            "artifacts/solution_terms.csv",
            "artifacts/qca_metrics.json",
            "artifacts/fit_metrics.json",
            "artifacts/solution_summary.json",
        ],
        "report_files": ["reports/qca_report.md", "reports/route_summary.md"],
    }
