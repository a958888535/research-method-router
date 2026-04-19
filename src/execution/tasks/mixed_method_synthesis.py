from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from execution.tasks.shared import load_tabular_data, load_text_data, write_json, write_markdown


def _build_evidence_inventory(config: dict[str, object], tabular: pd.DataFrame | None, text: pd.DataFrame | None) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    summary = {
        "task_type": "mixed_method_synthesis",
        "tabular_available": tabular is not None,
        "text_available": text is not None,
        "integration_readiness": "partial",
    }

    if tabular is not None:
        rows.append(
            {
                "modality": "tabular",
                "available": True,
                "record_count": int(len(tabular)),
                "focal_column": config["columns"].get("target_column"),
                "summary_note": f"{len(tabular.columns)} columns prepared for archival evidence.",
            }
        )
    if text is not None:
        average_length = float(text["text_length_chars"].mean()) if "text_length_chars" in text.columns else 0.0
        label_column = config["columns"].get("label_column")
        label_note = (
            f"Label column available: {label_column}."
            if label_column and label_column in text.columns
            else "No comparable text label column; text stream is descriptive only."
        )
        rows.append(
            {
                "modality": "text",
                "available": True,
                "record_count": int(len(text)),
                "focal_column": label_column,
                "summary_note": f"Average text length: {average_length:.2f} chars. {label_note}",
            }
        )

    return rows, summary


def _tabular_entity_summary(tabular: pd.DataFrame, entity_column: str | None, target_column: str | None) -> pd.DataFrame:
    if tabular is None or not entity_column or entity_column not in tabular.columns:
        return pd.DataFrame(columns=["entity_id", "tabular_record_count", "target_mean"])
    summary = tabular.groupby(entity_column).size().rename("tabular_record_count").to_frame().reset_index()
    summary = summary.rename(columns={entity_column: "entity_id"})
    if target_column and target_column in tabular.columns and pd.api.types.is_numeric_dtype(tabular[target_column]):
        target_summary = (
            tabular.groupby(entity_column)[target_column]
            .mean()
            .rename("target_mean")
            .reset_index()
            .rename(columns={entity_column: "entity_id"})
        )
        summary = summary.merge(target_summary, on="entity_id", how="left")
    else:
        summary["target_mean"] = np.nan
    return summary


def _text_entity_summary(text: pd.DataFrame, label_column: str | None) -> pd.DataFrame:
    entity_column = "entity_id" if "entity_id" in text.columns else None
    if entity_column is None:
        return pd.DataFrame(columns=["entity_id", "text_document_count", "text_positive_rate", "avg_text_length"])
    summary = text.groupby(entity_column).size().rename("text_document_count").to_frame().reset_index()
    summary = summary.rename(columns={entity_column: "entity_id"})
    if label_column and label_column in text.columns and pd.api.types.is_numeric_dtype(text[label_column]):
        label_summary = (
            text.groupby(entity_column)[label_column]
            .mean()
            .rename("text_positive_rate")
            .reset_index()
            .rename(columns={entity_column: "entity_id"})
        )
        summary = summary.merge(label_summary, on="entity_id", how="left")
    else:
        summary["text_positive_rate"] = np.nan
    if "text_length_chars" in text.columns:
        length_summary = (
            text.groupby(entity_column)["text_length_chars"]
            .mean()
            .rename("avg_text_length")
            .reset_index()
            .rename(columns={entity_column: "entity_id"})
        )
        summary = summary.merge(length_summary, on="entity_id", how="left")
    else:
        summary["avg_text_length"] = np.nan
    return summary


def _label_band(series: pd.Series) -> pd.Series:
    if series.dropna().empty:
        return pd.Series(["unknown"] * len(series), index=series.index)
    threshold = float(series.median())
    return series.map(lambda value: "high" if pd.notna(value) and float(value) >= threshold else "low")


def _triangulation_matrix(alignment: pd.DataFrame) -> pd.DataFrame:
    matrix = alignment.copy()
    matrix["tabular_signal"] = _label_band(matrix["target_mean"])
    matrix["text_signal"] = _label_band(matrix["text_positive_rate"])
    matrix["alignment_status"] = np.where(
        matrix["tabular_signal"] == matrix["text_signal"],
        "convergent",
        "divergent",
    )
    matrix.loc[matrix["tabular_signal"].eq("unknown") | matrix["text_signal"].eq("unknown"), "alignment_status"] = "partial"
    matrix["synthesis_note"] = matrix["alignment_status"].map(
        {
            "convergent": "Both streams point in the same direction.",
            "divergent": "Quantitative and text evidence diverge and need follow-up interpretation.",
            "partial": "One stream is missing enough signal for a full triangulation judgment.",
        }
    )
    return matrix[
        [
            "entity_id",
            "tabular_signal",
            "text_signal",
            "alignment_status",
            "synthesis_note",
        ]
    ]


def run_mixed_method_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    tabular = load_tabular_data(package_dir) if config["data"].get("tabular_path") else None
    text = load_text_data(package_dir) if config["data"].get("text_path") else None

    evidence_rows, summary = _build_evidence_inventory(config, tabular, text)
    entity_alignment = pd.DataFrame(
        columns=[
            "entity_id",
            "tabular_record_count",
            "target_mean",
            "text_document_count",
            "text_positive_rate",
            "avg_text_length",
            "overlap_status",
        ]
    )
    triangulation = pd.DataFrame(
        columns=[
            "entity_id",
            "tabular_signal",
            "text_signal",
            "alignment_status",
            "synthesis_note",
        ]
    )

    if tabular is not None and text is not None:
        tabular_summary = _tabular_entity_summary(
            tabular,
            config["columns"].get("entity_column"),
            config["columns"].get("target_column"),
        )
        text_summary = _text_entity_summary(text, config["columns"].get("label_column"))
        entity_alignment = tabular_summary.merge(text_summary, on="entity_id", how="outer")
        entity_alignment["overlap_status"] = np.where(
            entity_alignment["tabular_record_count"].notna() & entity_alignment["text_document_count"].notna(),
            "overlap",
            "single_stream",
        )
        triangulation = _triangulation_matrix(entity_alignment)

    overlap_mask = (
        entity_alignment["overlap_status"].eq("overlap")
        if not entity_alignment.empty and "overlap_status" in entity_alignment.columns
        else pd.Series(dtype=bool)
    )
    overlap_alignment = entity_alignment.loc[overlap_mask].copy() if not entity_alignment.empty else entity_alignment
    has_tabular_signal = bool(not overlap_alignment.empty and overlap_alignment["target_mean"].notna().any())
    has_text_signal = bool(not overlap_alignment.empty and overlap_alignment["text_positive_rate"].notna().any())
    summary["integration_readiness"] = "ready" if has_tabular_signal and has_text_signal else "partial"
    summary["overlap_entity_count"] = int((entity_alignment.get("overlap_status") == "overlap").sum()) if not entity_alignment.empty else 0
    summary["convergence_count"] = int((triangulation.get("alignment_status") == "convergent").sum()) if not triangulation.empty else 0
    summary["divergence_count"] = int((triangulation.get("alignment_status") == "divergent").sum()) if not triangulation.empty else 0
    summary["recommended_sequence"] = [
        "Summarize archival/tabular evidence first.",
        "Review text evidence for corroboration, divergence, and mechanism clues.",
        "Write an integrated synthesis with matched claims, tensions, and follow-up tests.",
    ]

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    pd.DataFrame(evidence_rows).to_csv(artifacts_dir / "evidence_inventory.csv", index=False, encoding="utf-8-sig")
    entity_alignment.to_csv(artifacts_dir / "entity_alignment.csv", index=False, encoding="utf-8-sig")
    triangulation.to_csv(artifacts_dir / "triangulation_matrix.csv", index=False, encoding="utf-8-sig")
    write_json(artifacts_dir / "synthesis_summary.json", summary)
    write_markdown(
        reports_dir / "mixed_method_report.md",
        [
            "# Mixed Method Synthesis Report",
            "",
            f"- Integration readiness: {summary['integration_readiness']}",
            f"- Overlap entities: {summary['overlap_entity_count']}",
            f"- Convergences: {summary['convergence_count']}",
            f"- Divergences: {summary['divergence_count']}",
            "",
            "## Recommended sequence",
            *[f"- {step}" for step in summary["recommended_sequence"]],
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/evidence_inventory.csv",
            "artifacts/entity_alignment.csv",
            "artifacts/triangulation_matrix.csv",
            "artifacts/synthesis_summary.json",
        ],
        "report_files": ["reports/mixed_method_report.md", "reports/route_summary.md"],
    }
