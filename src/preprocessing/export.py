from __future__ import annotations

from pathlib import Path

import pandas as pd

from preprocessing.contracts import PreparedDatasetBundle
from preprocessing.splits import build_split_assignment_rows
from preprocessing.tabular import prepare_tabular_dataset
from preprocessing.text import prepare_text_dataset
from preprocessing.vision import prepare_vision_dataset
from utils.graph import maybe_build_edge_list


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    try:
        frame = pd.DataFrame(rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, encoding="utf-8-sig")
    except PermissionError as exc:
        raise PermissionError(f"Cannot write CSV to {path}: permission denied") from exc
    except OSError as exc:
        raise OSError(f"Cannot write CSV to {path}: {exc}") from exc


def _write_optional_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    _write_csv(path, rows)


def _write_preprocess_report(bundle: PreparedDatasetBundle) -> None:
    lines = ["# Preprocess Report", ""]
    if bundle.tabular is not None:
        lines.extend(
            [
                f"Tabular rows: {bundle.tabular.row_count}",
                f"Tabular columns: {len(bundle.tabular.columns)}",
                f"Graph edge list exported: {str((bundle.output_dir / 'edge_list_clean.csv').exists()).lower()}",
                "",
            ]
        )
    else:
        lines.extend([f"Tabular rows: 0 ({bundle.missing_reasons.get('tabular', 'not provided')})", ""])

    if bundle.text is not None:
        lines.extend(
            [
                f"Text documents: {bundle.text.document_count}",
                f"Average text length (chars): {bundle.text.corpus_summary.get('average_text_length_chars', 0):.2f}",
                "",
            ]
        )
    else:
        lines.extend([f"Text documents: 0 ({bundle.missing_reasons.get('text', 'not provided')})", ""])

    if bundle.vision is not None:
        lines.extend(
            [
                f"Vision pages: {bundle.vision.page_count}",
                f"Vision documents: {bundle.vision.document_count}",
                "",
            ]
        )
    else:
        lines.extend([f"Vision pages: 0 ({bundle.missing_reasons.get('vision', 'not provided')})", ""])

    split_path = bundle.output_dir / "split_recommendation.csv"
    if split_path.exists():
        split_frame = pd.read_csv(split_path)
        lines.extend(
            [
                "Split recommendations:",
                *[
                    f"- {row.source_modality}: {row.split_strategy}"
                    for row in split_frame.itertuples(index=False)
                ],
                "",
            ]
        )

    label_profile_path = bundle.output_dir / "label_profile.csv"
    if label_profile_path.exists():
        label_profile = pd.read_csv(label_profile_path)
        lines.extend([f"Label profile rows: {len(label_profile)}", ""])

    chunks_path = bundle.output_dir / "text_chunks.csv"
    if chunks_path.exists():
        chunk_frame = pd.read_csv(chunks_path)
        lines.extend([f"Text chunks: {len(chunk_frame)}", ""])

    try:
        (bundle.output_dir / "preprocess_report.md").write_text("\n".join(lines), encoding="utf-8")
    except PermissionError as exc:
        raise PermissionError(f"Cannot write preprocess report to {bundle.output_dir}: permission denied") from exc
    except OSError as exc:
        raise OSError(f"Cannot write preprocess report to {bundle.output_dir}: {exc}") from exc


def _split_recommendation_rows(bundle: PreparedDatasetBundle) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if bundle.tabular is not None:
        strategy = "random_holdout"
        leakage_warning = "Use row-level random holdout only when there is no stronger grouping or time structure."
        if bundle.tabular.entity_column and bundle.tabular.time_column:
            strategy = "panel_time_holdout"
            leakage_warning = "Keep future periods out of training and avoid leaking the same entity across evaluation windows."
        elif bundle.tabular.time_column:
            strategy = "chronological_holdout"
            leakage_warning = "Train on earlier periods and evaluate on later periods."
        elif bundle.tabular.entity_column:
            strategy = "group_holdout"
            leakage_warning = "Keep entities separated across train and evaluation splits."
        rows.append(
            {
                "source_modality": "tabular",
                "split_strategy": strategy,
                "group_column": bundle.tabular.entity_column or "",
                "time_column": bundle.tabular.time_column or "",
                "target_or_label_column": bundle.tabular.target_column or "",
                "leakage_warning": leakage_warning,
            }
        )

    if bundle.text is not None:
        strategy = "text_research_brief_only"
        leakage_warning = "No supervised split suggested because no label column was provided."
        if bundle.text.label_column and bundle.text.date_column:
            strategy = "text_temporal_holdout"
            leakage_warning = "Train on earlier documents and evaluate on later documents to reduce temporal leakage."
        elif bundle.text.label_column and bundle.text.entity_column:
            strategy = "text_group_holdout"
            leakage_warning = "Split by entity where possible so similar disclosures from the same entity do not leak."
        elif bundle.text.label_column:
            strategy = "text_stratified_holdout"
            leakage_warning = "Use stratified sampling to preserve class balance."
        rows.append(
            {
                "source_modality": "text",
                "split_strategy": strategy,
                "group_column": bundle.text.entity_column or "",
                "time_column": bundle.text.date_column or "",
                "target_or_label_column": bundle.text.label_column or "",
                "leakage_warning": leakage_warning,
            }
        )

    if bundle.vision is not None:
        rows.append(
            {
                "source_modality": "vision",
                "split_strategy": "document_group_holdout",
                "group_column": bundle.vision.document_id_column,
                "time_column": "",
                "target_or_label_column": bundle.vision.label_column or "",
                "leakage_warning": "Keep pages from the same document in the same split.",
            }
        )

    return rows


def _label_profile_rows(bundle: PreparedDatasetBundle) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if bundle.text is None or not bundle.text.label_column:
        return rows

    frame = pd.read_csv(bundle.text.cleaned_path)
    label_column = bundle.text.label_column
    counts = frame[label_column].value_counts(dropna=False).sort_index()
    total = max(int(len(frame)), 1)
    for value, count in counts.items():
        rows.append(
            {
                "source_modality": "text",
                "label_column": label_column,
                "label_value": value,
                "count": int(count),
                "share": round(float(count) / total, 6),
            }
        )
    return rows


def _chunk_text_rows(bundle: PreparedDatasetBundle, *, max_words: int = 120) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if bundle.text is None:
        return rows

    frame = pd.read_csv(bundle.text.cleaned_path)
    document_id_column = bundle.text.document_id_column
    text_column = bundle.text.text_column
    for row in frame.itertuples(index=False):
        document_id = getattr(row, document_id_column)
        text_value = str(getattr(row, text_column))
        words = text_value.split()
        if not words:
            continue
        for chunk_index, start in enumerate(range(0, len(words), max_words), start=1):
            chunk_words = words[start : start + max_words]
            rows.append(
                {
                    "chunk_id": f"{document_id}-c{chunk_index}",
                    "document_id": document_id,
                    "chunk_order": chunk_index,
                    "start_word": start,
                    "end_word": start + len(chunk_words),
                    "word_count": len(chunk_words),
                    "chunk_text": " ".join(chunk_words),
                }
            )
    return rows


def prepare_inputs(
    *,
    output_dir: str | Path,
    tabular_input: str | Path | None = None,
    text_input: str | Path | None = None,
    vision_input: str | Path | None = None,
    target_column: str | None = None,
    entity_column: str | None = None,
    time_column: str | None = None,
    label_column: str | None = None,
    text_column: str = "text",
    document_id_column: str = "document_id",
    page_id_column: str = "page_id",
    image_path_column: str = "image_path",
) -> PreparedDatasetBundle:
    prepared_dir = Path(output_dir).resolve()
    prepared_dir.mkdir(parents=True, exist_ok=True)

    bundle = PreparedDatasetBundle(output_dir=prepared_dir)

    if tabular_input is not None:
        bundle.tabular = prepare_tabular_dataset(
            tabular_input,
            prepared_dir,
            target_column=target_column,
            entity_column=entity_column,
            time_column=time_column,
        )
        bundle.feature_manifest_rows.extend(bundle.tabular.feature_manifest_rows)
        bundle.data_dictionary_rows.extend(bundle.tabular.data_dictionary_rows)

        cleaned_tabular = pd.read_csv(bundle.tabular.cleaned_path)
        edge_list = maybe_build_edge_list(cleaned_tabular)
        if edge_list is not None:
            edge_list.to_csv(prepared_dir / "edge_list_clean.csv", index=False, encoding="utf-8-sig")
    else:
        bundle.missing_reasons["tabular"] = "tabular input not provided"

    if text_input is not None:
        bundle.text = prepare_text_dataset(
            text_input,
            prepared_dir,
            text_column=text_column,
            document_id_column=document_id_column,
            label_column=label_column,
            entity_column=entity_column,
        )
        bundle.feature_manifest_rows.extend(bundle.text.feature_manifest_rows)
        bundle.data_dictionary_rows.extend(bundle.text.data_dictionary_rows)
    else:
        bundle.missing_reasons["text"] = "text input not provided"

    if vision_input is not None:
        bundle.vision = prepare_vision_dataset(
            vision_input,
            prepared_dir,
            document_id_column=document_id_column,
            page_id_column=page_id_column,
            image_path_column=image_path_column,
            label_column=label_column,
        )
        bundle.feature_manifest_rows.extend(bundle.vision.feature_manifest_rows)
        bundle.data_dictionary_rows.extend(bundle.vision.data_dictionary_rows)
    else:
        bundle.missing_reasons["vision"] = "vision input not provided"

    _write_csv(prepared_dir / "feature_manifest.csv", bundle.feature_manifest_rows)
    _write_csv(prepared_dir / "data_dictionary.csv", bundle.data_dictionary_rows)
    _write_optional_csv(prepared_dir / "split_recommendation.csv", _split_recommendation_rows(bundle))
    _write_optional_csv(prepared_dir / "split_assignment.csv", build_split_assignment_rows(bundle))
    _write_optional_csv(prepared_dir / "label_profile.csv", _label_profile_rows(bundle))
    _write_optional_csv(prepared_dir / "text_chunks.csv", _chunk_text_rows(bundle))
    _write_preprocess_report(bundle)
    return bundle
