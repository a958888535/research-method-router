from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from preprocessing.contracts import PreparedTextDataset
from preprocessing.validators import (
    build_field_mapping,
    ensure_parent,
    normalize_missing_values,
    resolve_column_reference,
)


def _read_text(path: Path) -> pd.DataFrame:
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported text input: {path}")


def _normalize_text_value(value: object) -> str:
    if value is None or value is pd.NA:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text


def prepare_text_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    text_column: str = "text",
    document_id_column: str = "document_id",
    label_column: str | None = None,
    date_column: str | None = None,
    entity_column: str | None = None,
) -> PreparedTextDataset:
    source_path = Path(input_path).resolve()
    output_path = Path(output_dir).resolve() / "text_clean.csv"
    frame = _read_text(source_path)
    original_columns = [str(column) for column in frame.columns]
    field_mapping = build_field_mapping(original_columns)
    cleaned = frame.rename(columns=field_mapping)
    cleaned = normalize_missing_values(cleaned)

    resolved_text = resolve_column_reference(text_column, field_mapping)
    resolved_document_id = resolve_column_reference(document_id_column, field_mapping)
    resolved_label = resolve_column_reference(label_column, field_mapping)
    resolved_date = resolve_column_reference(date_column, field_mapping)
    resolved_entity = resolve_column_reference(entity_column, field_mapping)

    if not resolved_text or resolved_text not in cleaned.columns:
        raise ValueError("Text input must contain a text column.")
    if not resolved_document_id or resolved_document_id not in cleaned.columns:
        raise ValueError("Text input must contain a document_id column.")

    cleaned[resolved_text] = cleaned[resolved_text].map(_normalize_text_value)
    cleaned = cleaned.loc[cleaned[resolved_text] != ""].copy()
    cleaned = cleaned.drop_duplicates(subset=[resolved_document_id], keep="first")
    cleaned["text_length_chars"] = cleaned[resolved_text].map(len)
    cleaned["text_length_words"] = cleaned[resolved_text].map(lambda value: len(value.split()))

    ensure_parent(output_path)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")

    data_dictionary_rows: list[dict[str, object]] = []
    feature_manifest_rows: list[dict[str, object]] = []
    reverse_mapping = {normalized: original for original, normalized in field_mapping.items()}
    for column in cleaned.columns:
        role = "feature"
        if column == resolved_document_id:
            role = "document_id"
        elif column == resolved_text:
            role = "text"
        elif resolved_label and column == resolved_label:
            role = "label"
        elif resolved_date and column == resolved_date:
            role = "date"
        elif resolved_entity and column == resolved_entity:
            role = "entity_id"

        detected_type = "numeric" if pd.api.types.is_numeric_dtype(cleaned[column]) else "text"
        data_dictionary_rows.append(
            {
                "column_name": reverse_mapping.get(column, column),
                "normalized_name": column,
                "detected_type": detected_type,
                "role": role,
                "source_modality": "text",
                "missing_count": int(cleaned[column].isna().sum()),
            }
        )
        feature_manifest_rows.append(
            {
                "feature_name": column,
                "feature_role": role,
                "source_modality": "text",
                "detected_type": detected_type,
                "is_target": role == "label",
            }
        )

    corpus_summary = {
        "document_count": int(len(cleaned)),
        "average_text_length_chars": float(cleaned["text_length_chars"].mean()) if len(cleaned) else 0.0,
        "average_text_length_words": float(cleaned["text_length_words"].mean()) if len(cleaned) else 0.0,
        "label_column_present": bool(resolved_label),
    }

    return PreparedTextDataset(
        source_path=source_path,
        cleaned_path=output_path,
        document_count=len(cleaned),
        field_mapping=field_mapping,
        text_column=resolved_text,
        document_id_column=resolved_document_id,
        label_column=resolved_label,
        date_column=resolved_date,
        entity_column=resolved_entity,
        corpus_summary=corpus_summary,
        data_dictionary_rows=data_dictionary_rows,
        feature_manifest_rows=feature_manifest_rows,
    )
