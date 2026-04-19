from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

from preprocessing.contracts import PreparedTabularDataset
from preprocessing.validators import (
    build_field_mapping,
    ensure_parent,
    normalize_missing_values,
    resolve_column_reference,
)


def _read_tabular(path: Path) -> pd.DataFrame:
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported tabular input: {path}")


def prepare_tabular_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    target_column: str | None = None,
    entity_column: str | None = None,
    time_column: str | None = None,
) -> PreparedTabularDataset:
    source_path = Path(input_path).resolve()
    output_path = Path(output_dir).resolve() / "tabular_clean.csv"
    frame = _read_tabular(source_path)
    original_columns = [str(column) for column in frame.columns]
    field_mapping = build_field_mapping(original_columns)

    cleaned = frame.rename(columns=field_mapping)
    cleaned = normalize_missing_values(cleaned)

    resolved_target = resolve_column_reference(target_column, field_mapping)
    resolved_entity = resolve_column_reference(entity_column, field_mapping)
    resolved_time = resolve_column_reference(time_column, field_mapping)

    for column in cleaned.columns:
        if resolved_time and column == resolved_time:
            try:
                cleaned[column] = pd.to_datetime(cleaned[column])
            except (TypeError, ValueError):
                pass

    numeric_columns = [column for column in cleaned.columns if is_numeric_dtype(cleaned[column])]
    date_columns = [
        column
        for column in cleaned.columns
        if pd.api.types.is_datetime64_any_dtype(cleaned[column])
    ]
    id_columns = sorted(
        {
            column
            for column in cleaned.columns
            if column.endswith("_id") or column in {resolved_entity, resolved_time}
        }
        - {None}
    )
    categorical_columns = [
        column
        for column in cleaned.columns
        if column not in numeric_columns and column not in date_columns
    ]

    ensure_parent(output_path)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")

    data_dictionary_rows: list[dict[str, object]] = []
    feature_manifest_rows: list[dict[str, object]] = []
    reverse_mapping = {normalized: original for original, normalized in field_mapping.items()}
    for column in cleaned.columns:
        role = "feature"
        if column == resolved_target:
            role = "target"
        elif column == resolved_entity:
            role = "entity_id"
        elif column == resolved_time:
            role = "time_id"
        elif column in id_columns:
            role = "id"

        detected_type = (
            "numeric"
            if column in numeric_columns
            else "date"
            if column in date_columns
            else "categorical"
        )
        data_dictionary_rows.append(
            {
                "column_name": reverse_mapping.get(column, column),
                "normalized_name": column,
                "detected_type": detected_type,
                "role": role,
                "source_modality": "tabular",
                "missing_count": int(cleaned[column].isna().sum()),
            }
        )
        feature_manifest_rows.append(
            {
                "feature_name": column,
                "feature_role": role,
                "source_modality": "tabular",
                "detected_type": detected_type,
                "is_target": role == "target",
            }
        )

    return PreparedTabularDataset(
        source_path=source_path,
        cleaned_path=output_path,
        row_count=len(cleaned),
        columns=list(cleaned.columns),
        field_mapping=field_mapping,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        date_columns=date_columns,
        id_columns=id_columns,
        target_column=resolved_target,
        entity_column=resolved_entity,
        time_column=resolved_time,
        data_dictionary_rows=data_dictionary_rows,
        feature_manifest_rows=feature_manifest_rows,
    )
