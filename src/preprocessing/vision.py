from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image

from preprocessing.contracts import PreparedVisionDataset
from preprocessing.validators import (
    build_field_mapping,
    ensure_parent,
    normalize_missing_values,
    resolve_column_reference,
)


def _read_manifest(path: Path) -> pd.DataFrame:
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
    raise ValueError(f"Unsupported vision input: {path}")


def _copy_standardized_image(source_path: Path, output_dir: Path, document_id: str, page_id: str) -> tuple[str, int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared_name = f"{document_id}_{page_id}.png".replace("/", "_").replace("\\", "_")
    prepared_path = output_dir / prepared_name

    image = Image.open(source_path).convert("RGB")
    image.thumbnail((512, 512))
    image.save(prepared_path, format="PNG")
    width, height = image.size
    return str(prepared_path), int(width), int(height)


def prepare_vision_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    document_id_column: str = "document_id",
    page_id_column: str = "page_id",
    image_path_column: str = "image_path",
    label_column: str | None = None,
) -> PreparedVisionDataset:
    source_path = Path(input_path).resolve()
    output_path = Path(output_dir).resolve() / "vision_clean.csv"
    prepared_image_dir = Path(output_dir).resolve() / "vision_pages"

    frame = _read_manifest(source_path)
    original_columns = [str(column) for column in frame.columns]
    field_mapping = build_field_mapping(original_columns)
    cleaned = frame.rename(columns=field_mapping)
    cleaned = normalize_missing_values(cleaned)

    resolved_document_id = resolve_column_reference(document_id_column, field_mapping)
    resolved_page_id = resolve_column_reference(page_id_column, field_mapping)
    resolved_image_path = resolve_column_reference(image_path_column, field_mapping)
    resolved_label = resolve_column_reference(label_column, field_mapping)

    required_columns = {
        "document_id": resolved_document_id,
        "page_id": resolved_page_id,
        "image_path": resolved_image_path,
    }
    for name, column in required_columns.items():
        if not column or column not in cleaned.columns:
            raise ValueError(f"Vision input must contain a {name} column.")

    cleaned = cleaned.dropna(subset=[resolved_document_id, resolved_page_id, resolved_image_path]).copy()
    cleaned[resolved_document_id] = cleaned[resolved_document_id].astype(str)
    cleaned[resolved_page_id] = cleaned[resolved_page_id].astype(str)
    cleaned[resolved_image_path] = cleaned[resolved_image_path].astype(str)

    prepared_paths: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    for row in cleaned.itertuples(index=False):
        image_path = Path(getattr(row, resolved_image_path)).expanduser().resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Vision input image not found: {image_path}")
        prepared_path, width, height = _copy_standardized_image(
            image_path,
            prepared_image_dir,
            str(getattr(row, resolved_document_id)),
            str(getattr(row, resolved_page_id)),
        )
        prepared_paths.append(prepared_path)
        widths.append(width)
        heights.append(height)

    cleaned["prepared_image_path"] = prepared_paths
    cleaned["width"] = widths
    cleaned["height"] = heights
    cleaned["aspect_ratio"] = cleaned["width"] / cleaned["height"].replace(0, 1)
    cleaned = cleaned.drop_duplicates(subset=[resolved_document_id, resolved_page_id], keep="first")

    ensure_parent(output_path)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")

    reverse_mapping = {normalized: original for original, normalized in field_mapping.items()}
    data_dictionary_rows: list[dict[str, object]] = []
    feature_manifest_rows: list[dict[str, object]] = []
    for column in cleaned.columns:
        role = "feature"
        if column == resolved_document_id:
            role = "document_id"
        elif column == resolved_page_id:
            role = "page_id"
        elif column == resolved_image_path:
            role = "image_path"
        elif column == "prepared_image_path":
            role = "prepared_image_path"
        elif resolved_label and column == resolved_label:
            role = "label"

        detected_type = "numeric" if pd.api.types.is_numeric_dtype(cleaned[column]) else "text"
        data_dictionary_rows.append(
            {
                "column_name": reverse_mapping.get(column, column),
                "normalized_name": column,
                "detected_type": detected_type,
                "role": role,
                "source_modality": "vision",
                "missing_count": int(cleaned[column].isna().sum()),
            }
        )
        feature_manifest_rows.append(
            {
                "feature_name": column,
                "feature_role": role,
                "source_modality": "vision",
                "detected_type": detected_type,
                "is_target": role == "label",
            }
        )

    corpus_summary = {
        "page_count": int(len(cleaned)),
        "document_count": int(cleaned[resolved_document_id].nunique()),
        "average_width": float(cleaned["width"].mean()) if len(cleaned) else 0.0,
        "average_height": float(cleaned["height"].mean()) if len(cleaned) else 0.0,
        "label_column_present": bool(resolved_label),
    }

    return PreparedVisionDataset(
        source_path=source_path,
        cleaned_path=output_path,
        page_count=len(cleaned),
        document_count=int(cleaned[resolved_document_id].nunique()),
        field_mapping=field_mapping,
        document_id_column=resolved_document_id,
        page_id_column=resolved_page_id,
        image_path_column=resolved_image_path,
        prepared_image_path_column="prepared_image_path",
        label_column=resolved_label,
        corpus_summary=corpus_summary,
        data_dictionary_rows=data_dictionary_rows,
        feature_manifest_rows=feature_manifest_rows,
    )
