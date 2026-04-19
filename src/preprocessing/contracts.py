from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class PreparedTabularDataset:
    source_path: Path
    cleaned_path: Path
    row_count: int
    columns: list[str]
    field_mapping: dict[str, str]
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    date_columns: list[str] = field(default_factory=list)
    id_columns: list[str] = field(default_factory=list)
    target_column: str | None = None
    entity_column: str | None = None
    time_column: str | None = None
    data_dictionary_rows: list[dict[str, Any]] = field(default_factory=list)
    feature_manifest_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PreparedTextDataset:
    source_path: Path
    cleaned_path: Path
    document_count: int
    field_mapping: dict[str, str]
    text_column: str
    document_id_column: str
    label_column: str | None = None
    date_column: str | None = None
    entity_column: str | None = None
    corpus_summary: dict[str, Any] = field(default_factory=dict)
    data_dictionary_rows: list[dict[str, Any]] = field(default_factory=list)
    feature_manifest_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PreparedVisionDataset:
    source_path: Path
    cleaned_path: Path
    page_count: int
    document_count: int
    field_mapping: dict[str, str]
    document_id_column: str
    page_id_column: str
    image_path_column: str
    prepared_image_path_column: str
    label_column: str | None = None
    corpus_summary: dict[str, Any] = field(default_factory=dict)
    data_dictionary_rows: list[dict[str, Any]] = field(default_factory=list)
    feature_manifest_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PreparedDatasetBundle:
    output_dir: Path
    tabular: PreparedTabularDataset | None = None
    text: PreparedTextDataset | None = None
    vision: PreparedVisionDataset | None = None
    feature_manifest_rows: list[dict[str, Any]] = field(default_factory=list)
    data_dictionary_rows: list[dict[str, Any]] = field(default_factory=list)
    missing_reasons: dict[str, str] = field(default_factory=dict)
