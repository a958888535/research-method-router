from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


MISSING_TEXT_VALUES = {"", "na", "n/a", "null", "none", "nan", "missing"}


def normalize_column_name(name: str) -> str:
    value = re.sub(r"\s+", " ", str(name).strip()).casefold()
    value = re.sub(r"[^\w\u4e00-\U0009ffff]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "column"


def build_field_mapping(columns: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    seen: dict[str, int] = {}
    for column in columns:
        normalized = normalize_column_name(column)
        index = seen.get(normalized, 0)
        seen[normalized] = index + 1
        if index:
            normalized = f"{normalized}_{index + 1}"
        mapping[str(column)] = normalized
    return mapping


def normalize_missing_values(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in cleaned.columns:
        if cleaned[column].dtype != "object":
            continue
        cleaned[column] = cleaned[column].map(
            lambda value: pd.NA
            if isinstance(value, str) and value.strip().casefold() in MISSING_TEXT_VALUES
            else value
        )
    return cleaned


def resolve_column_reference(reference: str | None, field_mapping: dict[str, str]) -> str | None:
    if reference is None:
        return None
    if reference in field_mapping.values():
        return reference
    normalized_reference = normalize_column_name(reference)
    for original, normalized in field_mapping.items():
        if original == reference or normalize_column_name(original) == normalized_reference:
            return normalized
    return normalized_reference if normalized_reference in field_mapping.values() else None


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
