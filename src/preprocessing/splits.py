from __future__ import annotations

from math import ceil

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing.contracts import PreparedDatasetBundle


def _supervised_test_count(size: int) -> int:
    if size < 2:
        return 0
    return max(1, ceil(size * 0.25))


def _safe_train_test_indices(
    frame: pd.DataFrame,
    *,
    label_column: str | None = None,
) -> tuple[list[int], list[int], str]:
    indices = list(range(len(frame)))
    if len(indices) < 2:
        return indices, [], "insufficient_rows"

    test_count = _supervised_test_count(len(indices))
    stratify = None
    strategy = "random_holdout"
    if label_column and label_column in frame.columns:
        label_counts = frame[label_column].value_counts(dropna=False)
        if len(label_counts) > 1 and int(label_counts.min()) >= 2 and len(frame) >= 4:
            stratify = frame[label_column]
            strategy = "stratified_holdout"

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_count,
        random_state=42,
        stratify=stratify,
    )
    return sorted(train_idx), sorted(test_idx), strategy


def _panel_time_split(frame: pd.DataFrame, *, entity_column: str, time_column: str) -> tuple[list[int], list[int]]:
    working = frame.reset_index().rename(columns={"index": "row_position"}).copy()
    working[time_column] = pd.to_datetime(working[time_column], errors="coerce")
    working = working.sort_values([entity_column, time_column, "row_position"])

    test_positions = (
        working.groupby(entity_column, dropna=False)["row_position"].tail(1).astype(int).tolist()
    )
    test_set = set(test_positions)
    train_positions = [index for index in range(len(frame)) if index not in test_set]
    if not train_positions or not test_positions:
        # Fallback to group holdout to preserve entity boundaries and avoid cross-group leakage
        return _group_holdout_split(frame, group_column=entity_column)
    return sorted(train_positions), sorted(test_positions)


def _chronological_split(frame: pd.DataFrame, *, time_column: str) -> tuple[list[int], list[int]]:
    working = frame.reset_index().rename(columns={"index": "row_position"}).copy()
    working[time_column] = pd.to_datetime(working[time_column], errors="coerce")
    working = working.sort_values([time_column, "row_position"])
    test_count = _supervised_test_count(len(working))
    if test_count == 0:
        return list(range(len(frame))), []
    test_positions = working["row_position"].tail(test_count).astype(int).tolist()
    test_set = set(test_positions)
    train_positions = [index for index in range(len(frame)) if index not in test_set]
    return sorted(train_positions), sorted(test_positions)


def _group_holdout_split(frame: pd.DataFrame, *, group_column: str) -> tuple[list[int], list[int]]:
    working = frame.reset_index().rename(columns={"index": "row_position"}).copy()
    group_values = sorted(working[group_column].astype(str).fillna("missing").unique().tolist())
    test_group_count = _supervised_test_count(len(group_values))
    if test_group_count == 0:
        return list(range(len(frame))), []
    held_out_groups = set(group_values[-test_group_count:])
    test_positions = working.loc[
        working[group_column].astype(str).fillna("missing").isin(held_out_groups),
        "row_position",
    ].astype(int).tolist()
    test_set = set(test_positions)
    train_positions = [index for index in range(len(frame)) if index not in test_set]
    return sorted(train_positions), sorted(test_positions)


def _tabular_rows(bundle: PreparedDatasetBundle) -> list[dict[str, object]]:
    if bundle.tabular is None:
        return []

    frame = pd.read_csv(bundle.tabular.cleaned_path)
    if bundle.tabular.entity_column and bundle.tabular.time_column:
        train_idx, test_idx = _panel_time_split(
            frame,
            entity_column=bundle.tabular.entity_column,
            time_column=bundle.tabular.time_column,
        )
        strategy = "panel_time_holdout"
    elif bundle.tabular.time_column:
        train_idx, test_idx = _chronological_split(frame, time_column=bundle.tabular.time_column)
        strategy = "chronological_holdout"
    elif bundle.tabular.entity_column:
        train_idx, test_idx = _group_holdout_split(frame, group_column=bundle.tabular.entity_column)
        strategy = "group_holdout"
    else:
        train_idx, test_idx, strategy = _safe_train_test_indices(
            frame,
            label_column=bundle.tabular.target_column,
        )

    rows: list[dict[str, object]] = []
    for split_name, positions in (("train", train_idx), ("test", test_idx)):
        for position in positions:
            rows.append(
                {
                    "source_modality": "tabular",
                    "split_name": split_name,
                    "split_strategy": strategy,
                    "row_position": int(position),
                }
            )
    return rows


def _text_rows(bundle: PreparedDatasetBundle) -> list[dict[str, object]]:
    if bundle.text is None:
        return []

    frame = pd.read_csv(bundle.text.cleaned_path)
    document_id_column = bundle.text.document_id_column
    if bundle.text.date_column and bundle.text.date_column in frame.columns:
        train_idx, test_idx = _chronological_split(frame, time_column=bundle.text.date_column)
        strategy = "text_temporal_holdout"
    elif bundle.text.entity_column and bundle.text.entity_column in frame.columns:
        train_idx, test_idx = _group_holdout_split(frame, group_column=bundle.text.entity_column)
        strategy = "text_group_holdout"
    elif bundle.text.label_column and bundle.text.label_column in frame.columns:
        train_idx, test_idx, fallback_strategy = _safe_train_test_indices(
            frame,
            label_column=bundle.text.label_column,
        )
        strategy = "text_stratified_holdout" if fallback_strategy == "stratified_holdout" else "text_random_holdout"
    else:
        rows = []
        for row in frame.itertuples(index=False):
            rows.append(
                {
                    "source_modality": "text",
                    "split_name": "analysis",
                    "split_strategy": "text_research_brief_only",
                    "document_id": getattr(row, document_id_column),
                }
            )
        return rows

    rows: list[dict[str, object]] = []
    for split_name, positions in (("train", train_idx), ("test", test_idx)):
        for position in positions:
            rows.append(
                {
                    "source_modality": "text",
                    "split_name": split_name,
                    "split_strategy": strategy,
                    "document_id": frame.iloc[position][document_id_column],
                }
            )
    return rows


def _vision_rows(bundle: PreparedDatasetBundle) -> list[dict[str, object]]:
    if bundle.vision is None:
        return []

    frame = pd.read_csv(bundle.vision.cleaned_path)
    group_column = bundle.vision.document_id_column
    train_idx, test_idx = _group_holdout_split(frame, group_column=group_column)
    rows: list[dict[str, object]] = []
    for split_name, positions in (("train", train_idx), ("test", test_idx)):
        for position in positions:
            row = frame.iloc[position]
            rows.append(
                {
                    "source_modality": "vision",
                    "split_name": split_name,
                    "split_strategy": "document_group_holdout",
                    "document_id": row[group_column],
                    "page_id": row[bundle.vision.page_id_column],
                }
            )
    return rows


def build_split_assignment_rows(bundle: PreparedDatasetBundle) -> list[dict[str, object]]:
    return [
        *_tabular_rows(bundle),
        *_text_rows(bundle),
        *_vision_rows(bundle),
    ]
