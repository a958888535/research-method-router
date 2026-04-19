from __future__ import annotations

import pandas as pd


def infer_graph_columns(frame: pd.DataFrame) -> tuple[str, str, str | None]:
    lower_columns = {column.casefold(): column for column in frame.columns}
    source_column = lower_columns.get("source") or lower_columns.get("from") or lower_columns.get("src")
    target_column = lower_columns.get("target") or lower_columns.get("to") or lower_columns.get("dst")
    weight_column = lower_columns.get("weight") or lower_columns.get("score") or lower_columns.get("value")
    if source_column is None or target_column is None:
        raise ValueError("Graph-style input must contain source and target columns.")
    return source_column, target_column, weight_column


def maybe_build_edge_list(frame: pd.DataFrame) -> pd.DataFrame | None:
    try:
        source_column, target_column, weight_column = infer_graph_columns(frame)
    except ValueError:
        return None

    selected_columns: list[str] = [source_column, target_column]
    rename_map = {source_column: "source", target_column: "target"}
    if weight_column is not None:
        selected_columns.append(weight_column)
        rename_map[weight_column] = "weight"

    extras = [
        column
        for column in frame.columns
        if column not in selected_columns
    ]
    edge_list = frame.loc[:, [*selected_columns, *extras]].rename(columns=rename_map).copy()
    if "weight" not in edge_list.columns:
        edge_list["weight"] = 1.0

    leading_columns = ["source", "target", "weight"]
    trailing_columns = [column for column in edge_list.columns if column not in leading_columns]
    return edge_list.loc[:, [*leading_columns, *trailing_columns]]
