from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.graph import infer_graph_columns


def load_tabular_data(package_dir: Path) -> pd.DataFrame:
    return pd.read_csv(package_dir / "prepared" / "tabular_clean.csv")


def load_text_data(package_dir: Path) -> pd.DataFrame:
    return pd.read_csv(package_dir / "prepared" / "text_clean.csv")


def load_vision_data(package_dir: Path) -> pd.DataFrame:
    return pd.read_csv(package_dir / "prepared" / "vision_clean.csv")


def load_graph_data(package_dir: Path) -> pd.DataFrame:
    edge_list_path = package_dir / "prepared" / "edge_list_clean.csv"
    if edge_list_path.exists():
        return pd.read_csv(edge_list_path)
    return load_tabular_data(package_dir)


def split_features(
    frame: pd.DataFrame,
    *,
    target_column: str,
    drop_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    drop_columns = drop_columns or []
    working = frame.copy()
    y = working[target_column]
    X = working.drop(columns=[target_column, *[column for column in drop_columns if column in working.columns]])

    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in X.columns if column not in numeric_columns]

    if numeric_columns:
        X.loc[:, numeric_columns] = X[numeric_columns].fillna(X[numeric_columns].median())
    if categorical_columns:
        X.loc[:, categorical_columns] = X[categorical_columns].fillna("missing").astype(str)
        X = pd.get_dummies(X, columns=categorical_columns, drop_first=False)

    X = X.replace([np.inf, -np.inf], 0).fillna(0)
    return X, y


def is_binary_target(target: pd.Series) -> bool:
    non_null = pd.Series(target).dropna().unique().tolist()
    return len(non_null) <= 2 and set(non_null).issubset({0, 1, 0.0, 1.0, False, True})


def safe_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    stratify = y if is_binary_target(y) and y.nunique() > 1 else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def load_split_assignment(
    package_dir: Path,
    *,
    override_path: str | None = None,
    source_modality: str,
) -> pd.DataFrame | None:
    candidate = Path(override_path).resolve() if override_path else (package_dir / "prepared" / "split_assignment.csv")
    if not candidate.exists():
        return None
    frame = pd.read_csv(candidate)
    filtered = frame.loc[frame["source_modality"] == source_modality].copy()
    return filtered if not filtered.empty else None


def split_indices_from_assignment(
    assignment: pd.DataFrame | None,
    *,
    identifier_column: str,
    frame: pd.DataFrame,
) -> tuple[pd.Index, pd.Index, dict[str, str]] | None:
    if assignment is None or "split_name" not in assignment.columns:
        return None

    train_rows = assignment.loc[assignment["split_name"] == "train"]
    test_rows = assignment.loc[assignment["split_name"] == "test"]
    if train_rows.empty or test_rows.empty or identifier_column not in assignment.columns:
        return None

    train_values = set(train_rows[identifier_column].dropna().tolist())
    test_values = set(test_rows[identifier_column].dropna().tolist())
    train_index = frame.index[frame[identifier_column].isin(train_values)]
    test_index = frame.index[frame[identifier_column].isin(test_values)]
    if len(train_index) == 0 or len(test_index) == 0:
        return None

    return train_index, test_index, {
        "split_source": "prepared_split_assignment",
        "split_strategy": str(test_rows["split_strategy"].iloc[0]),
    }


def split_positions_from_assignment(
    assignment: pd.DataFrame | None,
) -> tuple[pd.Index, pd.Index, dict[str, str]] | None:
    if assignment is None or "split_name" not in assignment.columns or "row_position" not in assignment.columns:
        return None

    train_rows = assignment.loc[assignment["split_name"] == "train", "row_position"].dropna()
    test_rows = assignment.loc[assignment["split_name"] == "test", "row_position"].dropna()
    if train_rows.empty or test_rows.empty:
        return None

    return pd.Index(train_rows.astype(int).tolist()), pd.Index(test_rows.astype(int).tolist()), {
        "split_source": "prepared_split_assignment",
        "split_strategy": str(assignment.loc[assignment["split_name"] == "test", "split_strategy"].iloc[0]),
    }


def default_index_split(
    index: pd.Index,
    target: pd.Series,
    *,
    random_state: int = 42,
) -> tuple[pd.Index, pd.Index, dict[str, str]]:
    stratify = target if is_binary_target(target) and target.nunique() > 1 and int(target.value_counts().min()) >= 2 else None
    train_index, test_index = train_test_split(
        list(index),
        test_size=0.25,
        random_state=random_state,
        stratify=stratify,
    )
    return pd.Index(train_index), pd.Index(test_index), {
        "split_source": "runtime_default_split",
        "split_strategy": "stratified_holdout" if stratify is not None else "random_holdout",
    }


def rmse(truth: pd.Series | np.ndarray, prediction: pd.Series | np.ndarray) -> float:
    truth_array = np.asarray(truth, dtype=float)
    prediction_array = np.asarray(prediction, dtype=float)
    return float(np.sqrt(np.mean((truth_array - prediction_array) ** 2)))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def build_graph_from_frame(frame: pd.DataFrame) -> tuple[nx.Graph, str, str, str | None]:
    source_column, target_column, weight_column = infer_graph_columns(frame)
    graph = nx.Graph()
    for row in frame.itertuples(index=False):
        source = getattr(row, source_column)
        target = getattr(row, target_column)
        if pd.isna(source) or pd.isna(target):
            continue
        weight = getattr(row, weight_column) if weight_column else 1.0
        try:
            numeric_weight = float(weight)
        except (TypeError, ValueError):
            numeric_weight = 1.0
        graph.add_edge(str(source), str(target), weight=numeric_weight)
    return graph, source_column, target_column, weight_column


def graph_node_feature_frame(graph: nx.Graph) -> pd.DataFrame:
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(columns=["node_id", "degree", "weighted_degree", "pagerank", "clustering", "core_number"])

    degree = dict(graph.degree())
    weighted_degree = dict(graph.degree(weight="weight"))
    pagerank = nx.pagerank(graph, weight="weight")
    clustering = nx.clustering(graph, weight="weight")
    core_number = nx.core_number(graph) if graph.number_of_edges() else {node: 0 for node in graph.nodes()}
    node_ids = [str(node) for node in graph.nodes()]
    return pd.DataFrame(
        {
            "node_id": node_ids,
        }
    ).assign(
        degree=lambda df: df["node_id"].map(lambda node: float(degree.get(node, 0.0))),
        weighted_degree=lambda df: df["node_id"].map(lambda node: float(weighted_degree.get(node, 0.0))),
        pagerank=lambda df: df["node_id"].map(lambda node: float(pagerank.get(node, 0.0))),
        clustering=lambda df: df["node_id"].map(lambda node: float(clustering.get(node, 0.0))),
        core_number=lambda df: df["node_id"].map(lambda node: float(core_number.get(node, 0.0))),
    )
