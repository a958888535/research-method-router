from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import networkx as nx
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from execution.tasks.shared import (
    build_graph_from_frame,
    graph_node_feature_frame,
    load_graph_data,
    write_json,
    write_markdown,
)


def _torch_geometric_available() -> bool:
    return importlib.util.find_spec("torch_geometric") is not None


def _sorted_edge(edge: tuple[str, str]) -> tuple[str, str]:
    left, right = edge
    return tuple(sorted((str(left), str(right))))


def _sample_negative_edges(
    graph: nx.Graph,
    *,
    count: int,
    excluded: set[tuple[str, str]] | None = None,
    seed: int = 42,
) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    nodes = list(graph.nodes())
    excluded = excluded or set()
    negatives: set[tuple[str, str]] = set()

    if len(nodes) < 2:
        return []

    max_pairs = (len(nodes) * (len(nodes) - 1)) // 2
    available = max_pairs - graph.number_of_edges() - len(excluded)
    target_count = max(0, min(count, available))

    while len(negatives) < target_count:
        left, right = rng.sample(nodes, 2)
        edge = _sorted_edge((left, right))
        if left == right or graph.has_edge(*edge) or edge in excluded or edge in negatives:
            continue
        negatives.add(edge)
    return sorted(negatives)


def _split_positive_edges(graph: nx.Graph, test_ratio: float = 0.25) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    edges = sorted(_sorted_edge(edge) for edge in graph.edges())
    if len(edges) <= 1:
        return edges, edges
    test_count = max(1, int(len(edges) * test_ratio))
    test_edges = edges[-test_count:]
    train_edges = edges[:-test_count]
    if not train_edges:
        train_edges = test_edges[:1]
    return train_edges, test_edges


def _heuristic_scores(graph: nx.Graph, edges: list[tuple[str, str]]) -> pd.DataFrame:
    degree = dict(graph.degree())
    pagerank = nx.pagerank(graph, weight="weight") if graph.number_of_edges() else {node: 0.0 for node in graph.nodes()}
    jaccard = {(_sorted_edge((left, right))): score for left, right, score in nx.jaccard_coefficient(graph, edges)}
    adamic = {(_sorted_edge((left, right))): score for left, right, score in nx.adamic_adar_index(graph, edges)}
    preferential = {
        (_sorted_edge((left, right))): score
        for left, right, score in nx.preferential_attachment(graph, edges)
    }
    rows = []
    for left, right in edges:
        common_neighbors = len(list(nx.common_neighbors(graph, left, right)))
        rows.append(
            {
                "source": left,
                "target": right,
                "common_neighbors": float(common_neighbors),
                "jaccard": float(jaccard.get(_sorted_edge((left, right)), 0.0)),
                "adamic_adar": float(adamic.get(_sorted_edge((left, right)), 0.0)),
                "preferential_attachment": float(preferential.get(_sorted_edge((left, right)), 0.0)),
                "source_degree": float(degree.get(left, 0.0)),
                "target_degree": float(degree.get(right, 0.0)),
                "source_pagerank": float(pagerank.get(left, 0.0)),
                "target_pagerank": float(pagerank.get(right, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def _run_fallback_link_prediction(graph: nx.Graph) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, dict[str, object]]:
    train_positive, test_positive = _split_positive_edges(graph)
    train_negative = _sample_negative_edges(graph, count=len(train_positive), seed=42)
    test_negative = _sample_negative_edges(
        graph,
        count=len(test_positive),
        excluded=set(train_negative),
        seed=84,
    )

    train_graph = graph.copy()
    train_graph.remove_edges_from(test_positive)

    train_edges = train_positive + train_negative
    test_edges = test_positive + test_negative
    train_labels = [1] * len(train_positive) + [0] * len(train_negative)
    test_labels = [1] * len(test_positive) + [0] * len(test_negative)

    train_features = _heuristic_scores(train_graph, train_edges)
    test_features = _heuristic_scores(train_graph, test_edges)

    feature_columns = [
        "common_neighbors",
        "jaccard",
        "adamic_adar",
        "preferential_attachment",
        "source_degree",
        "target_degree",
        "source_pagerank",
        "target_pagerank",
    ]
    model = LogisticRegression(max_iter=300, random_state=42)
    model.fit(train_features[feature_columns], train_labels)
    probabilities = model.predict_proba(test_features[feature_columns])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    prediction_frame = test_features.loc[:, ["source", "target"]].copy()
    prediction_frame["label"] = test_labels
    prediction_frame["score"] = probabilities
    prediction_frame["prediction"] = predictions
    prediction_frame["backend"] = "fallback"

    metrics = {
        "task_type": "graph_learning",
        "model_backend": "fallback",
        "model_name": "logistic_regression_on_graph_heuristics",
        "fallback_used": True,
        "candidate_count": int(len(prediction_frame)),
        "auc": round(float(roc_auc_score(test_labels, probabilities)), 4) if len(set(test_labels)) > 1 else 0.5,
        "average_precision": round(float(average_precision_score(test_labels, probabilities)), 4),
        "torch_geometric_available": False,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
    }
    train_history = pd.DataFrame(
        [{"epoch": 0, "train_loss": 0.0, "validation_auc": metrics["auc"], "backend": "fallback"}]
    )
    split_manifest = {
        "task_type": "graph_learning",
        "backend": "fallback",
        "train_positive_edges": len(train_positive),
        "train_negative_edges": len(train_negative),
        "test_positive_edges": len(test_positive),
        "test_negative_edges": len(test_negative),
    }
    return prediction_frame, metrics, train_history, split_manifest


def _run_pyg_link_prediction(graph: nx.Graph) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, dict[str, object]]:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch_geometric.nn import GCNConv

    train_positive, test_positive = _split_positive_edges(graph)
    train_negative = _sample_negative_edges(graph, count=len(train_positive), seed=42)
    test_negative = _sample_negative_edges(
        graph,
        count=len(test_positive),
        excluded=set(train_negative),
        seed=84,
    )

    nodes = sorted(str(node) for node in graph.nodes())
    node_to_idx = {node: index for index, node in enumerate(nodes)}
    node_features = graph_node_feature_frame(graph).set_index("node_id").reindex(nodes).fillna(0.0)
    x = torch.tensor(node_features.to_numpy(), dtype=torch.float32)

    def edge_tensor(edges: list[tuple[str, str]]) -> torch.Tensor:
        pairs = [[node_to_idx[left], node_to_idx[right]] for left, right in edges]
        if not pairs:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(pairs, dtype=torch.long).t().contiguous()

    train_edge_index = edge_tensor(train_positive)
    undirected_train_edge_index = torch.cat([train_edge_index, train_edge_index.flip(0)], dim=1)
    train_pos_edge = edge_tensor(train_positive)
    train_neg_edge = edge_tensor(train_negative)
    test_pos_edge = edge_tensor(test_positive)
    test_neg_edge = edge_tensor(test_negative)

    class Encoder(nn.Module):
        def __init__(self, in_channels: int) -> None:
            super().__init__()
            self.conv1 = GCNConv(in_channels, 32)
            self.conv2 = GCNConv(32, 16)

        def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            hidden = self.conv1(features, edge_index)
            hidden = F.relu(hidden)
            return self.conv2(hidden, edge_index)

    encoder = Encoder(x.shape[1])
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)
    history_rows: list[dict[str, float | int | str]] = []

    def decode(embeddings: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        if edges.numel() == 0:
            return torch.empty((0,), dtype=torch.float32)
        return (embeddings[edges[0]] * embeddings[edges[1]]).sum(dim=-1)

    def evaluate(embeddings: torch.Tensor) -> tuple[list[int], list[float], float, float]:
        labels = [1] * test_pos_edge.shape[1] + [0] * test_neg_edge.shape[1]
        edge_batch = torch.cat([test_pos_edge, test_neg_edge], dim=1)
        logits = decode(embeddings, edge_batch)
        probabilities = torch.sigmoid(logits).detach().cpu().tolist()
        auc = roc_auc_score(labels, probabilities) if len(set(labels)) > 1 else 0.5
        ap = average_precision_score(labels, probabilities)
        return labels, probabilities, float(auc), float(ap)

    for epoch in range(1, 31):
        encoder.train()
        optimizer.zero_grad()
        embeddings = encoder(x, undirected_train_edge_index)
        pos_logits = decode(embeddings, train_pos_edge)
        neg_logits = decode(embeddings, train_neg_edge)
        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat(
            [
                torch.ones(pos_logits.shape[0], dtype=torch.float32),
                torch.zeros(neg_logits.shape[0], dtype=torch.float32),
            ]
        )
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()

        encoder.eval()
        with torch.no_grad():
            eval_embeddings = encoder(x, undirected_train_edge_index)
            _labels, _probabilities, auc, ap = evaluate(eval_embeddings)
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(float(loss.item()), 6),
                "validation_auc": round(auc, 6),
                "validation_average_precision": round(ap, 6),
                "backend": "pyg",
            }
        )

    encoder.eval()
    with torch.no_grad():
        final_embeddings = encoder(x, undirected_train_edge_index)
        labels, probabilities, auc, ap = evaluate(final_embeddings)

    edge_batch = torch.cat([test_pos_edge, test_neg_edge], dim=1)
    predictions = (pd.Series(probabilities) >= 0.5).astype(int).tolist()
    edge_pairs = [(nodes[int(edge_batch[0, index])], nodes[int(edge_batch[1, index])]) for index in range(edge_batch.shape[1])]
    prediction_frame = pd.DataFrame(
        {
            "source": [left for left, _ in edge_pairs],
            "target": [right for _, right in edge_pairs],
            "label": labels,
            "score": probabilities,
            "prediction": predictions,
            "backend": "pyg",
        }
    )

    metrics = {
        "task_type": "graph_learning",
        "model_backend": "pyg",
        "model_name": "gae_gcn_link_prediction",
        "fallback_used": False,
        "candidate_count": int(len(prediction_frame)),
        "auc": round(float(auc), 4),
        "average_precision": round(float(ap), 4),
        "torch_geometric_available": True,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
    }
    split_manifest = {
        "task_type": "graph_learning",
        "backend": "pyg",
        "train_positive_edges": len(train_positive),
        "train_negative_edges": len(train_negative),
        "test_positive_edges": len(test_positive),
        "test_negative_edges": len(test_negative),
    }
    return prediction_frame, metrics, pd.DataFrame(history_rows), split_manifest


def run_graph_learning_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_graph_data(package_dir)
    graph, source_column, target_column, weight_column = build_graph_from_frame(frame)
    estimator = str(config.get("modeling", {}).get("runtime_estimator") or config.get("modeling", {}).get("estimator") or "link_prediction")

    if _torch_geometric_available():
        predictions, metrics, train_history, split_manifest = _run_pyg_link_prediction(graph)
    else:
        predictions, metrics, train_history, split_manifest = _run_fallback_link_prediction(graph)

    metrics.update(
        {
            "variant": "link_prediction"
            if estimator not in {"node_classification_scaffold", "graph_classification_scaffold"}
            else estimator.replace("_scaffold", ""),
            "source_column": source_column,
            "target_column": target_column,
            "weight_column": weight_column,
        }
    )

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    predictions.to_csv(
        artifacts_dir / "link_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    train_history.to_csv(
        artifacts_dir / "train_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_json(artifacts_dir / "graph_metrics.json", metrics)
    write_json(artifacts_dir / "split_manifest.json", split_manifest)
    write_markdown(
        reports_dir / "graph_learning_report.md",
        [
            "# Graph Learning Report",
            "",
            f"- Backend: {metrics['model_backend']}",
            f"- Model: {metrics['model_name']}",
            f"- Candidate links: {metrics['candidate_count']}",
            f"- AUC: {metrics['auc']}",
            f"- Average precision: {metrics['average_precision']}",
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/link_predictions.csv",
            "artifacts/train_history.csv",
            "artifacts/graph_metrics.json",
            "artifacts/split_manifest.json",
        ],
        "report_files": ["reports/graph_learning_report.md", "reports/route_summary.md"],
    }
