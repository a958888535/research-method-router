from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

from execution.tasks.shared import build_graph_from_frame, load_graph_data, write_json, write_markdown


def run_sna_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    frame = load_graph_data(package_dir)
    graph, source_column, target_column, weight_column = build_graph_from_frame(frame)
    estimator = str(config.get("modeling", {}).get("runtime_estimator") or config.get("modeling", {}).get("estimator") or "centrality_community")

    degree = nx.degree_centrality(graph)
    betweenness = nx.betweenness_centrality(graph, weight="weight")
    closeness = nx.closeness_centrality(graph)
    pagerank = nx.pagerank(graph, weight="weight")
    communities = list(nx.algorithms.community.greedy_modularity_communities(graph, weight="weight"))
    community_lookup = {
        node: index
        for index, community in enumerate(communities, start=1)
        for node in community
    }

    node_metrics = pd.DataFrame(
        [
            {
                "node": node,
                "degree_centrality": round(float(degree.get(node, 0.0)), 4),
                "betweenness": round(float(betweenness.get(node, 0.0)), 4),
                "closeness": round(float(closeness.get(node, 0.0)), 4),
                "pagerank": round(float(pagerank.get(node, 0.0)), 4),
                "community_id": community_lookup.get(node),
            }
            for node in graph.nodes()
        ]
    ).sort_values("degree_centrality", ascending=False)

    community_assignments = pd.DataFrame(
        [{"community_id": index, "node": node} for node, index in community_lookup.items()]
    ).sort_values(["community_id", "node"])

    summary = {
        "task_type": "social_network_analysis",
        "variant": estimator if estimator in {"centrality_community", "centrality", "community", "ego_network"} else "centrality_community",
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "community_count": len(communities),
        "density": round(float(nx.density(graph)), 4) if graph.number_of_nodes() > 1 else 0.0,
        "source_column": source_column,
        "target_column": target_column,
        "weight_column": weight_column,
    }

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    node_metrics.to_csv(artifacts_dir / "node_metrics.csv", index=False, encoding="utf-8-sig")
    community_assignments.to_csv(
        artifacts_dir / "community_assignments.csv", index=False, encoding="utf-8-sig"
    )
    write_json(artifacts_dir / "network_summary.json", summary)
    write_markdown(
        reports_dir / "network_report.md",
        [
            "# Social Network Analysis Report",
            "",
            f"- Nodes: {summary['node_count']}",
            f"- Edges: {summary['edge_count']}",
            f"- Communities: {summary['community_count']}",
            f"- Density: {summary['density']}",
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/node_metrics.csv",
            "artifacts/community_assignments.csv",
            "artifacts/network_summary.json",
        ],
        "report_files": ["reports/network_report.md", "reports/route_summary.md"],
    }
