"""Graph-based PII risk analysis."""

import json
from dataclasses import dataclass
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import networkx as nx

from .utils import EntityHit


@dataclass
class GraphAnalysisResult:
    connected_components: int
    component_sizes: List[int]
    centrality: Dict[str, float]

    def to_json(self) -> Dict[str, Any]:
        return {
            "connected_components": self.connected_components,
            "component_sizes": self.component_sizes,
            "centrality": self.centrality,
        }


class PIIGraphBuilder:
    def __init__(self) -> None:
        self.graph = nx.Graph()

    def build_from_hits(self, hits: List[EntityHit], window: int = 30) -> None:
        for h in hits:
            self.graph.add_node(h.text, pii_type=h.pii_type)
        for i, a in enumerate(hits):
            for j, b in enumerate(hits):
                if i < j and a.row_index == b.row_index and a.source_col == b.source_col:
                    if abs(a.start_char - b.end_char) <= window or abs(b.start_char - a.end_char) <= window:
                        self.graph.add_edge(a.text, b.text)

    def analyze(self) -> GraphAnalysisResult:
        components = list(nx.connected_components(self.graph))
        centrality = nx.degree_centrality(self.graph)
        return GraphAnalysisResult(
            connected_components=len(components),
            component_sizes=[len(c) for c in components],
            centrality=centrality,
        )

    def visualize(self, path: str = "pii_graph.png") -> None:
        plt.figure(figsize=(8, 6))
        pos = nx.spring_layout(self.graph)
        nx.draw(self.graph, pos, with_labels=True, node_color="lightblue", node_size=2000, font_size=8)
        plt.savefig(path)
        plt.close()

    def export_json(self, path: str = "graph.json") -> None:
        result = self.analyze()
        with open(path, "w") as f:
            json.dump(result.to_json(), f, indent=2)
