"""Graph neural network layers and structural encodings."""

from .layers import GCNLayer, GATLayer, GINLayer, RGCNLayer, GraphEncoder
from .utils import build_pyg_graph, build_hetero_graph
from .structural_encoding import (
    CentralityEncoding,
    SpatialEncoding,
    EdgeEncoding,
    GraphormerAttention,
    GraphormerEncoderLayer,
    compute_shortest_paths_batched,
)

__all__ = [
    # GNN layers
    "GCNLayer",
    "GATLayer",
    "GINLayer",
    "RGCNLayer",
    "GraphEncoder",
    # Graph utilities
    "build_pyg_graph",
    "build_hetero_graph",
    # Structural encodings (Graphormer-style)
    "CentralityEncoding",
    "SpatialEncoding",
    "EdgeEncoding",
    "GraphormerAttention",
    "GraphormerEncoderLayer",
    "compute_shortest_paths_batched",
]
