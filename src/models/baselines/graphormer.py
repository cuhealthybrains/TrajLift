"""Graphormer baseline model for trajectory classification.

A simplified implementation of Graphormer based on the paper:
"Do Transformers Really Perform Bad for Graph Representation?" (NeurIPS 2021)

Reference:
- Paper: https://arxiv.org/abs/2106.05234
- graphormer-pyg: https://github.com/leffff/graphormer-pyg

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Input: (node_ids [B, T], deltas [B, T-1], lengths [B])
      ↓
    Build Session Graph:
        - Nodes: unique items in trajectory
        - Edges: consecutive transitions
      ↓
    Node Embedding: nn.Embedding(num_nodes, hidden_dim)
      ↓
    Centrality Encoding: Learnable embeddings for in-degree and out-degree
      ↓
    Spatial Encoding: Learnable bias based on shortest path distances
      ↓
    Graphormer Encoder Layers: Multi-head attention with structural bias
      ↓
    Graph Readout: Mean pooling over nodes
      ↓
    MLP Classifier: Linear → ReLU → Dropout → Linear → logits

Key Components:
    1. Centrality Encoding: Captures node importance via degree
    2. Spatial Encoding: Encodes graph structure via shortest paths
    3. Edge Encoding: Incorporates edge features (time deltas)

Inductive Bias:
    - D1 (Structure): YES - via spatial encoding and attention bias
    - D2 (Hierarchy): NO - flat graph structure
    - D3 (Time): YES (optional) - via edge encoding with time features

==============================================================================
OPTIMIZATION: Batched Processing
==============================================================================

This implementation uses batched processing with padding for GPU efficiency:
- All session graphs are padded to the same max node count
- Floyd-Warshall is batched across the batch dimension
- Attention layers process all graphs in parallel
- Padding masks ensure correct computation

Expected GPU utilization improvement: 8% → 40-60%

==============================================================================
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple

from ..modules.time import Time2Vec
from ..modules.classifiers import create_classifier
from ..modules.graph import (
    CentralityEncoding,
    SpatialEncoding,
    EdgeEncoding,
    GraphormerEncoderLayer,
    compute_shortest_paths_batched,
)


class Graphormer(nn.Module):
    """Graphormer model for trajectory classification.

    This implementation uses batched processing for GPU efficiency.
    It uses shared structural encoding modules from modules/graph/structural_encoding.py.

    Args:
        num_nodes: Number of unique nodes
        hidden_dim: Hidden dimension
        num_classes: Number of output classes
        num_layers: Number of Graphormer encoder layers
        num_heads: Number of attention heads
        ff_dim: Feed-forward dimension
        max_degree: Maximum degree for centrality encoding
        max_distance: Maximum distance for spatial encoding
        time_embed_dim: Time embedding dimension for edges (0 to disable)
        dropout: Dropout rate
        classifier_type: Classifier type ('linear' or 'mlp')
    """

    def __init__(
        self,
        num_nodes: int,
        hidden_dim: int = 128,
        num_classes: int = 4,
        num_layers: int = 4,
        num_heads: int = 4,
        ff_dim: int = 512,
        max_degree: int = 64,
        max_distance: int = 16,
        time_embed_dim: int = 16,
        dropout: float = 0.1,
        classifier_type: str = "mlp",
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.time_embed_dim = time_embed_dim

        # Node embedding
        self.node_embedding = nn.Embedding(num_nodes, hidden_dim)

        # Structural encodings (shared modules)
        self.centrality_encoding = CentralityEncoding(max_degree, hidden_dim)
        self.spatial_encoding = SpatialEncoding(max_distance, num_heads)

        # Edge encoding (time-based)
        if time_embed_dim > 0:
            self.time_encoding = Time2Vec(time_embed_dim)
            self.edge_encoding = EdgeEncoding(time_embed_dim, num_heads)
        else:
            self.time_encoding = None
            self.edge_encoding = None

        # Encoder layers (shared module)
        self.layers = nn.ModuleList([
            GraphormerEncoderLayer(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(hidden_dim)

        # Classification head
        self.classifier = create_classifier(
            input_dim=hidden_dim,
            num_classes=num_classes,
            classifier_type=classifier_type,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def _build_session_graphs_batched(
        self,
        node_ids: torch.Tensor,
        deltas: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,  # unique_nodes [B, max_N]
        torch.Tensor,  # in_degree [B, max_N]
        torch.Tensor,  # out_degree [B, max_N]
        torch.Tensor,  # distances [B, max_N, max_N]
        torch.Tensor,  # node_mask [B, max_N]
        torch.Tensor,  # edge_index [2, total_E]
        torch.Tensor,  # edge_attr [total_E]
        torch.Tensor,  # edge_batch [total_E]
        List[int],  # node_counts per sample
    ]:
        """Build session graphs for all samples in batch with padding.

        Args:
            node_ids: Padded node IDs [B, T]
            deltas: Padded time deltas [B, T-1]
            lengths: Sequence lengths [B]

        Returns:
            Batched graph data with padding to max_N nodes
        """
        batch_size = node_ids.size(0)
        device = node_ids.device

        # First pass: find max unique nodes
        node_counts = []
        for b in range(batch_size):
            seq = node_ids[b, : lengths[b].item()]
            unique = seq.unique()
            node_counts.append(len(unique))
        max_N = max(node_counts)

        # Initialize batched tensors
        unique_nodes = torch.zeros(batch_size, max_N, dtype=torch.long, device=device)
        in_degree = torch.zeros(batch_size, max_N, dtype=torch.long, device=device)
        out_degree = torch.zeros(batch_size, max_N, dtype=torch.long, device=device)
        node_mask = torch.zeros(batch_size, max_N, dtype=torch.bool, device=device)

        # For batched Floyd-Warshall, we need adjacency matrices
        adj = torch.zeros(batch_size, max_N, max_N, dtype=torch.bool, device=device)

        # Collect edges
        all_edge_src = []
        all_edge_dst = []
        all_edge_time = []
        all_edge_batch = []

        for b in range(batch_size):
            length = lengths[b].item()
            seq = node_ids[b, :length]
            seq_deltas = deltas[b, : length - 1] if length > 1 else None

            # Get unique nodes
            unique, inverse = seq.unique(return_inverse=True)
            num_unique = len(unique)

            # Fill in batched data
            unique_nodes[b, :num_unique] = unique
            node_mask[b, :num_unique] = True

            # Build edges and compute degrees
            for t in range(length - 1):
                src = inverse[t].item()
                dst = inverse[t + 1].item()

                out_degree[b, src] += 1
                in_degree[b, dst] += 1
                adj[b, src, dst] = True

                # Collect edge for edge encoding
                all_edge_src.append(src)
                all_edge_dst.append(dst)
                all_edge_batch.append(b)
                if seq_deltas is not None:
                    all_edge_time.append(seq_deltas[t].item())
                else:
                    all_edge_time.append(0.0)

        # Compute batched shortest paths
        distances = compute_shortest_paths_batched(adj, node_mask)

        # Stack edge tensors
        if all_edge_src:
            edge_index = torch.tensor(
                [all_edge_src, all_edge_dst], dtype=torch.long, device=device
            )
            edge_attr = torch.tensor(all_edge_time, dtype=torch.float, device=device)
            edge_batch = torch.tensor(all_edge_batch, dtype=torch.long, device=device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr = torch.zeros(0, dtype=torch.float, device=device)
            edge_batch = torch.zeros(0, dtype=torch.long, device=device)

        return (
            unique_nodes,
            in_degree,
            out_degree,
            distances,
            node_mask,
            edge_index,
            edge_attr,
            edge_batch,
            node_counts,
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass with batched processing.

        Args:
            batch: Dictionary containing:
                - 'node_ids': LongTensor [B, T] - padded node indices
                - 'deltas': FloatTensor [B, T-1] - padded time deltas
                - 'lengths': LongTensor [B] - actual sequence lengths
                - 'labels': LongTensor [B] - class labels (optional)

        Returns:
            logits: FloatTensor [B, num_classes]
        """
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]
        batch_size = node_ids.size(0)
        device = node_ids.device

        # Build batched session graphs
        (
            unique_nodes,  # [B, max_N]
            in_degree,  # [B, max_N]
            out_degree,  # [B, max_N]
            distances,  # [B, max_N, max_N]
            node_mask,  # [B, max_N]
            edge_index,  # [2, total_E]
            edge_attr,  # [total_E]
            edge_batch,  # [total_E]
            node_counts,
        ) = self._build_session_graphs_batched(node_ids, deltas, lengths)

        max_N = unique_nodes.size(1)

        # Get node embeddings [B, max_N, hidden_dim]
        x = self.node_embedding(unique_nodes)

        # Add centrality encoding
        x = self.centrality_encoding(x, in_degree, out_degree)

        # Compute attention bias from spatial encoding [B, num_heads, max_N, max_N]
        attn_bias = self.spatial_encoding(distances)

        # Add edge encoding if available
        if self.edge_encoding is not None and edge_index.size(1) > 0:
            edge_emb = self.time_encoding(edge_attr)  # [total_E, time_embed_dim]
            edge_bias = self.edge_encoding(
                edge_emb, edge_index, max_N,
                batch_idx=edge_batch, batch_size=batch_size
            )  # [B, num_heads, max_N, max_N]
            attn_bias = attn_bias + edge_bias

        # Padding mask for attention (True = padding)
        key_padding_mask = ~node_mask  # [B, max_N]

        # Apply encoder layers
        for layer in self.layers:
            x = layer(x, attn_bias, key_padding_mask)

        # Final norm
        x = self.final_norm(x)

        # Graph-level pooling (mean over valid nodes)
        # Mask padding nodes
        x_masked = x * node_mask.unsqueeze(-1).float()  # [B, max_N, hidden_dim]
        # Sum and divide by actual node count
        node_count_tensor = torch.tensor(
            node_counts, dtype=torch.float, device=device
        ).unsqueeze(-1)  # [B, 1]
        graph_repr = x_masked.sum(dim=1) / node_count_tensor  # [B, hidden_dim]

        # Classify
        logits = self.classifier(graph_repr)

        return logits

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get graph embeddings (before classification head)."""
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]
        batch_size = node_ids.size(0)
        device = node_ids.device

        # Build batched session graphs
        (
            unique_nodes,
            in_degree,
            out_degree,
            distances,
            node_mask,
            edge_index,
            edge_attr,
            edge_batch,
            node_counts,
        ) = self._build_session_graphs_batched(node_ids, deltas, lengths)

        max_N = unique_nodes.size(1)

        x = self.node_embedding(unique_nodes)
        x = self.centrality_encoding(x, in_degree, out_degree)

        attn_bias = self.spatial_encoding(distances)

        if self.edge_encoding is not None and edge_index.size(1) > 0:
            edge_emb = self.time_encoding(edge_attr)
            edge_bias = self.edge_encoding(
                edge_emb, edge_index, max_N,
                batch_idx=edge_batch, batch_size=batch_size
            )
            attn_bias = attn_bias + edge_bias

        key_padding_mask = ~node_mask

        for layer in self.layers:
            x = layer(x, attn_bias, key_padding_mask)

        x = self.final_norm(x)

        x_masked = x * node_mask.unsqueeze(-1).float()
        node_count_tensor = torch.tensor(
            node_counts, dtype=torch.float, device=device
        ).unsqueeze(-1)
        graph_repr = x_masked.sum(dim=1) / node_count_tensor

        return graph_repr

    @classmethod
    def from_config(cls, config: Dict) -> "Graphormer":
        """Create model from configuration dictionary."""
        return cls(
            num_nodes=config["num_nodes"],
            hidden_dim=config.get("hidden_dim", 128),
            num_classes=config.get("num_classes", 4),
            num_layers=config.get("num_layers", 4),
            num_heads=config.get("num_heads", 4),
            ff_dim=config.get("ff_dim", 512),
            max_degree=config.get("max_degree", 64),
            max_distance=config.get("max_distance", 16),
            time_embed_dim=config.get("time_embed_dim", 16),
            dropout=config.get("dropout", 0.1),
            classifier_type=config.get("classifier_type", "mlp"),
        )
