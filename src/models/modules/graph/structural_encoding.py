"""Structural encoding modules for graph transformers.

This module provides reusable structural encoding components used by:
- Graphormer baseline (src/models/baselines/graphormer.py)
- GraphormerSeqEncoder in proposed model

These encodings are based on the Graphormer paper:
"Do Transformers Really Perform Bad for Graph Representation?" (NeurIPS 2021)

Components:
- CentralityEncoding: Encodes node importance via in/out degree
- SpatialEncoding: Encodes graph structure via shortest path distances
- EdgeEncoding: Encodes edge features (e.g., time deltas)
- GraphormerAttention: Multi-head attention with structural bias
- GraphormerEncoderLayer: Full encoder layer with attention + FFN
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CentralityEncoding(nn.Module):
    """Centrality encoding based on node in-degree and out-degree.

    This encoding captures the "importance" of nodes in the graph based on
    their connectivity. Nodes with higher degrees are likely to be more
    central to the graph structure.

    Args:
        max_degree: Maximum degree to encode (clamped for out-of-range)
        hidden_dim: Embedding dimension
    """

    def __init__(self, max_degree: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.max_degree = max_degree
        self.in_degree_encoder = nn.Embedding(max_degree + 1, hidden_dim)
        self.out_degree_encoder = nn.Embedding(max_degree + 1, hidden_dim)

    def forward(
        self, x: torch.Tensor, in_degree: torch.Tensor, out_degree: torch.Tensor
    ) -> torch.Tensor:
        """Add centrality encoding to node features.

        Args:
            x: Node features [B, N, hidden_dim] or [N, hidden_dim]
            in_degree: In-degrees [B, N] or [N]
            out_degree: Out-degrees [B, N] or [N]

        Returns:
            Updated node features, same shape as input
        """
        in_degree = in_degree.clamp(0, self.max_degree)
        out_degree = out_degree.clamp(0, self.max_degree)

        x = x + self.in_degree_encoder(in_degree) + self.out_degree_encoder(out_degree)
        return x


class SpatialEncoding(nn.Module):
    """Spatial encoding based on shortest path distances.

    This encoding captures the relative positions of nodes in the graph
    by learning embeddings for different path distances.

    Args:
        max_distance: Maximum path distance to encode
        num_heads: Number of attention heads
    """

    def __init__(self, max_distance: int = 16, num_heads: int = 4):
        super().__init__()
        self.max_distance = max_distance
        # Learnable bias for each distance and each head
        # +2 for 0 and unreachable
        self.spatial_bias = nn.Embedding(max_distance + 2, num_heads)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Compute spatial encoding bias for attention.

        Args:
            distances: Pairwise shortest path distances [B, N, N] or [N, N]
                       -1 indicates unreachable

        Returns:
            Attention bias [B, num_heads, N, N] or [num_heads, N, N]
        """
        # Clamp distances and handle unreachable (-1 -> max_distance + 1)
        distances = distances.clone()
        distances[distances < 0] = self.max_distance + 1
        distances = distances.clamp(0, self.max_distance + 1)

        # Get spatial bias
        bias = self.spatial_bias(distances)

        # Handle both batched and unbatched input
        if distances.dim() == 3:
            # [B, N, N, num_heads] -> [B, num_heads, N, N]
            bias = bias.permute(0, 3, 1, 2)
        else:
            # [N, N, num_heads] -> [num_heads, N, N]
            bias = bias.permute(2, 0, 1)

        return bias


class EdgeEncoding(nn.Module):
    """Edge encoding using edge features along shortest paths.

    For simplicity, we use edge features directly in attention computation.
    This is useful for incorporating temporal information (time deltas)
    into the attention mechanism.

    Args:
        edge_dim: Edge feature dimension (e.g., time embedding dimension)
        num_heads: Number of attention heads
    """

    def __init__(self, edge_dim: int = 16, num_heads: int = 4):
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim, num_heads)
        self.num_heads = num_heads

    def forward(
        self,
        edge_attr: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
        batch_idx: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute edge encoding bias for attention.

        Args:
            edge_attr: Edge features [E, edge_dim]
            edge_index: Edge indices [2, E]
            num_nodes: Number of nodes per graph (for batched: max_N)
            batch_idx: Batch index for each edge [E] (for batched processing)
            batch_size: Number of graphs in batch (for batched processing)

        Returns:
            Attention bias [num_heads, N, N] or [B, num_heads, N, N]
        """
        device = edge_attr.device

        # Project edge features to heads
        edge_bias = self.edge_proj(edge_attr)  # [E, num_heads]

        if batch_idx is not None and batch_size is not None:
            # Batched processing
            bias = torch.zeros(
                batch_size, self.num_heads, num_nodes, num_nodes, device=device
            )
            src, dst = edge_index
            # Use advanced indexing to fill in edge biases
            bias[batch_idx, :, src, dst] = edge_bias
        else:
            # Single graph processing
            bias = torch.zeros(self.num_heads, num_nodes, num_nodes, device=device)
            src, dst = edge_index
            bias[:, src, dst] = edge_bias.t()

        return bias


class GraphormerAttention(nn.Module):
    """Multi-head attention with structural bias for Graphormer.

    Supports both batched [B, N, D] and unbatched [N, D] input.

    Args:
        hidden_dim: Hidden dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
    """

    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with structural attention bias.

        Args:
            x: Node features [B, N, hidden_dim] or [N, hidden_dim]
            attn_bias: Attention bias [B, num_heads, N, N] or [num_heads, N, N]
            key_padding_mask: Padding mask [B, N] or [N] (True = padding)

        Returns:
            Updated node features, same shape as input
        """
        is_batched = x.dim() == 3

        if is_batched:
            B, N, _ = x.shape

            # Project to Q, K, V
            q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim)
            k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim)
            v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim)

            # [B, N, num_heads, head_dim] -> [B, num_heads, N, head_dim]
            q = q.permute(0, 2, 1, 3)
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)

            # Compute attention scores [B, num_heads, N, N]
            attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

            # Add structural bias
            if attn_bias is not None:
                attn = attn + attn_bias

            # Apply padding mask
            if key_padding_mask is not None:
                # [B, N] -> [B, 1, 1, N]
                mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
                attn = attn.masked_fill(mask, float("-inf"))

            # Softmax and dropout
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)

            # Apply attention to values [B, num_heads, N, head_dim]
            out = torch.matmul(attn, v)
            # [B, num_heads, N, head_dim] -> [B, N, hidden_dim]
            out = out.permute(0, 2, 1, 3).contiguous().view(B, N, self.hidden_dim)

        else:
            # Unbatched processing (original code path)
            N = x.size(0)

            q = self.q_proj(x).view(N, self.num_heads, self.head_dim)
            k = self.k_proj(x).view(N, self.num_heads, self.head_dim)
            v = self.v_proj(x).view(N, self.num_heads, self.head_dim)

            q = q.permute(1, 0, 2)
            k = k.permute(1, 0, 2)
            v = v.permute(1, 0, 2)

            attn = torch.bmm(q, k.transpose(-2, -1)) / self.scale

            if attn_bias is not None:
                attn = attn + attn_bias

            if key_padding_mask is not None:
                mask = key_padding_mask.unsqueeze(0).unsqueeze(1)
                attn = attn.masked_fill(mask, float("-inf"))

            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)

            out = torch.bmm(attn, v)
            out = out.permute(1, 0, 2).contiguous().view(N, self.hidden_dim)

        return self.out_proj(out)


class GraphormerEncoderLayer(nn.Module):
    """Single Graphormer encoder layer.

    Consists of:
    1. Multi-head attention with structural bias
    2. Feed-forward network

    Both with pre-norm and residual connections.

    Args:
        hidden_dim: Hidden dimension
        num_heads: Number of attention heads
        ff_dim: Feed-forward dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.attention = GraphormerAttention(hidden_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [B, N, hidden_dim] or [N, hidden_dim]
            attn_bias: Attention bias [B, num_heads, N, N] or [num_heads, N, N]
            key_padding_mask: Padding mask [B, N] or [N]

        Returns:
            Updated node features, same shape as input
        """
        # Pre-norm attention
        residual = x
        x = self.norm1(x)
        x = self.attention(x, attn_bias, key_padding_mask)
        x = residual + x

        # Pre-norm FFN
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x


def compute_shortest_paths_batched(
    adj: torch.Tensor, node_mask: torch.Tensor
) -> torch.Tensor:
    """Compute all-pairs shortest paths using batched Floyd-Warshall.

    This is a utility function for computing shortest path distances
    which are used by SpatialEncoding.

    Args:
        adj: Adjacency matrix [B, N, N] (True = edge exists)
        node_mask: Valid node mask [B, N]

    Returns:
        distances: Shortest path distances [B, N, N], -1 for unreachable
    """
    B, N, _ = adj.shape
    device = adj.device

    INF = N + 1
    dist = torch.full((B, N, N), INF, dtype=torch.long, device=device)

    # Self-loops have distance 0 (only for valid nodes)
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0).expand(B, -1, -1)
    valid_diag = eye & node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
    dist[valid_diag] = 0

    # Direct edges have distance 1
    dist[adj] = 1

    # Floyd-Warshall (batched)
    for k in range(N):
        dist_via_k = dist[:, :, k:k+1] + dist[:, k:k+1, :]
        dist = torch.minimum(dist, dist_via_k)

    # Mark unreachable as -1
    dist[dist >= INF] = -1

    # Mark padding nodes as unreachable
    invalid_mask = ~node_mask
    dist[invalid_mask.unsqueeze(-1).expand_as(dist)] = -1
    dist[invalid_mask.unsqueeze(-2).expand_as(dist)] = -1

    return dist
