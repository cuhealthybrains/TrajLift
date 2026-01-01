"""Unified sequence encoder wrapper.

This module provides a unified interface for sequence encoding, supporting:
- Sequence-based encoders (using sequence view from TrajectoryGraph):
  - LSTM
  - Transformer
  - Sum pooling
  - Mean pooling

- Graph-based encoders (using graph view from TrajectoryGraph):
  - Graphormer: Graph transformer with structural encodings
  - GAT: Graph Attention Network with edge features

Pooling modes:
- 'single': Use final hidden state (LSTM) or mean pooling (Transformer)
- 'multi': Concatenate sum, mean, std pooling over all hidden states
  This captures distributional information and implicit counting.

Used by both time-first and level-first fusion modes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Union, TYPE_CHECKING

from ..modules.encoders import LSTMEncoder, TransformerEncoder
from ..modules.time import Time2Vec
from ..modules.graph import (
    CentralityEncoding,
    SpatialEncoding,
    EdgeEncoding,
    GraphormerEncoderLayer,
    compute_shortest_paths_batched,
)

if TYPE_CHECKING:
    from .trajectory_graph import TrajectoryGraph


class GraphormerSeqEncoder(nn.Module):
    """Graphormer-style encoder using graph view from TrajectoryGraph.

    This encoder treats the trajectory as a session graph and applies
    Graphormer's structural encodings (centrality, spatial, edge).

    The output is produced via sum pooling over unique nodes, which captures
    vocabulary diversity (number of unique items visited).

    Args:
        hidden_dim: Hidden dimension
        num_layers: Number of Graphormer encoder layers
        num_heads: Number of attention heads
        ff_dim: Feed-forward dimension
        max_degree: Maximum degree for centrality encoding
        max_distance: Maximum distance for spatial encoding
        time_dim: Time embedding dimension for edge features
        dropout: Dropout rate
        use_sum_pool: If True, use sum pooling; if False, use mean pooling
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        ff_dim: int = 512,
        max_degree: int = 32,
        max_distance: int = 16,
        time_dim: int = 16,
        dropout: float = 0.1,
        use_sum_pool: bool = True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.time_dim = time_dim
        self.use_sum_pool = use_sum_pool

        # Input projection (from node_features which may include time dim)
        # This is handled dynamically in forward based on input dim

        # Structural encodings
        self.centrality_encoding = CentralityEncoding(max_degree, hidden_dim)
        self.spatial_encoding = SpatialEncoding(max_distance, num_heads)

        # Edge encoding for time features
        if time_dim > 0:
            self.time_encoding = Time2Vec(time_dim)
            self.edge_encoding = EdgeEncoding(time_dim, num_heads)
        else:
            self.time_encoding = None
            self.edge_encoding = None

        # Encoder layers
        self.layers = nn.ModuleList([
            GraphormerEncoderLayer(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(hidden_dim)

        # Input projection (will be created lazily)
        self._input_proj = None

    def _get_input_proj(self, input_dim: int, device: torch.device) -> nn.Module:
        """Get or create input projection layer."""
        if self._input_proj is None or self._input_proj.in_features != input_dim:
            self._input_proj = nn.Linear(input_dim, self.hidden_dim).to(device)
        return self._input_proj

    def forward(self, graph: "TrajectoryGraph") -> torch.Tensor:
        """Encode trajectory graph to fixed-size representation.

        Args:
            graph: TrajectoryGraph with graph view populated

        Returns:
            Pooled representation [B, hidden_dim]
        """
        batch_size = graph.batch_size
        device = graph.device

        # Project node features to hidden_dim if needed
        x = graph.node_features  # [B, max_N, D]
        if x.size(-1) != self.hidden_dim:
            input_proj = self._get_input_proj(x.size(-1), device)
            x = input_proj(x)

        # Add centrality encoding
        x = self.centrality_encoding(x, graph.in_degree, graph.out_degree)

        # Compute distances if not precomputed
        if graph.distances is not None:
            distances = graph.distances
        else:
            # Build adjacency and compute distances
            adj = self._build_adjacency(
                graph.edge_index, graph.edge_batch,
                graph.max_nodes, batch_size, device
            )
            distances = compute_shortest_paths_batched(adj, graph.node_mask)

        # Spatial encoding attention bias
        attn_bias = self.spatial_encoding(distances)

        # Add edge encoding if available
        if self.edge_encoding is not None and graph.num_edges > 0:
            edge_emb = self.time_encoding(graph.edge_attr)  # [E, time_dim]
            edge_bias = self.edge_encoding(
                edge_emb, graph.edge_index, graph.max_nodes,
                batch_idx=graph.edge_batch, batch_size=batch_size
            )
            attn_bias = attn_bias + edge_bias

        # Padding mask for attention (True = padding)
        key_padding_mask = ~graph.node_mask  # [B, max_N]

        # Apply encoder layers
        for layer in self.layers:
            x = layer(x, attn_bias, key_padding_mask)

        # Final norm
        x = self.final_norm(x)

        # Pooling over unique nodes
        x_masked = x * graph.node_mask.unsqueeze(-1).float()  # [B, max_N, hidden_dim]

        if self.use_sum_pool:
            # Sum pooling: captures vocabulary diversity
            pooled = x_masked.sum(dim=1)  # [B, hidden_dim]
        else:
            # Mean pooling
            node_count = torch.tensor(
                graph.node_counts, dtype=torch.float, device=device
            ).unsqueeze(-1)  # [B, 1]
            pooled = x_masked.sum(dim=1) / node_count.clamp(min=1)

        return pooled

    def _build_adjacency(
        self,
        edge_index: torch.Tensor,
        edge_batch: torch.Tensor,
        num_nodes: int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build batched adjacency matrix from edge data."""
        adj = torch.zeros(batch_size, num_nodes, num_nodes, dtype=torch.bool, device=device)
        if edge_index.size(1) > 0:
            src, dst = edge_index
            adj[edge_batch, src, dst] = True
        return adj


class GATSeqEncoder(nn.Module):
    """GAT encoder using TransformerConv with edge features.

    This encoder uses PyTorch Geometric's TransformerConv which supports
    edge features natively, making it suitable for encoding time information.

    The output is produced via sum pooling over unique nodes.

    Args:
        hidden_dim: Hidden dimension
        num_layers: Number of GAT layers
        num_heads: Number of attention heads
        time_dim: Time embedding dimension for edge features
        dropout: Dropout rate
        use_sum_pool: If True, use sum pooling; if False, use mean pooling
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        time_dim: int = 16,
        dropout: float = 0.1,
        use_sum_pool: bool = True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.time_dim = time_dim
        self.use_sum_pool = use_sum_pool
        self.num_layers = num_layers
        self.dropout = dropout

        # Time encoding for edges
        if time_dim > 0:
            self.time_encoding = Time2Vec(time_dim)
            edge_dim = time_dim
        else:
            self.time_encoding = None
            edge_dim = None

        # Try to use PyG's TransformerConv if available
        try:
            from torch_geometric.nn import TransformerConv

            self.use_pyg = True
            self.layers = nn.ModuleList()
            self.norms = nn.ModuleList()

            for i in range(num_layers):
                # TransformerConv with edge features
                self.layers.append(
                    TransformerConv(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim // num_heads,
                        heads=num_heads,
                        edge_dim=edge_dim,
                        dropout=dropout,
                        concat=True,  # Concatenate heads
                    )
                )
                self.norms.append(nn.LayerNorm(hidden_dim))

        except ImportError:
            # Fallback to simple attention-based implementation
            self.use_pyg = False
            self.layers = nn.ModuleList([
                _SimpleGATLayer(hidden_dim, num_heads, edge_dim, dropout)
                for _ in range(num_layers)
            ])
            self.norms = nn.ModuleList([
                nn.LayerNorm(hidden_dim) for _ in range(num_layers)
            ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(hidden_dim)

        # Input projection (will be created lazily)
        self._input_proj = None

    def _get_input_proj(self, input_dim: int, device: torch.device) -> nn.Module:
        """Get or create input projection layer."""
        if self._input_proj is None or self._input_proj.in_features != input_dim:
            self._input_proj = nn.Linear(input_dim, self.hidden_dim).to(device)
        return self._input_proj

    def forward(self, graph: "TrajectoryGraph") -> torch.Tensor:
        """Encode trajectory graph to fixed-size representation.

        Args:
            graph: TrajectoryGraph with graph view populated

        Returns:
            Pooled representation [B, hidden_dim]
        """
        batch_size = graph.batch_size
        device = graph.device

        # Project node features to hidden_dim if needed
        x = graph.node_features  # [B, max_N, D]
        if x.size(-1) != self.hidden_dim:
            input_proj = self._get_input_proj(x.size(-1), device)
            x = input_proj(x)

        # Compute edge features
        # Note: When using PyG TransformerConv with edge_dim, edge_attr must ALWAYS be provided
        # even when there are zero edges (requires empty tensor of shape [0, edge_dim])
        if self.time_encoding is not None and graph.num_edges > 0:
            edge_attr = self.time_encoding(graph.edge_attr)  # [E, time_dim]
        elif self.time_dim > 0:
            # Create edge features tensor (may be empty if no edges)
            edge_attr = torch.zeros(graph.num_edges, self.time_dim, device=device)
        else:
            edge_attr = None

        if self.use_pyg:
            # Use PyG TransformerConv
            # Need to convert batched format to PyG format
            x_flat, edge_index_flat, edge_attr_flat, batch_idx = self._to_pyg_format(
                x, graph.edge_index, graph.edge_batch, edge_attr,
                graph.node_mask, graph.node_counts, device
            )

            for layer, norm in zip(self.layers, self.norms):
                x_residual = x_flat
                x_flat = layer(x_flat, edge_index_flat, edge_attr_flat)
                x_flat = F.dropout(x_flat, p=self.dropout, training=self.training)
                x_flat = norm(x_flat + x_residual)

            x_flat = self.final_norm(x_flat)

            # Pool back to batch format
            pooled = self._pool_pyg(x_flat, batch_idx, batch_size, graph.node_counts)

        else:
            # Use simple implementation
            for layer, norm in zip(self.layers, self.norms):
                x_residual = x
                x = layer(x, graph.edge_index, graph.edge_batch, edge_attr, graph.node_mask)
                x = norm(x + x_residual)

            x = self.final_norm(x)

            # Pooling over unique nodes
            x_masked = x * graph.node_mask.unsqueeze(-1).float()

            if self.use_sum_pool:
                pooled = x_masked.sum(dim=1)
            else:
                node_count = torch.tensor(
                    graph.node_counts, dtype=torch.float, device=device
                ).unsqueeze(-1)
                pooled = x_masked.sum(dim=1) / node_count.clamp(min=1)

        return pooled

    def _to_pyg_format(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        node_mask: torch.Tensor,
        node_counts: list,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Convert batched format to PyG format (flattened with batch index)."""
        batch_size, max_N, hidden_dim = x.shape

        # Flatten valid nodes
        valid_nodes = []
        batch_idx = []
        node_offset = [0]  # Cumulative node offset per batch

        for b in range(batch_size):
            n_nodes = node_counts[b]
            valid_nodes.append(x[b, :n_nodes])
            batch_idx.extend([b] * n_nodes)
            node_offset.append(node_offset[-1] + n_nodes)

        x_flat = torch.cat(valid_nodes, dim=0)  # [total_N, hidden_dim]
        batch_idx = torch.tensor(batch_idx, dtype=torch.long, device=device)

        # Adjust edge indices to global indices
        if edge_index.size(1) > 0:
            node_offset_tensor = torch.tensor(node_offset[:-1], dtype=torch.long, device=device)
            src, dst = edge_index
            src_global = src + node_offset_tensor[edge_batch]
            dst_global = dst + node_offset_tensor[edge_batch]
            edge_index_flat = torch.stack([src_global, dst_global], dim=0)
        else:
            edge_index_flat = edge_index

        return x_flat, edge_index_flat, edge_attr, batch_idx

    def _pool_pyg(
        self,
        x_flat: torch.Tensor,
        batch_idx: torch.Tensor,
        batch_size: int,
        node_counts: list,
    ) -> torch.Tensor:
        """Pool PyG format back to batched representation."""
        device = x_flat.device
        hidden_dim = x_flat.size(-1)

        if self.use_sum_pool:
            # Use scatter_add for efficient sum pooling
            pooled = torch.zeros(batch_size, hidden_dim, device=device)
            pooled.scatter_add_(0, batch_idx.unsqueeze(-1).expand(-1, hidden_dim), x_flat)
        else:
            # Mean pooling
            pooled = torch.zeros(batch_size, hidden_dim, device=device)
            pooled.scatter_add_(0, batch_idx.unsqueeze(-1).expand(-1, hidden_dim), x_flat)
            node_count = torch.tensor(node_counts, dtype=torch.float, device=device).unsqueeze(-1)
            pooled = pooled / node_count.clamp(min=1)

        return pooled


class _SimpleGATLayer(nn.Module):
    """Simple GAT layer fallback when PyG is not available."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        edge_dim: Optional[int],
        dropout: float,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.edge_dim = edge_dim

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        if edge_dim is not None:
            self.edge_proj = nn.Linear(edge_dim, num_heads)
        else:
            self.edge_proj = None

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_batch: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with batched processing."""
        B, N, _ = x.shape
        device = x.device

        # Project to Q, K, V
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim)

        # Compute attention scores
        q = q.permute(0, 2, 1, 3)  # [B, H, N, D]
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, H, N, N]

        # Add edge bias if available
        if self.edge_proj is not None and edge_attr is not None and edge_index.size(1) > 0:
            edge_bias = torch.zeros(B, self.num_heads, N, N, device=device)
            edge_score = self.edge_proj(edge_attr)  # [E, num_heads]
            src, dst = edge_index
            edge_bias[edge_batch, :, src, dst] = edge_score
            attn = attn + edge_bias

        # Mask invalid nodes
        invalid_mask = ~node_mask  # [B, N]
        attn = attn.masked_fill(invalid_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = attn.masked_fill(invalid_mask.unsqueeze(1).unsqueeze(-1), float("-inf"))

        # Softmax and apply
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Ensure NaN values from softmax are handled
        attn = attn.masked_fill(torch.isnan(attn), 0.0)

        out = torch.matmul(attn, v)  # [B, H, N, D]
        out = out.permute(0, 2, 1, 3).contiguous().view(B, N, self.hidden_dim)

        return self.out_proj(out)


class SeqEncoderWrapper(nn.Module):
    """Unified sequence encoding interface.

    Wraps different sequence encoder types with a common API. Supports both
    sequence-based encoders (LSTM, Transformer, pooling) and graph-based
    encoders (Graphormer, GAT).

    For sequence-based encoders, uses the sequence view from TrajectoryGraph.
    For graph-based encoders, uses the graph view from TrajectoryGraph.

    Args:
        input_dim: Input feature dimension (for sequence-based encoders)
        hidden_dim: Output hidden dimension
        encoder_type: Type of encoder:
            - Sequence-based: 'lstm', 'transformer', 'sum_pool', 'mean_pool'
            - Graph-based: 'graphormer', 'gat'
        num_layers: Number of layers
        num_heads: Number of attention heads (for transformer/graphormer/gat)
        dropout: Dropout rate
        pooling_mode: 'single' (default) or 'multi' (concat sum/mean/std)
        max_degree: Maximum degree for graphormer centrality encoding
        max_distance: Maximum distance for graphormer spatial encoding
        time_dim: Time embedding dimension for graph-based encoders
        set_pooling: Set pooling strategy for sequence-based encoders:
            - 'none': No set pooling (default, backward compatible)
            - 'add': Add set representation to sequence representation
            - 'concat': Concatenate and project back to hidden_dim
            - 'gate': Learned gating between sequence and set representations
    """

    # Sequence-based encoder types
    SEQUENCE_ENCODERS = {"lstm", "transformer", "sum_pool", "mean_pool"}

    # Graph-based encoder types
    GRAPH_ENCODERS = {"graphormer", "gat"}

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        encoder_type: str = "lstm",
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        pooling_mode: str = "single",
        # Graph-based encoder params
        max_degree: int = 32,
        max_distance: int = 16,
        time_dim: int = 16,
        ff_dim: Optional[int] = None,
        # Optional final normalization for simple pooling
        use_final_norm: bool = False,
        # Set pooling for vocabulary diversity
        set_pooling: str = "none",
        # Transformer pooling strategy
        transformer_pool: str = "mean",
        # Spectral accumulation fusion
        spectral_accumulation: str = "none",
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.encoder_type = encoder_type.lower()
        self.pooling_mode = pooling_mode.lower()
        self.use_final_norm = use_final_norm
        self.set_pooling = set_pooling.lower()
        self.transformer_pool = transformer_pool.lower()
        self.spectral_accumulation = spectral_accumulation.lower()

        if ff_dim is None:
            ff_dim = hidden_dim * 4

        # Create appropriate encoder
        if self.encoder_type == "lstm":
            self.encoder = LSTMEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=False,
            )
            self.proj = None
            self._is_graph_encoder = False

        elif self.encoder_type == "transformer":
            self.encoder = TransformerEncoder(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                dropout=dropout,
                pooling=transformer_pool,
            )
            self.proj = None
            self._is_graph_encoder = False

        elif self.encoder_type in ("sum_pool", "mean_pool"):
            self.encoder = None
            if input_dim != hidden_dim:
                self.proj = nn.Linear(input_dim, hidden_dim)
            else:
                self.proj = None
            self._is_graph_encoder = False

        elif self.encoder_type == "graphormer":
            self.encoder = GraphormerSeqEncoder(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                ff_dim=ff_dim,
                max_degree=max_degree,
                max_distance=max_distance,
                time_dim=time_dim,
                dropout=dropout,
                use_sum_pool=True,  # Sum pooling for vocabulary diversity
            )
            self.proj = None
            self._is_graph_encoder = True

        elif self.encoder_type == "gat":
            self.encoder = GATSeqEncoder(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                time_dim=time_dim,
                dropout=dropout,
                use_sum_pool=True,
            )
            self.proj = None
            self._is_graph_encoder = True

        else:
            raise ValueError(
                f"Unknown encoder type: {encoder_type}. "
                f"Available: {self.SEQUENCE_ENCODERS | self.GRAPH_ENCODERS}"
            )

        # Optional final norm for simple pooling (sum_pool/mean_pool)
        # Note: LSTM, Transformer, Graphormer, GAT already have their own normalization
        if use_final_norm and self.encoder_type in ("sum_pool", "mean_pool"):
            self.final_norm = nn.LayerNorm(hidden_dim)
        else:
            self.final_norm = None

        # Set pooling components (only for sequence-based encoders)
        # Set pooling captures vocabulary diversity by summing over unique nodes
        if self.set_pooling != "none" and not self._is_graph_encoder:
            # node_features from TrajectoryGraph has dimension hidden_dim
            # (from substrate encoder output)
            self.set_proj = nn.Linear(hidden_dim, hidden_dim)

            if self.set_pooling == "concat":
                self.set_combine = nn.Linear(hidden_dim * 2, hidden_dim)
            elif self.set_pooling == "gate":
                self.set_gate = nn.Linear(hidden_dim * 2, hidden_dim)
            # "add" mode doesn't need extra parameters
        else:
            self.set_proj = None
            self.set_combine = None
            self.set_gate = None

        # Spectral accumulation fusion components
        # Combines dynamic seq_repr with static coverage from spectral accumulation
        if self.spectral_accumulation != "none":
            if self.spectral_accumulation == "concat":
                self.accum_combine = nn.Linear(hidden_dim * 2, hidden_dim)
            elif self.spectral_accumulation == "gate":
                self.accum_gate = nn.Linear(hidden_dim * 2, hidden_dim)
            # "add" mode doesn't need extra parameters
        else:
            self.accum_combine = None
            self.accum_gate = None

        # Multi-pooling mode: output is 3x hidden_dim (sum, mean, std)
        # Only applicable to sequence-based encoders
        if self.pooling_mode == "multi" and not self._is_graph_encoder:
            self._output_dim = hidden_dim * 3
        else:
            self._output_dim = hidden_dim

    @property
    def output_dim(self) -> int:
        """Output feature dimension."""
        return self._output_dim

    @property
    def is_graph_encoder(self) -> bool:
        """Whether this is a graph-based encoder."""
        return self._is_graph_encoder

    def _compute_set_repr(self, graph: "TrajectoryGraph") -> torch.Tensor:
        """Compute set representation by sum pooling over unique node features.

        Args:
            graph: TrajectoryGraph with node_features and node_mask

        Returns:
            set_repr: [B, hidden_dim] sum pooled over unique nodes
        """
        # graph.node_features: [B, max_N, D] from substrate encoder
        # graph.node_mask: [B, max_N] valid node mask (True = valid)
        feat = self.set_proj(graph.node_features)  # [B, max_N, hidden_dim]
        mask = graph.node_mask.unsqueeze(-1).float()  # [B, max_N, 1]
        set_repr = (feat * mask).sum(dim=1)  # [B, hidden_dim]
        return set_repr

    def _combine_with_set(
        self,
        seq_repr: torch.Tensor,
        set_repr: torch.Tensor,
    ) -> torch.Tensor:
        """Combine sequence and set representations.

        Args:
            seq_repr: [B, hidden_dim] from sequence encoder
            set_repr: [B, hidden_dim] from set pooling

        Returns:
            combined: [B, hidden_dim]
        """
        if self.set_pooling == "add":
            return seq_repr + set_repr
        elif self.set_pooling == "concat":
            combined = torch.cat([seq_repr, set_repr], dim=-1)
            return self.set_combine(combined)
        elif self.set_pooling == "gate":
            combined = torch.cat([seq_repr, set_repr], dim=-1)
            gate = torch.sigmoid(self.set_gate(combined))
            return gate * seq_repr + (1 - gate) * set_repr
        else:
            return seq_repr

    def _combine_with_static(
        self,
        seq_repr: torch.Tensor,
        static_repr: torch.Tensor,
    ) -> torch.Tensor:
        """Combine dynamic sequence repr with static spectral accumulation.

        Args:
            seq_repr: [B, hidden_dim] from sequence encoder (dynamic)
            static_repr: [B, hidden_dim] from spectral accumulation (static coverage)

        Returns:
            combined: [B, hidden_dim]
        """
        if self.spectral_accumulation == "add":
            return seq_repr + static_repr
        elif self.spectral_accumulation == "concat":
            combined = torch.cat([seq_repr, static_repr], dim=-1)
            return self.accum_combine(combined)
        elif self.spectral_accumulation == "gate":
            combined = torch.cat([seq_repr, static_repr], dim=-1)
            gate = torch.sigmoid(self.accum_gate(combined))
            return gate * seq_repr + (1 - gate) * static_repr
        else:
            return seq_repr

    def forward(
        self,
        input_data: Union[torch.Tensor, "TrajectoryGraph"],
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode sequence/graph to pooled representation.

        For backward compatibility, accepts either:
        1. (seq_emb, lengths) - sequence view directly
        2. TrajectoryGraph - unified input format

        Args:
            input_data: Either sequence embeddings [B, T, input_dim] or TrajectoryGraph
            lengths: Sequence lengths [B] (required if input_data is tensor)

        Returns:
            pooled: Pooled representation [B, hidden_dim] or [B, 3*hidden_dim]
        """
        # Import here to avoid circular import
        from .trajectory_graph import TrajectoryGraph

        if isinstance(input_data, TrajectoryGraph):
            graph = input_data
            if self._is_graph_encoder:
                # Use graph view (graph encoders already do sum pooling over unique nodes)
                seq_repr = self.encoder(graph)
            else:
                # Use sequence view
                seq_repr = self._encode_sequence(graph.position_emb, graph.lengths)

                # Apply set pooling if enabled
                if self.set_pooling != "none" and self.set_proj is not None:
                    set_repr = self._compute_set_repr(graph)
                    seq_repr = self._combine_with_set(seq_repr, set_repr)

            # Apply spectral accumulation fusion if enabled and static_repr is available
            if (self.spectral_accumulation != "none" and
                graph.static_repr is not None):
                seq_repr = self._combine_with_static(seq_repr, graph.static_repr)

            return seq_repr
        else:
            # Legacy interface: (seq_emb, lengths)
            seq_emb = input_data
            if lengths is None:
                raise ValueError("lengths required when input is tensor")
            return self._encode_sequence(seq_emb, lengths)

    def _encode_sequence(
        self,
        seq_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Encode using sequence view."""
        if self.encoder is not None:
            # LSTM or Transformer
            output, final = self.encoder(seq_emb, lengths)

            if self.pooling_mode == "multi":
                return self._multi_pool(output, lengths)
            else:
                return final
        else:
            # Simple pooling
            if self.pooling_mode == "multi":
                if self.proj is not None:
                    seq_emb = self.proj(seq_emb)
                return self._multi_pool(seq_emb, lengths)
            elif self.encoder_type == "sum_pool":
                pooled = self._sum_pool(seq_emb, lengths)
            else:  # mean_pool
                pooled = self._mean_pool(seq_emb, lengths)

            if self.proj is not None:
                pooled = self.proj(pooled)

            # Apply final norm if enabled (for sum_pool/mean_pool)
            if self.final_norm is not None:
                pooled = self.final_norm(pooled)

            return pooled

    def _multi_pool(
        self,
        seq_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-pooling: concatenate sum, mean, and std pooling."""
        sum_feat = self._sum_pool(seq_emb, lengths)
        mean_feat = self._mean_pool(seq_emb, lengths)
        std_feat = self._std_pool(seq_emb, lengths)
        return torch.cat([sum_feat, mean_feat, std_feat], dim=-1)

    def _sum_pool(
        self,
        seq_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Sum pooling over valid positions."""
        batch_size, seq_len, dim = seq_emb.shape
        mask = self._create_mask(lengths, seq_len, seq_emb.device)
        mask = mask.unsqueeze(-1).float()
        return (seq_emb * mask).sum(dim=1)

    def _mean_pool(
        self,
        seq_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Mean pooling over valid positions."""
        batch_size, seq_len, dim = seq_emb.shape
        mask = self._create_mask(lengths, seq_len, seq_emb.device)
        mask = mask.unsqueeze(-1).float()
        sum_emb = (seq_emb * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1)
        return sum_emb / count

    def _std_pool(
        self,
        seq_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Standard deviation pooling over valid positions."""
        batch_size, seq_len, dim = seq_emb.shape
        mask = self._create_mask(lengths, seq_len, seq_emb.device)
        mask = mask.unsqueeze(-1).float()

        sum_emb = (seq_emb * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1)
        mean_emb = sum_emb / count

        diff = seq_emb - mean_emb.unsqueeze(1)
        sq_diff = diff ** 2
        var_emb = (sq_diff * mask).sum(dim=1) / count.clamp(min=1)
        std_emb = torch.sqrt(var_emb + 1e-8)

        return std_emb

    def _create_mask(
        self,
        lengths: torch.Tensor,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Create mask for valid positions."""
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        lengths_expanded = lengths.unsqueeze(1)
        return positions < lengths_expanded


def create_seq_encoder(
    input_dim: int,
    hidden_dim: int,
    encoder_type: str = "lstm",
    num_layers: int = 2,
    num_heads: int = 4,
    dropout: float = 0.1,
    pooling_mode: str = "single",
    max_degree: int = 32,
    max_distance: int = 16,
    time_dim: int = 16,
    ff_dim: Optional[int] = None,
    use_final_norm: bool = False,
    set_pooling: str = "none",
    transformer_pool: str = "mean",
    spectral_accumulation: str = "none",
) -> SeqEncoderWrapper:
    """Factory function to create sequence encoder.

    Args:
        input_dim: Input feature dimension
        hidden_dim: Output hidden dimension
        encoder_type: Type of encoder
        num_layers: Number of layers
        num_heads: Number of attention heads
        dropout: Dropout rate
        pooling_mode: 'single' (default) or 'multi'
        max_degree: Maximum degree for graphormer
        max_distance: Maximum distance for graphormer
        time_dim: Time embedding dimension for graph-based encoders
        ff_dim: Feed-forward dimension for graphormer
        use_final_norm: If True, apply LayerNorm after pooling (only for sum_pool/mean_pool)
        set_pooling: Set pooling strategy ('none', 'add', 'concat', 'gate')
        transformer_pool: Pooling strategy for transformer ('mean', 'sum', or 'cls')
        spectral_accumulation: Spectral accumulation fusion strategy
            ('none', 'add', 'concat', 'gate')

    Returns:
        SeqEncoderWrapper instance
    """
    return SeqEncoderWrapper(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        encoder_type=encoder_type,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        pooling_mode=pooling_mode,
        max_degree=max_degree,
        max_distance=max_distance,
        time_dim=time_dim,
        ff_dim=ff_dim,
        use_final_norm=use_final_norm,
        set_pooling=set_pooling,
        transformer_pool=transformer_pool,
        spectral_accumulation=spectral_accumulation,
    )
