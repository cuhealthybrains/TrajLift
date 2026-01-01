"""TGAT baseline model for trajectory classification.

Temporal Graph Attention Network that incorporates time information
directly into the graph attention mechanism.

Reference: "Inductive Representation Learning on Temporal Graphs" (ICLR 2020)
https://github.com/StatsDLMathsRecomSys/Inductive-representation-learning-on-temporal-graphs

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Input: (node_ids [B, T], deltas [B, T-1], lengths [B])
      ↓
    Build Temporal Session Graphs:
        - Nodes: unique items in each trajectory
        - Edges: consecutive transitions with time attributes
      ↓
    Node Embedding: nn.Embedding(num_nodes, embed_dim)
      ↓
    Temporal Attention Layers: num_layers × TemporalAttentionLayer
        Edge Time Encoding: Bochner time encoding (cos(wt + b))
          ↓
        TransformerConv with edge_attr (time-encoded)
          - Multi-head attention conditioned on edge time
          - Heads averaged (not concatenated)
          ↓
        Activation: ELU + Dropout
      ↓
    Readout (per session):
        Local: h_last (embedding of last visited node)
        Global: soft-attention weighted sum
      ↓
    Combine: Linear([local; global]) → hidden_dim
      ↓
    MLP Classifier: Linear → ReLU → Dropout → Linear → logits

Key Design Choices:
    - Time encoding: Bochner's theorem (cos(wt + b) with learnable w)
        - Different from Time2Vec: uses edge-level time, not node-level
    - GNN layer: TransformerConv with edge_dim for time features
    - Attention: Time-aware (edge attributes influence attention weights)
    - Edges: Bidirectional, same time value for both directions

Hyperparameters (configure in configs/model/tgat.yaml):
    - embed_dim: 64 (node embedding dimension)
    - hidden_dim: 64 (attention layer output dimension)
    - num_layers: 2 (number of temporal attention layers)
    - time_dim: 16 (Bochner time encoding dimension)
    - num_heads: 2 (attention heads per layer)
    - dropout: 0.1 (dropout rate)

==============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from typing import Dict, List, Tuple, Optional
import math

from ..modules.time import Time2Vec
from ..modules.classifiers import create_classifier


class TimeEncoding(nn.Module):
    """Time encoding using Bochner's theorem (from TGAT paper).

    Maps time differences to a fixed-dimensional representation using
    learnable frequency components.

    Args:
        dim: Output dimension
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.w = nn.Linear(1, dim)
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize with different frequencies
        with torch.no_grad():
            self.w.weight.uniform_(0, 1)
            self.w.weight *= 2 * math.pi
            self.w.bias.zero_()

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode time values.

        Args:
            t: Time values [...] or [..., 1]

        Returns:
            Time encoding [..., dim]
        """
        if t.dim() == 1 or (t.dim() > 1 and t.size(-1) != 1):
            t = t.unsqueeze(-1)

        # Compute cos(w * t + b)
        output = torch.cos(self.w(t.float()))
        return output


class TemporalAttentionLayer(nn.Module):
    """Temporal attention layer that incorporates edge time information.

    Uses TransformerConv with time-encoded edge features.

    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        time_dim: Time encoding dimension
        heads: Number of attention heads
        dropout: Dropout rate
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int = 16,
        heads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.time_enc = TimeEncoding(time_dim)

        # Edge feature dimension = time encoding
        self.conv = TransformerConv(
            in_channels,
            out_channels,
            heads=heads,
            concat=False,  # Average heads
            edge_dim=time_dim,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_time: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]
            edge_time: Time values for edges [E]

        Returns:
            Updated node features [N, out_channels]
        """
        # Encode edge times
        edge_attr = self.time_enc(edge_time)  # [E, time_dim]

        # Apply transformer conv with time-encoded edges
        out = self.conv(x, edge_index, edge_attr)

        return out


class TGAT(nn.Module):
    """Temporal Graph Attention Network for trajectory classification.

    Architecture:
        1. Build temporal session graphs from trajectories
        2. Apply temporal attention layers with time-encoded edges
        3. Aggregate node representations for classification

    Args:
        num_nodes: Number of unique nodes (items)
        embed_dim: Node embedding dimension
        hidden_dim: Hidden dimension
        num_classes: Number of output classes
        num_layers: Number of temporal attention layers
        time_dim: Time encoding dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        classifier_type: Classifier type ('linear' or 'mlp')
    """

    def __init__(
        self,
        num_nodes: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 4,
        num_layers: int = 2,
        time_dim: int = 16,
        num_heads: int = 2,
        dropout: float = 0.1,
        classifier_type: str = "mlp",
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # Node embedding
        self.node_embedding = nn.Embedding(num_nodes, embed_dim)

        # Temporal attention layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = embed_dim if i == 0 else hidden_dim
            out_dim = hidden_dim

            self.layers.append(
                TemporalAttentionLayer(
                    in_dim,
                    out_dim,
                    time_dim=time_dim,
                    heads=num_heads,
                    dropout=dropout,
                )
            )

        # Readout attention
        self.attn_linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.attn_linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.attn_linear3 = nn.Linear(hidden_dim, 1, bias=False)

        # Combine local and global
        self.combine = nn.Linear(hidden_dim * 2, hidden_dim)

        # Classification head
        self.classifier = create_classifier(
            input_dim=hidden_dim,
            num_classes=num_classes,
            classifier_type=classifier_type,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.dropout = dropout

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass.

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

        session_repr = self._encode_sessions(node_ids, deltas, lengths)
        logits = self.classifier(session_repr)

        return logits

    def _encode_sessions(
        self,
        node_ids: torch.Tensor,
        deltas: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Encode sessions using temporal attention.

        Args:
            node_ids: Padded node IDs [B, T]
            deltas: Padded time deltas [B, T-1]
            lengths: Sequence lengths [B]

        Returns:
            Session representations [B, hidden_dim]
        """
        batch_size = node_ids.size(0)
        device = node_ids.device

        # Build temporal session graphs
        (
            all_node_ids,
            edge_index,
            edge_time,
            session_node_counts,
            alias_inputs,
        ) = self._build_temporal_graphs(node_ids, deltas, lengths)

        # Get node embeddings
        x = self.node_embedding(all_node_ids)  # [total_nodes, embed_dim]

        # Apply temporal attention layers
        for layer in self.layers:
            if edge_index.size(1) > 0:
                x = layer(x, edge_index, edge_time)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Compute session representations
        session_reprs = []
        node_offset = 0

        for b in range(batch_size):
            num_nodes = session_node_counts[b]
            seq_len = lengths[b].item()

            session_h = x[node_offset : node_offset + num_nodes]
            alias = alias_inputs[b][:seq_len]
            seq_h = session_h[alias]

            # Local: last node
            local_emb = seq_h[-1]

            # Global: attention
            global_emb = self._compute_attention(seq_h, local_emb)

            # Combine
            combined = torch.cat([local_emb, global_emb], dim=-1)
            session_repr = self.combine(combined)
            session_reprs.append(session_repr)

            node_offset += num_nodes

        return torch.stack(session_reprs, dim=0)

    def _compute_attention(
        self, seq_h: torch.Tensor, query: torch.Tensor
    ) -> torch.Tensor:
        """Compute attention-weighted sum."""
        h_transformed = self.attn_linear1(seq_h)
        q_transformed = self.attn_linear2(query)
        combined = torch.tanh(h_transformed + q_transformed.unsqueeze(0))
        scores = self.attn_linear3(combined).squeeze(-1)
        weights = F.softmax(scores, dim=0)
        return (weights.unsqueeze(-1) * seq_h).sum(dim=0)

    def _build_temporal_graphs(
        self,
        node_ids: torch.Tensor,
        deltas: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int], List[torch.Tensor]]:
        """Build temporal session graphs with edge times.

        Args:
            node_ids: Padded node IDs [B, T]
            deltas: Padded time deltas [B, T-1]
            lengths: Sequence lengths [B]

        Returns:
            all_node_ids: Unique node IDs [total_nodes]
            edge_index: Edge indices [2, total_edges]
            edge_time: Edge time values [total_edges]
            session_node_counts: Number of unique nodes per session
            alias_inputs: Mapping from sequence position to unique node index
        """
        batch_size = node_ids.size(0)
        device = node_ids.device

        all_node_ids_list = []
        edge_src_list = []
        edge_dst_list = []
        edge_time_list = []
        session_node_counts = []
        alias_inputs = []

        node_offset = 0

        for b in range(batch_size):
            seq_len = lengths[b].item()
            seq = node_ids[b, :seq_len]
            seq_deltas = deltas[b, : seq_len - 1] if seq_len > 1 else None

            # Get unique nodes
            unique_nodes, inverse_indices = torch.unique(seq, return_inverse=True)
            num_unique = len(unique_nodes)

            all_node_ids_list.append(unique_nodes)
            session_node_counts.append(num_unique)
            alias_inputs.append(inverse_indices)

            # Build edges with time
            if seq_deltas is not None:
                for t in range(seq_len - 1):
                    src = inverse_indices[t].item() + node_offset
                    dst = inverse_indices[t + 1].item() + node_offset
                    time_val = seq_deltas[t].item()

                    # Forward edge
                    edge_src_list.append(src)
                    edge_dst_list.append(dst)
                    edge_time_list.append(time_val)

                    # Backward edge (same time)
                    edge_src_list.append(dst)
                    edge_dst_list.append(src)
                    edge_time_list.append(time_val)

            node_offset += num_unique

        all_node_ids = torch.cat(all_node_ids_list, dim=0)

        if edge_src_list:
            edge_index = torch.tensor(
                [edge_src_list, edge_dst_list], dtype=torch.long, device=device
            )
            edge_time = torch.tensor(edge_time_list, dtype=torch.float32, device=device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_time = torch.zeros(0, dtype=torch.float32, device=device)

        return (
            all_node_ids,
            edge_index,
            edge_time,
            session_node_counts,
            alias_inputs,
        )

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get trajectory embeddings (before classification head)."""
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]
        return self._encode_sessions(node_ids, deltas, lengths)

    @classmethod
    def from_config(cls, config: Dict) -> "TGAT":
        """Create model from configuration dictionary."""
        return cls(
            num_nodes=config["num_nodes"],
            embed_dim=config.get("embed_dim", 64),
            hidden_dim=config.get("hidden_dim", 64),
            num_classes=config.get("num_classes", 4),
            num_layers=config.get("num_layers", 2),
            time_dim=config.get("time_dim", 16),
            num_heads=config.get("num_heads", 2),
            dropout=config.get("dropout", 0.1),
            classifier_type=config.get("classifier_type", "mlp"),
        )
