"""TGN baseline model for trajectory classification.

Temporal Graph Network with memory module for learning temporal patterns.

Reference: "Temporal Graph Networks for Deep Learning on Dynamic Graphs" (2020)
PyG implementation: torch_geometric.nn.models.TGN

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Input: (node_ids [B, T], deltas [B, T-1], lengths [B])
      ↓
    Temporal Memory Module (per trajectory):
        Initialize: memory = zeros(num_unique_nodes, memory_dim)
          ↓
        For each transition (src → dst, Δt):
            Time Encoding: Time2Vec(Δt)
              ↓
            Message: MLP([memory_src; memory_dst; time_enc])
              ↓
            Update: memory_dst = GRUCell(message, memory_dst)
          ↓
        Output: memory of last visited node
      ↓
    Optional Node Features: nn.Embedding(num_nodes, embed_dim)
      ↓
    Combine: Linear([memory; node_feat]) → hidden_dim (if use_node_features)
      ↓
    MLP Classifier: Linear → ReLU → Dropout → Linear → logits

Key Design Choices:
    - Memory: Per-trajectory (reset for each sample), not global
    - Update: GRU-based (captures sequential dynamics)
    - Message function: 2-layer MLP on [src_mem; dst_mem; time]
    - Time encoding: Time2Vec (learnable)
    - Readout: Memory state of last visited node
    - Node features: Optional static embeddings concatenated with memory

Note: This is a simplified TGN adapted for trajectory classification.
The full TGN includes neighbor aggregation which we omit since our
trajectories are sequential paths.

Hyperparameters (configure in configs/model/tgn.yaml):
    - embed_dim: 64 (static node embedding dimension)
    - memory_dim: 64 (temporal memory dimension)
    - hidden_dim: 64 (classifier hidden dimension)
    - time_dim: 16 (Time2Vec encoding dimension)
    - use_node_features: True (whether to use static node embeddings)
    - dropout: 0.1 (dropout rate)

==============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from ..modules.time import Time2Vec
from ..modules.classifiers import create_classifier


class TemporalMemory(nn.Module):
    """Simplified temporal memory module for trajectory encoding.

    Maintains a memory state for each node that gets updated as the
    trajectory progresses, capturing temporal dynamics.

    Args:
        num_nodes: Number of unique nodes
        memory_dim: Memory vector dimension
        time_dim: Time encoding dimension
        message_dim: Message dimension for updates
    """

    def __init__(
        self,
        num_nodes: int,
        memory_dim: int = 64,
        time_dim: int = 16,
        message_dim: int = 64,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.memory_dim = memory_dim

        # Time encoding
        self.time_enc = Time2Vec(time_dim)

        # Message function: combines source memory, destination memory, time
        self.message_fn = nn.Sequential(
            nn.Linear(memory_dim * 2 + time_dim, message_dim),
            nn.ReLU(),
            nn.Linear(message_dim, message_dim),
        )

        # Memory updater (GRU-style)
        self.memory_updater = nn.GRUCell(message_dim, memory_dim)

    def forward(
        self,
        node_ids: torch.Tensor,
        deltas: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Process trajectories and return final memory states.

        Args:
            node_ids: Padded node IDs [B, T]
            deltas: Padded time deltas [B, T-1]
            lengths: Sequence lengths [B]

        Returns:
            Final trajectory representations [B, memory_dim]
        """
        batch_size, _ = node_ids.shape
        device = node_ids.device

        # Initialize memory for each batch (separate memory per trajectory)
        # We maintain memory for visited nodes within each trajectory
        trajectory_reprs = []

        for b in range(batch_size):
            seq_len = lengths[b].item()
            seq = node_ids[b, :seq_len]
            seq_deltas = deltas[b, : seq_len - 1] if seq_len > 1 else None

            # Initialize memory for unique nodes in this trajectory
            unique_nodes = seq.unique()
            num_unique = len(unique_nodes)
            node_to_idx = {n.item(): i for i, n in enumerate(unique_nodes)}

            memory = torch.zeros(num_unique, self.memory_dim, device=device)

            # Process each transition
            if seq_deltas is not None:
                for t in range(seq_len - 1):
                    src_node = seq[t].item()
                    dst_node = seq[t + 1].item()
                    delta = seq_deltas[t]

                    src_idx = node_to_idx[src_node]
                    dst_idx = node_to_idx[dst_node]

                    # Get memories (clone to avoid in-place modification issues)
                    src_mem = memory[src_idx].clone()
                    dst_mem = memory[dst_idx].clone()

                    # Encode time
                    time_enc = self.time_enc(delta.unsqueeze(0)).squeeze(0)

                    # Compute message
                    msg_input = torch.cat([src_mem, dst_mem, time_enc], dim=-1)
                    message = self.message_fn(msg_input.unsqueeze(0)).squeeze(0)

                    # Update destination memory
                    memory[dst_idx] = self.memory_updater(
                        message.unsqueeze(0), dst_mem.unsqueeze(0)
                    ).squeeze(0)

            # Final representation: memory of last visited node
            last_node = seq[-1].item()
            last_idx = node_to_idx[last_node]
            traj_repr = memory[last_idx]

            trajectory_reprs.append(traj_repr)

        return torch.stack(trajectory_reprs, dim=0)


class TGN(nn.Module):
    """Temporal Graph Network for trajectory classification.

    Architecture:
        1. Temporal memory module tracks node states over trajectory
        2. Memory is updated at each transition using time-encoded messages
        3. Final memory state is used for classification

    Note: This is a simplified version adapted for trajectory classification.
    The full TGN includes graph attention for neighbor aggregation, which
    we simplify here since our trajectories are sequential.

    Args:
        num_nodes: Number of unique nodes (items)
        embed_dim: Node embedding dimension
        memory_dim: Memory dimension
        hidden_dim: Hidden dimension for classifier
        num_classes: Number of output classes
        time_dim: Time encoding dimension
        use_node_features: Whether to incorporate static node embeddings
        dropout: Dropout rate
    """

    def __init__(
        self,
        num_nodes: int,
        embed_dim: int = 64,
        memory_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 4,
        time_dim: int = 16,
        use_node_features: bool = True,
        dropout: float = 0.1,
        classifier_type: str = "mlp",
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.embed_dim = embed_dim
        self.memory_dim = memory_dim
        self.use_node_features = use_node_features

        # Node embeddings (static features)
        if use_node_features:
            self.node_embedding = nn.Embedding(num_nodes, embed_dim)

        # Temporal memory
        self.temporal_memory = TemporalMemory(
            num_nodes=num_nodes,
            memory_dim=memory_dim,
            time_dim=time_dim,
            message_dim=memory_dim,
        )

        # Combine memory with optional node features
        if use_node_features:
            combine_dim = memory_dim + embed_dim
        else:
            combine_dim = memory_dim

        self.combine = nn.Linear(combine_dim, hidden_dim)

        # Classification head
        self.classifier = create_classifier(
            input_dim=hidden_dim,
            num_classes=num_classes,
            classifier_type=classifier_type,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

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

        # Get trajectory representation from temporal memory
        memory_repr = self.temporal_memory(node_ids, deltas, lengths)

        # Optionally add static node embedding of last node
        if self.use_node_features:
            # Get last node for each trajectory
            last_nodes = torch.stack([
                node_ids[b, lengths[b] - 1] for b in range(node_ids.size(0))
            ])
            node_feats = self.node_embedding(last_nodes)
            combined = torch.cat([memory_repr, node_feats], dim=-1)
        else:
            combined = memory_repr

        # Project
        hidden = F.relu(self.combine(combined))

        # Classify
        logits = self.classifier(hidden)

        return logits

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get trajectory embeddings (before classification head)."""
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]

        memory_repr = self.temporal_memory(node_ids, deltas, lengths)

        if self.use_node_features:
            last_nodes = torch.stack([
                node_ids[b, lengths[b] - 1] for b in range(node_ids.size(0))
            ])
            node_feats = self.node_embedding(last_nodes)
            combined = torch.cat([memory_repr, node_feats], dim=-1)
        else:
            combined = memory_repr

        hidden = F.relu(self.combine(combined))

        return hidden

    @classmethod
    def from_config(cls, config: Dict) -> "TGN":
        """Create model from configuration dictionary."""
        return cls(
            num_nodes=config["num_nodes"],
            embed_dim=config.get("embed_dim", 64),
            memory_dim=config.get("memory_dim", 64),
            hidden_dim=config.get("hidden_dim", 64),
            num_classes=config.get("num_classes", 4),
            time_dim=config.get("time_dim", 16),
            use_node_features=config.get("use_node_features", True),
            dropout=config.get("dropout", 0.1),
            classifier_type=config.get("classifier_type", "mlp"),
        )
