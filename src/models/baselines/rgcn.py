"""RGCN baseline model for trajectory classification.

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Static Graph Encoding:
        Node Embeddings: nn.Embedding(num_nodes, node_embed_dim)  [all levels]
          ↓
        RGCN Layers: num_gnn_layers × RGCNConv with typed edges
          - Edge types: 8 relation types (see below)
          - Activation: ReLU (except last layer)
          ↓
        Graph Node Embeddings: [num_nodes, hidden_dim]

    Trajectory Encoding:
        Look up node embeddings for trajectory items
          ↓
        Time Encoding: Time2Vec(time_embed_dim) on deltas (optional)
          ↓
        Concatenate: [node_embed; time_embed]
          ↓
        Sequence Encoder: LSTM (default) or Mean Pooling
          ↓
        MLP Classifier: Linear → ReLU → Dropout → Linear → logits

Edge Types (8 relations):
    0: item-item (same category)
    1: item-item (same domain, different category)
    2: item → category (belongs_to)
    3: category → item (contains)
    4: category-category (same domain)
    5: category → domain (belongs_to)
    6: domain → category (contains)
    7: domain-domain

Key Design Choices:
    - Graph structure: Full hierarchical graph (items + categories + domains)
    - Edge types: 8 semantic relation types for RGCN
    - Basis decomposition: Optional (num_bases parameter)
    - Sequence pooling: LSTM by default (use_lstm=True), or mean pooling
    - Time encoding: Optional Time2Vec (set time_embed_dim=0 to disable)

Hyperparameters (configure in configs/model/rgcn.yaml):
    - node_embed_dim: 32 (initial node embedding dimension)
    - hidden_dim: 64 (RGCN and LSTM hidden dimension)
    - time_embed_dim: 16 (Time2Vec dimension, 0 to disable)
    - num_gnn_layers: 2 (number of RGCN message passing layers)
    - num_bases: None (basis decomposition, None = full matrices)
    - use_lstm: True (sequence encoder type)
    - dropout: 0.1 (dropout rate)

==============================================================================
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from ..modules.graph.layers import RGCNLayer
from ..modules.graph.utils import build_rgcn_graph
from ..modules.time import Time2Vec
from ..modules.encoders import LSTMEncoder
from ..modules.classifiers import create_classifier
from src.data.structures import HierarchicalGraph


class RGCNBaseline(nn.Module):
    """RGCN baseline for trajectory classification.

    Architecture:
        1. RGCN layers to encode the static hierarchical graph
        2. Look up node embeddings for trajectory items
        3. Optional: Time2Vec for temporal encoding
        4. LSTM or mean pooling over trajectory
        5. MLP classifier

    Args:
        substrate: HierarchicalGraph for building the static graph
        node_embed_dim: Initial node embedding dimension
        hidden_dim: RGCN hidden dimension
        time_embed_dim: Time2Vec embedding dimension (0 to disable)
        num_classes: Number of output classes
        num_gnn_layers: Number of RGCN layers
        num_bases: Number of basis matrices for RGCN (None = no decomposition)
        use_lstm: Whether to use LSTM for sequence encoding (False = mean pooling)
        dropout: Dropout rate
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        node_embed_dim: int = 32,
        hidden_dim: int = 64,
        time_embed_dim: int = 16,
        num_classes: int = 4,
        num_gnn_layers: int = 2,
        num_bases: Optional[int] = None,
        use_lstm: bool = True,
        dropout: float = 0.1,
        classifier_type: str = "mlp",
    ):
        super().__init__()

        self.substrate = substrate
        self.num_nodes = substrate.num_nodes
        self.num_items = substrate.num_items
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.use_lstm = use_lstm

        # Build static graph structure
        _, edge_index, edge_type, num_relations = build_rgcn_graph(substrate)
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_type", edge_type)
        self.num_relations = num_relations

        # Initial node embeddings (learnable)
        self.node_embedding = nn.Embedding(self.num_nodes, node_embed_dim)

        # RGCN layers
        self.gnn_layers = nn.ModuleList()
        for i in range(num_gnn_layers):
            in_dim = node_embed_dim if i == 0 else hidden_dim
            out_dim = hidden_dim
            is_last = i == num_gnn_layers - 1

            self.gnn_layers.append(
                RGCNLayer(
                    in_dim,
                    out_dim,
                    num_relations=num_relations,
                    num_bases=num_bases,
                    dropout=dropout if not is_last else 0.0,
                    activation=not is_last,
                )
            )

        # Time encoding (optional)
        if time_embed_dim > 0:
            self.time_encoding = Time2Vec(time_embed_dim)
        else:
            self.time_encoding = None

        # Sequence encoding
        seq_input_dim = hidden_dim + (time_embed_dim if time_embed_dim > 0 else 0)

        if use_lstm:
            self.seq_encoder = LSTMEncoder(
                input_dim=seq_input_dim,
                hidden_dim=hidden_dim,
                num_layers=2,
                dropout=dropout,
                bidirectional=False,
            )
            classifier_input_dim = hidden_dim
        else:
            self.seq_encoder = None
            classifier_input_dim = seq_input_dim

        # Classification head
        self.classifier = create_classifier(
            input_dim=classifier_input_dim,
            num_classes=num_classes,
            classifier_type=classifier_type,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def encode_graph(self) -> torch.Tensor:
        """Encode the static graph using RGCN layers.

        Returns:
            Node embeddings [num_nodes, hidden_dim]
        """
        # Get initial embeddings
        x = self.node_embedding.weight

        # Apply RGCN layers
        for layer in self.gnn_layers:
            x = layer(x, self.edge_index, self.edge_type)

        return x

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
        batch_size, seq_len = node_ids.shape

        # Encode graph to get node embeddings
        node_embeddings = self.encode_graph()  # [num_nodes, hidden_dim]

        # Look up embeddings for trajectory nodes
        # node_ids are item-level (0 to num_items-1), map to full graph indices
        traj_embeds = node_embeddings[node_ids]  # [B, T, hidden_dim]

        # Add time encoding if available
        if self.time_encoding is not None:
            time_embeds = self.time_encoding(deltas)  # [B, T-1, time_embed_dim]
            # Pad for first position
            time_pad = torch.zeros(
                batch_size, 1, self.time_embed_dim,
                device=deltas.device, dtype=deltas.dtype
            )
            time_embeds = torch.cat([time_pad, time_embeds], dim=1)  # [B, T, time_embed_dim]
            traj_embeds = torch.cat([traj_embeds, time_embeds], dim=-1)

        # Sequence encoding
        if self.use_lstm:
            _, final = self.seq_encoder(traj_embeds, lengths)
        else:
            # Mean pooling over valid positions
            mask = self._create_mask(lengths, seq_len, node_ids.device)
            mask = mask.unsqueeze(-1).float()  # [B, T, 1]
            final = (traj_embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        # Classify
        logits = self.classifier(final)

        return logits

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get trajectory embeddings (before classification head).

        Args:
            batch: Same as forward()

        Returns:
            embeddings: FloatTensor [B, hidden_dim]
        """
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]
        batch_size, seq_len = node_ids.shape

        # Encode graph
        node_embeddings = self.encode_graph()
        traj_embeds = node_embeddings[node_ids]

        # Add time encoding
        if self.time_encoding is not None:
            time_embeds = self.time_encoding(deltas)
            time_pad = torch.zeros(
                batch_size, 1, self.time_embed_dim,
                device=deltas.device, dtype=deltas.dtype
            )
            time_embeds = torch.cat([time_pad, time_embeds], dim=1)
            traj_embeds = torch.cat([traj_embeds, time_embeds], dim=-1)

        # Sequence encoding
        if self.use_lstm:
            _, final = self.seq_encoder(traj_embeds, lengths)
        else:
            mask = self._create_mask(lengths, seq_len, node_ids.device)
            mask = mask.unsqueeze(-1).float()
            final = (traj_embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        return final

    def _create_mask(
        self, lengths: torch.Tensor, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """Create mask for valid positions.

        Args:
            lengths: Sequence lengths [B]
            seq_len: Maximum sequence length
            device: Device for the mask

        Returns:
            mask: Boolean tensor [B, T] where True = valid position
        """
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        lengths = lengths.unsqueeze(1)
        return positions < lengths

    def get_node_embeddings(self) -> torch.Tensor:
        """Get the current node embeddings from RGCN.

        Returns:
            Node embeddings [num_nodes, hidden_dim]
        """
        return self.encode_graph()

    @classmethod
    def from_config(cls, config: Dict, substrate: HierarchicalGraph) -> "RGCNBaseline":
        """Create model from configuration dictionary.

        Args:
            config: Dictionary with model hyperparameters
            substrate: HierarchicalGraph instance

        Returns:
            RGCNBaseline model instance
        """
        return cls(
            substrate=substrate,
            node_embed_dim=config.get("node_embed_dim", 32),
            hidden_dim=config.get("hidden_dim", 64),
            time_embed_dim=config.get("time_embed_dim", 16),
            num_classes=config.get("num_classes", 4),
            num_gnn_layers=config.get("num_gnn_layers", 2),
            num_bases=config.get("num_bases", None),
            use_lstm=config.get("use_lstm", True),
            dropout=config.get("dropout", 0.1),
            classifier_type=config.get("classifier_type", "mlp"),
        )
