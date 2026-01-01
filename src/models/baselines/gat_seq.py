"""GAT + Time2Vec + LSTM baseline model for trajectory classification.

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Static Graph Encoding (Hierarchy Only):
        Node Embeddings: nn.Embedding(num_nodes, node_embed_dim)  [all levels]
          ↓
        GAT Layers: num_gnn_layers × GATConv on tree structure
          - Edges: Only parent-child edges (item ↔ category ↔ domain)
          - NO same-level edges (no item-item, category-category, domain-domain)
          - Multi-head attention with concatenation (intermediate) / averaging (final)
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

Edge Structure:
    Pure tree structure using only hierarchy relationships:
    - Item ↔ Category (from hierarchy field)
    - Category ↔ Domain (from hierarchy field)
    - NO same-level edges

Key Design Choices:
    - Graph structure: Hierarchy-only graph (pure tree, no same-level edges)
    - GAT: Multi-head attention with concatenation for message passing
    - Sequence pooling: LSTM by default (use_lstm=True), or mean pooling
    - Time encoding: Optional Time2Vec (set time_embed_dim=0 to disable)

Hyperparameters:
    - node_embed_dim: 32 (initial node embedding dimension)
    - hidden_dim: 64 (GAT and LSTM hidden dimension)
    - time_embed_dim: 16 (Time2Vec dimension, 0 to disable)
    - num_gnn_layers: 2 (number of GAT message passing layers)
    - num_heads: 4 (number of GAT attention heads)
    - use_lstm: True (sequence encoder type)
    - lstm_layers: 1 (number of LSTM layers)
    - dropout: 0.1 (dropout rate)

==============================================================================
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from ..modules.graph.layers import GATLayer
from ..modules.graph.utils import build_hierarchy_only_graph
from ..modules.time import Time2Vec
from ..modules.encoders import LSTMEncoder
from ..modules.classifiers import create_classifier
from src.data.structures import HierarchicalGraph


class GATSeqBaseline(nn.Module):
    """GAT on hierarchical tree + Time2Vec + LSTM baseline.

    Architecture:
        1. GAT layers on hierarchy-only graph (no same-level edges)
        2. Look up node embeddings for trajectory items
        3. Time2Vec on deltas
        4. LSTM sequence encoding
        5. MLP classifier

    Args:
        substrate: HierarchicalGraph for building the static graph
        node_embed_dim: Initial node embedding dimension
        hidden_dim: GAT and LSTM hidden dimension
        time_embed_dim: Time2Vec embedding dimension (0 to disable)
        num_classes: Number of output classes
        num_gnn_layers: Number of GAT layers
        num_heads: Number of GAT attention heads
        use_lstm: Whether to use LSTM for sequence encoding (False = mean pooling)
        lstm_layers: Number of LSTM layers
        dropout: Dropout rate
        classifier_type: Type of classifier ('linear' or 'mlp')
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        node_embed_dim: int = 32,
        hidden_dim: int = 64,
        time_embed_dim: int = 16,
        num_classes: int = 4,
        num_gnn_layers: int = 2,
        num_heads: int = 4,
        use_lstm: bool = True,
        lstm_layers: int = 1,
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

        # Build hierarchy-only graph structure (no same-level edges)
        edge_index = build_hierarchy_only_graph(substrate)
        self.register_buffer("edge_index", edge_index)

        # Initial node embeddings (learnable)
        self.node_embedding = nn.Embedding(self.num_nodes, node_embed_dim)

        # GAT layers
        # Concatenate heads on intermediate layers, average on last layer
        self.gnn_layers = nn.ModuleList()
        for i in range(num_gnn_layers):
            is_last = (i == num_gnn_layers - 1)

            # Input dimension
            if i == 0:
                in_dim = node_embed_dim
            else:
                # After GAT with concat, output is hidden_dim (from num_heads * out_per_head)
                in_dim = hidden_dim

            # Output dimension and concatenation strategy
            if is_last:
                # Last layer: average heads → hidden_dim
                out_dim = hidden_dim
                concat = False
            else:
                # Intermediate layers: concat heads → hidden_dim
                # Each head outputs hidden_dim // num_heads
                out_dim = hidden_dim // num_heads
                concat = True

            self.gnn_layers.append(
                GATLayer(
                    in_dim,
                    out_dim,
                    heads=num_heads,
                    concat=concat,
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
                num_layers=lstm_layers,
                dropout=dropout if lstm_layers > 1 else 0.0,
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
        """Encode the static graph using GAT layers.

        Returns:
            Node embeddings [num_nodes, hidden_dim]
        """
        # Get initial embeddings
        x = self.node_embedding.weight

        # Apply GAT layers
        for layer in self.gnn_layers:
            x = layer(x, self.edge_index)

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
        """Get the current node embeddings from GAT.

        Returns:
            Node embeddings [num_nodes, hidden_dim]
        """
        return self.encode_graph()

    @classmethod
    def from_config(cls, config: Dict, substrate: HierarchicalGraph) -> "GATSeqBaseline":
        """Create model from configuration dictionary.

        Args:
            config: Dictionary with model hyperparameters
            substrate: HierarchicalGraph instance

        Returns:
            GATSeqBaseline model instance
        """
        return cls(
            substrate=substrate,
            node_embed_dim=config.get("node_embed_dim", 32),
            hidden_dim=config.get("hidden_dim", 64),
            time_embed_dim=config.get("time_embed_dim", 16),
            num_classes=config.get("num_classes", 4),
            num_gnn_layers=config.get("num_gnn_layers", 2),
            num_heads=config.get("num_heads", 4),
            use_lstm=config.get("use_lstm", True),
            lstm_layers=config.get("lstm_layers", 1),
            dropout=config.get("dropout", 0.1),
            classifier_type=config.get("classifier_type", "mlp"),
        )
