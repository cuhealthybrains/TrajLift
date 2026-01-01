"""LSTM baseline model for trajectory classification.

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Input: (node_ids [B, T], deltas [B, T-1], lengths [B])
      ↓
    Node Embedding: nn.Embedding(num_nodes, node_embed_dim)
      ↓
    Time Encoding: Time2Vec(time_embed_dim) on delta times
      ↓
    Concatenate: [node_embed; time_embed] → [B, T, node_embed_dim + time_embed_dim]
      ↓
    LSTM Encoder: Multi-layer LSTM with pack_padded_sequence
      ↓
    Final Hidden State: Last layer hidden state [B, hidden_dim]
      ↓
    MLP Classifier: Linear → ReLU → Dropout → Linear → logits [B, num_classes]

Key Design Choices:
    - Time encoding: Time2Vec (learnable, 1 linear + k-1 periodic components)
      Set time_embed_dim=0 to disable time encoding (raw version)
    - Sequence pooling: Final hidden state (standard for LSTM)
    - First position: Zero-padded time embedding (no delta for t=0)
    - Activation: ReLU in classifier MLP
    - Variable-length handling: pack_padded_sequence for efficiency

Hyperparameters (configure in configs/model/lstm.yaml):
    - node_embed_dim: 32 (node embedding dimension)
    - time_embed_dim: 16 (Time2Vec output dimension)
    - hidden_dim: 64 (LSTM hidden state dimension)
    - num_layers: 2 (number of LSTM layers)
    - dropout: 0.1 (dropout rate between layers and in classifier)
    - bidirectional: False (unidirectional by default)

==============================================================================
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from ..modules.time import Time2Vec
from ..modules.encoders import LSTMEncoder
from ..modules.classifiers import create_classifier


class LSTMBaseline(nn.Module):
    """LSTM baseline for trajectory classification.

    Architecture:
        1. Node embedding: Embed node IDs
        2. Time encoding: Time2Vec for delta times
        3. Combine node + time features
        4. LSTM encoder for sequence modeling
        5. MLP classifier on final hidden state

    Args:
        num_nodes: Number of unique nodes in the graph
        node_embed_dim: Node embedding dimension
        time_embed_dim: Time2Vec embedding dimension
        hidden_dim: LSTM hidden dimension
        num_classes: Number of output classes
        num_layers: Number of LSTM layers
        dropout: Dropout rate
        bidirectional: Whether to use bidirectional LSTM
    """

    def __init__(
        self,
        num_nodes: int,
        node_embed_dim: int = 32,
        time_embed_dim: int = 16,
        hidden_dim: int = 64,
        num_classes: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        classifier_type: str = "mlp",
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.node_embed_dim = node_embed_dim
        self.time_embed_dim = time_embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Node embedding
        self.node_embedding = nn.Embedding(num_nodes, node_embed_dim)

        # Time encoding (optional - set time_embed_dim=0 to disable)
        if time_embed_dim > 0:
            self.time_encoding = Time2Vec(time_embed_dim)
        else:
            self.time_encoding = None

        # Input dimension to LSTM: node_embed + time_embed
        # For position 0, we don't have delta, so we pad with zeros
        input_dim = node_embed_dim + time_embed_dim

        # LSTM encoder
        self.encoder = LSTMEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )

        # Classification head
        encoder_output_dim = self.encoder.output_dim
        self.classifier = create_classifier(
            input_dim=encoder_output_dim,
            num_classes=num_classes,
            classifier_type=classifier_type,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def _prepare_input(
        self, node_ids: torch.Tensor, deltas: torch.Tensor
    ) -> torch.Tensor:
        """Prepare input features by combining node embeddings and time encodings.

        Args:
            node_ids: Node IDs [B, T]
            deltas: Time deltas [B, T-1]

        Returns:
            Combined features [B, T, node_embed_dim + time_embed_dim]
        """
        batch_size, seq_len = node_ids.shape

        # Get node embeddings: [B, T, node_embed_dim]
        node_embeds = self.node_embedding(node_ids)

        # If no time encoding, return node embeddings only
        if self.time_encoding is None:
            return node_embeds

        # Encode time deltas: [B, T-1, time_embed_dim]
        time_embeds = self.time_encoding(deltas)

        # Pad time embeddings for the first position (no delta for first node)
        # Prepend zeros: [B, 1, time_embed_dim]
        time_pad = torch.zeros(
            batch_size, 1, self.time_embed_dim, device=deltas.device, dtype=deltas.dtype
        )
        time_embeds = torch.cat([time_pad, time_embeds], dim=1)  # [B, T, time_embed_dim]

        # Concatenate node and time features
        combined = torch.cat([node_embeds, time_embeds], dim=-1)

        return combined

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

        # Prepare input features
        x = self._prepare_input(node_ids, deltas)

        # Encode sequence
        _, final = self.encoder(x, lengths)

        # Classify
        logits = self.classifier(final)

        return logits

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get trajectory embeddings (before classification head).

        Args:
            batch: Same as forward()

        Returns:
            embeddings: FloatTensor [B, encoder_output_dim]
        """
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]

        # Prepare input features
        x = self._prepare_input(node_ids, deltas)

        # Encode sequence
        _, final = self.encoder(x, lengths)

        return final

    @classmethod
    def from_config(cls, config: Dict) -> "LSTMBaseline":
        """Create model from configuration dictionary.

        Args:
            config: Dictionary with model hyperparameters

        Returns:
            LSTMBaseline model instance
        """
        return cls(
            num_nodes=config["num_nodes"],
            node_embed_dim=config.get("node_embed_dim", 32),
            time_embed_dim=config.get("time_embed_dim", 16),
            hidden_dim=config.get("hidden_dim", 64),
            num_classes=config.get("num_classes", 4),
            num_layers=config.get("num_layers", 2),
            dropout=config.get("dropout", 0.1),
            bidirectional=config.get("bidirectional", False),
            classifier_type=config.get("classifier_type", "mlp"),
        )
