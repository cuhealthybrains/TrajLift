"""Transformer baseline model for trajectory classification.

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
    Input Projection: Linear → hidden_dim (if input_dim != hidden_dim)
      ↓
    Positional Encoding: Sinusoidal (standard Transformer PE)
      ↓
    Transformer Encoder: num_layers × TransformerEncoderLayer
      - Pre-norm architecture (norm_first=True) for training stability
      - Multi-head self-attention with padding mask
      ↓
    Mean Pooling: Average over valid (non-padded) positions → [B, hidden_dim]
      ↓
    MLP Classifier: Linear → ReLU → Dropout → Linear → logits [B, num_classes]

Key Design Choices:
    - Time encoding: Time2Vec (same as LSTM for fair comparison)
      Set time_embed_dim=0 to disable time encoding (raw version)
    - Sequence pooling: Mean pooling over valid positions (not CLS token)
    - Positional encoding: Sinusoidal (fixed, not learnable)
    - Architecture: Pre-norm (LayerNorm before attention/FFN)
    - Attention: Uses padding mask for variable-length sequences
    - FFN dimension: 4 × hidden_dim (standard Transformer ratio)
    - Activation: ReLU in classifier, GELU in Transformer FFN

Hyperparameters (configure in configs/model/transformer.yaml):
    - node_embed_dim: 32 (node embedding dimension)
    - time_embed_dim: 16 (Time2Vec output dimension)
    - hidden_dim: 64 (Transformer d_model)
    - num_layers: 2 (number of Transformer layers)
    - num_heads: 4 (number of attention heads, must divide hidden_dim)
    - ff_dim: None (defaults to 4 × hidden_dim)
    - dropout: 0.1 (dropout in attention and FFN)
    - max_len: 128 (maximum sequence length for positional encoding)

==============================================================================
"""

import torch
import torch.nn as nn
from typing import Dict

from ..modules.time import Time2Vec
from ..modules.encoders import TransformerEncoder
from ..modules.classifiers import create_classifier


class TransformerBaseline(nn.Module):
    """Transformer baseline for trajectory classification.

    Architecture:
        1. Node embedding: Embed node IDs
        2. Time encoding: Time2Vec for delta times
        3. Combine node + time features
        4. Transformer encoder with positional encoding
        5. Mean pooling over valid positions
        6. MLP classifier

    Args:
        num_nodes: Number of unique nodes in the graph
        node_embed_dim: Node embedding dimension
        time_embed_dim: Time2Vec embedding dimension
        hidden_dim: Transformer hidden dimension (d_model)
        num_classes: Number of output classes
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        ff_dim: Feedforward hidden dimension (default: 4 * hidden_dim)
        dropout: Dropout rate
        classifier_type: Type of classifier ('linear' or 'mlp')
        max_len: Maximum sequence length
        transformer_pool: Pooling strategy ('mean' or 'sum', default: 'mean')
    """

    def __init__(
        self,
        num_nodes: int,
        node_embed_dim: int = 32,
        time_embed_dim: int = 16,
        hidden_dim: int = 64,
        num_classes: int = 4,
        num_layers: int = 2,
        num_heads: int = 4,
        ff_dim: int = None,
        dropout: float = 0.1,
        classifier_type: str = "mlp",
        max_len: int = 128,
        transformer_pool: str = "mean",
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

        # Input dimension: node_embed + time_embed
        input_dim = node_embed_dim + time_embed_dim

        # Transformer encoder
        self.encoder = TransformerEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            max_len=max_len,
            pooling=transformer_pool,
        )

        # Classification head
        self.classifier = create_classifier(
            input_dim=hidden_dim,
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

        # Encode sequence (returns pooled representation)
        _, final = self.encoder(x, lengths)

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

        # Prepare input features
        x = self._prepare_input(node_ids, deltas)

        # Encode sequence
        _, final = self.encoder(x, lengths)

        return final

    @classmethod
    def from_config(cls, config: Dict) -> "TransformerBaseline":
        """Create model from configuration dictionary.

        Args:
            config: Dictionary with model hyperparameters

        Returns:
            TransformerBaseline model instance
        """
        return cls(
            num_nodes=config["num_nodes"],
            node_embed_dim=config.get("node_embed_dim", 32),
            time_embed_dim=config.get("time_embed_dim", 16),
            hidden_dim=config.get("hidden_dim", 64),
            num_classes=config.get("num_classes", 4),
            num_layers=config.get("num_layers", 2),
            num_heads=config.get("num_heads", 4),
            ff_dim=config.get("ff_dim", None),
            dropout=config.get("dropout", 0.1),
            classifier_type=config.get("classifier_type", "mlp"),
            max_len=config.get("max_len", 128),
            transformer_pool=config.get("transformer_pool", "mean"),
        )
