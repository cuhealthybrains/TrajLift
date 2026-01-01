"""Graph neural network layer wrappers using PyTorch Geometric."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GINConv, RGCNConv
from typing import Optional, List


class GCNLayer(nn.Module):
    """Graph Convolutional Network layer wrapper.

    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        dropout: Dropout rate
        activation: Whether to apply ReLU activation
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        activation: bool = True,
    ):
        super().__init__()
        self.conv = GCNConv(in_channels, out_channels)
        self.dropout = dropout
        self.activation = activation

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]

        Returns:
            Updated node features [N, out_channels]
        """
        x = self.conv(x, edge_index)
        if self.activation:
            x = F.relu(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GATLayer(nn.Module):
    """Graph Attention Network layer wrapper.

    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension per head
        heads: Number of attention heads
        concat: Whether to concatenate heads (True) or average (False)
        dropout: Dropout rate (applied to attention coefficients)
        activation: Whether to apply ELU activation
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        activation: bool = True,
    ):
        super().__init__()
        self.conv = GATConv(
            in_channels,
            out_channels,
            heads=heads,
            concat=concat,
            dropout=dropout,
        )
        self.activation = activation

    @property
    def out_channels(self) -> int:
        """Actual output dimension (heads * out_channels if concat)."""
        if self.conv.concat:
            return self.conv.heads * self.conv.out_channels
        return self.conv.out_channels

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]

        Returns:
            Updated node features [N, out_channels * heads] or [N, out_channels]
        """
        x = self.conv(x, edge_index)
        if self.activation:
            x = F.elu(x)
        return x


class GINLayer(nn.Module):
    """Graph Isomorphism Network layer wrapper.

    Uses a 2-layer MLP as the update function.

    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        hidden_channels: Hidden dimension in MLP (default: out_channels)
        dropout: Dropout rate
        activation: Whether to apply ReLU activation
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: Optional[int] = None,
        dropout: float = 0.0,
        activation: bool = True,
    ):
        super().__init__()
        hidden_channels = hidden_channels or out_channels

        # MLP for GIN
        mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels),
        )
        self.conv = GINConv(mlp)
        self.dropout = dropout
        self.activation = activation

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]

        Returns:
            Updated node features [N, out_channels]
        """
        x = self.conv(x, edge_index)
        if self.activation:
            x = F.relu(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class RGCNLayer(nn.Module):
    """Relational Graph Convolutional Network layer wrapper.

    For heterogeneous graphs with multiple edge types.

    Args:
        in_channels: Input feature dimension
        out_channels: Output feature dimension
        num_relations: Number of relation/edge types
        num_bases: Number of basis matrices for weight decomposition (None = no decomposition)
        dropout: Dropout rate
        activation: Whether to apply ReLU activation
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int,
        num_bases: Optional[int] = None,
        dropout: float = 0.0,
        activation: bool = True,
    ):
        super().__init__()
        self.conv = RGCNConv(
            in_channels,
            out_channels,
            num_relations=num_relations,
            num_bases=num_bases,
        )
        self.dropout = dropout
        self.activation = activation

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]
            edge_type: Edge type indices [E]

        Returns:
            Updated node features [N, out_channels]
        """
        x = self.conv(x, edge_index, edge_type)
        if self.activation:
            x = F.relu(x)
        if self.dropout > 0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GraphEncoder(nn.Module):
    """Multi-layer graph encoder using stacked GNN layers.

    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimensions
        out_channels: Output feature dimension
        num_layers: Number of GNN layers
        layer_type: Type of GNN layer ('gcn', 'gat', 'gin')
        dropout: Dropout rate
        **kwargs: Additional arguments for specific layer types
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        layer_type: str = "gcn",
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.num_layers = num_layers

        layer_cls = {
            "gcn": GCNLayer,
            "gat": GATLayer,
            "gin": GINLayer,
        }[layer_type.lower()]

        layers = []
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            out_ch = out_channels if i == num_layers - 1 else hidden_channels
            is_last = i == num_layers - 1

            layer = layer_cls(
                in_ch,
                out_ch,
                dropout=dropout if not is_last else 0.0,
                activation=not is_last,
                **kwargs,
            )
            layers.append(layer)

        self.layers = nn.ModuleList(layers)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass through all layers.

        Args:
            x: Node features [N, in_channels]
            edge_index: Edge indices [2, E]

        Returns:
            Node embeddings [N, out_channels]
        """
        for layer in self.layers:
            x = layer(x, edge_index)
        return x
