"""Substrate encoder for hierarchical graph representation."""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

from ..modules.graph.layers import GCNLayer, GATLayer, GINLayer, RGCNLayer
from ..modules.graph.utils import build_rgcn_graph
from src.data.structures import HierarchicalGraph


class SubstrateEncoder(nn.Module):
    """Encode static hierarchical graph to node embeddings per level.

    Supports multiple encoding strategies:
    - independent: Per-level GNN, no cross-level information
    - sum_pool: L0 GNN + sum pooling to L1/L2
    - mean_pool: L0 GNN + mean pooling to L1/L2
    - rgcn: Single heterogeneous RGCN over full graph
    - unified_gcn: Homogeneous GCN over unified hierarchical graph
    - unified_gat: Homogeneous GAT over unified hierarchical graph
    - unified_gin: Homogeneous GIN over unified hierarchical graph

    Args:
        substrate: HierarchicalGraph instance
        embed_dim: Initial embedding dimension
        hidden_dim: Output hidden dimension
        num_gnn_layers: Number of GNN layers
        gnn_type: Type of GNN layer ('gcn', 'gat', 'gin')
        encoder_type: Encoding strategy
        dropout: Dropout rate
        use_embedding: If True, use nn.Embedding; if False, use one-hot + nn.Linear
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        num_gnn_layers: int = 2,
        gnn_type: str = "gcn",
        encoder_type: str = "sum_pool",
        dropout: float = 0.1,
        use_embedding: bool = True,
        use_final_norm: bool = False,
    ):
        super().__init__()

        self.substrate = substrate
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.encoder_type = encoder_type.lower()
        self.gnn_type = gnn_type.lower()
        self.num_gnn_layers = num_gnn_layers
        self.use_embedding = use_embedding
        self.use_final_norm = use_final_norm

        # Optional final layer norm applied after GNN output
        if use_final_norm:
            self.final_norm = nn.LayerNorm(hidden_dim)
        else:
            self.final_norm = None

        # Get node counts per level
        self.num_items = len(substrate.nodes.get("level_0", []))
        self.num_categories = len(substrate.nodes.get("level_1", []))
        self.num_domains = len(substrate.nodes.get("level_2", []))

        # Build level-specific index mappings
        self._build_mappings()

        # Initialize based on encoder type
        if self.encoder_type == "rgcn":
            self._init_rgcn(num_gnn_layers, dropout)
        elif self.encoder_type.startswith("unified_"):
            # Extract GNN type from encoder_type (e.g., "unified_gat" -> "gat")
            unified_gnn_type = self.encoder_type.replace("unified_", "")
            self._init_unified(num_gnn_layers, unified_gnn_type, dropout)
        else:
            self._init_pooled(num_gnn_layers, gnn_type, dropout)

    def _build_mappings(self):
        """Build node-to-index mappings for each level."""
        # Level 0 (items)
        self.item_nodes = self.substrate.nodes.get("level_0", [])
        self.item_to_idx = {n: i for i, n in enumerate(self.item_nodes)}

        # Level 1 (categories)
        self.category_nodes = self.substrate.nodes.get("level_1", [])
        self.cat_to_idx = {n: i for i, n in enumerate(self.category_nodes)}

        # Level 2 (domains)
        self.domain_nodes = self.substrate.nodes.get("level_2", [])
        self.domain_to_idx = {n: i for i, n in enumerate(self.domain_nodes)}

        # Build hierarchy mappings: item -> category index, category -> domain index
        # For pooling operations
        item_to_cat = []
        for item in self.item_nodes:
            cat = self.substrate.get_category(item)
            item_to_cat.append(self.cat_to_idx[cat] if cat else 0)
        self.register_buffer("item_to_cat", torch.tensor(item_to_cat, dtype=torch.long))

        cat_to_domain = []
        for cat in self.category_nodes:
            domain = self.substrate.get_parent(cat)
            cat_to_domain.append(self.domain_to_idx[domain] if domain else 0)
        self.register_buffer("cat_to_domain", torch.tensor(cat_to_domain, dtype=torch.long))

        # Build edge indices for each level
        self._build_edge_indices()

    def _build_edge_indices(self):
        """Build edge indices for each level."""
        # Level 0 edges
        level0_edges = self.substrate.edges.get("level_0", [])
        if level0_edges:
            src, dst = [], []
            for e in level0_edges:
                s, d = self.item_to_idx[e[0]], self.item_to_idx[e[1]]
                src.extend([s, d])
                dst.extend([d, s])
            edge_index_0 = torch.tensor([src, dst], dtype=torch.long)
        else:
            edge_index_0 = torch.zeros((2, 0), dtype=torch.long)
        self.register_buffer("edge_index_0", edge_index_0)

        # Level 1 edges
        level1_edges = self.substrate.edges.get("level_1", [])
        if level1_edges:
            src, dst = [], []
            for e in level1_edges:
                s, d = self.cat_to_idx[e[0]], self.cat_to_idx[e[1]]
                src.extend([s, d])
                dst.extend([d, s])
            edge_index_1 = torch.tensor([src, dst], dtype=torch.long)
        else:
            edge_index_1 = torch.zeros((2, 0), dtype=torch.long)
        self.register_buffer("edge_index_1", edge_index_1)

        # Level 2 edges
        level2_edges = self.substrate.edges.get("level_2", [])
        if level2_edges:
            src, dst = [], []
            for e in level2_edges:
                s, d = self.domain_to_idx[e[0]], self.domain_to_idx[e[1]]
                src.extend([s, d])
                dst.extend([d, s])
            edge_index_2 = torch.tensor([src, dst], dtype=torch.long)
        else:
            edge_index_2 = torch.zeros((2, 0), dtype=torch.long)
        self.register_buffer("edge_index_2", edge_index_2)

    def _init_rgcn(self, num_layers: int, dropout: float):
        """Initialize RGCN encoder."""
        # Build RGCN graph structure
        _, edge_index, edge_type, num_relations = build_rgcn_graph(self.substrate)
        self.register_buffer("rgcn_edge_index", edge_index)
        self.register_buffer("rgcn_edge_type", edge_type)
        self.num_relations = num_relations

        # Node embeddings
        num_nodes = self.substrate.num_nodes
        if self.use_embedding:
            self.node_embedding = nn.Embedding(num_nodes, self.embed_dim)
        else:
            # One-hot + Linear projection for all nodes
            self.node_proj = nn.Linear(num_nodes, self.embed_dim)  # [num_nodes] -> [embed_dim]
            self.register_buffer("node_onehot", torch.eye(num_nodes))  # [num_nodes, num_nodes]

        # RGCN layers
        self.gnn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = self.embed_dim if i == 0 else self.hidden_dim
            out_dim = self.hidden_dim
            is_last = i == num_layers - 1

            self.gnn_layers.append(
                RGCNLayer(
                    in_dim,
                    out_dim,
                    num_relations=num_relations,
                    num_bases=None,
                    dropout=dropout if not is_last else 0.0,
                    activation=not is_last,
                )
            )

        # Store indices for extracting level-specific embeddings
        # In RGCN, all nodes are indexed continuously: items (0..N-1), categories (N..N+C-1), domains (N+C..N+C+D-1)
        item_indices = list(range(self.num_items))
        cat_indices = list(range(self.num_items, self.num_items + self.num_categories))
        domain_indices = list(range(
            self.num_items + self.num_categories,
            self.num_items + self.num_categories + self.num_domains
        ))
        self.register_buffer("rgcn_item_indices", torch.tensor(item_indices, dtype=torch.long))
        self.register_buffer("rgcn_cat_indices", torch.tensor(cat_indices, dtype=torch.long))
        self.register_buffer("rgcn_domain_indices", torch.tensor(domain_indices, dtype=torch.long))

    def _init_unified(self, num_layers: int, gnn_type: str, dropout: float):
        """Initialize unified GNN encoder (GAT/GCN/GIN over full hierarchical graph).

        Uses the same graph structure as RGCN but ignores edge types,
        treating it as a homogeneous graph.

        Args:
            num_layers: Number of GNN layers
            gnn_type: Type of GNN ('gcn', 'gat', 'gin')
            dropout: Dropout rate
        """
        # Reuse RGCN graph structure, ignore edge types
        _, edge_index, _, _ = build_rgcn_graph(self.substrate)
        self.register_buffer("unified_edge_index", edge_index)

        # Node embeddings (same logic as RGCN)
        num_nodes = self.substrate.num_nodes
        if self.use_embedding:
            self.node_embedding = nn.Embedding(num_nodes, self.embed_dim)
        else:
            self.node_proj = nn.Linear(num_nodes, self.embed_dim)
            self.register_buffer("node_onehot", torch.eye(num_nodes))

        # GNN layer factory
        layer_cls = {
            "gcn": GCNLayer,
            "gat": GATLayer,
            "gin": GINLayer,
        }.get(gnn_type, GCNLayer)

        # GNN layers (homogeneous)
        self.gnn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = self.embed_dim if i == 0 else self.hidden_dim
            out_dim = self.hidden_dim
            is_last = i == num_layers - 1

            self.gnn_layers.append(
                layer_cls(
                    in_dim,
                    out_dim,
                    dropout=dropout if not is_last else 0.0,
                    activation=not is_last,
                )
            )

        # Level extraction indices (same as RGCN)
        self.register_buffer("unified_item_indices", torch.arange(self.num_items))
        self.register_buffer(
            "unified_cat_indices",
            torch.arange(self.num_items, self.num_items + self.num_categories)
        )
        self.register_buffer(
            "unified_domain_indices",
            torch.arange(
                self.num_items + self.num_categories,
                self.num_items + self.num_categories + self.num_domains
            )
        )

    def _init_pooled(self, num_layers: int, gnn_type: str, dropout: float):
        """Initialize pooled encoder (independent, sum_pool, mean_pool)."""
        # Node embeddings per level
        if self.use_embedding:
            self.item_embedding = nn.Embedding(self.num_items, self.embed_dim)
            self.cat_embedding = nn.Embedding(self.num_categories, self.embed_dim)
            self.domain_embedding = nn.Embedding(self.num_domains, self.embed_dim)
        else:
            # One-hot + Linear projection per level (with bias for more expressiveness)
            self.item_proj = nn.Linear(self.num_items, self.embed_dim)       # 16 -> embed_dim
            self.cat_embed_proj = nn.Linear(self.num_categories, self.embed_dim)   # 4 -> embed_dim
            self.domain_embed_proj = nn.Linear(self.num_domains, self.embed_dim)   # 2 -> embed_dim

            # Register one-hot identity matrices as buffers (not parameters)
            self.register_buffer("item_onehot", torch.eye(self.num_items))         # [16, 16]
            self.register_buffer("cat_onehot", torch.eye(self.num_categories))     # [4, 4]
            self.register_buffer("domain_onehot", torch.eye(self.num_domains))     # [2, 2]

        # GNN layer factory
        layer_cls = {
            "gcn": GCNLayer,
            "gat": GATLayer,
            "gin": GINLayer,
        }.get(gnn_type, GCNLayer)

        # Level 0 GNN (items)
        self.gnn_level0 = nn.ModuleList()
        for i in range(num_layers):
            in_dim = self.embed_dim if i == 0 else self.hidden_dim
            out_dim = self.hidden_dim
            is_last = i == num_layers - 1
            self.gnn_level0.append(
                layer_cls(
                    in_dim,
                    out_dim,
                    dropout=dropout if not is_last else 0.0,
                    activation=not is_last,
                )
            )

        if self.encoder_type == "independent":
            # Separate GNNs for level 1 and level 2
            self.gnn_level1 = nn.ModuleList()
            for i in range(num_layers):
                in_dim = self.embed_dim if i == 0 else self.hidden_dim
                out_dim = self.hidden_dim
                is_last = i == num_layers - 1
                self.gnn_level1.append(
                    layer_cls(
                        in_dim,
                        out_dim,
                        dropout=dropout if not is_last else 0.0,
                        activation=not is_last,
                    )
                )

            self.gnn_level2 = nn.ModuleList()
            for i in range(num_layers):
                in_dim = self.embed_dim if i == 0 else self.hidden_dim
                out_dim = self.hidden_dim
                is_last = i == num_layers - 1
                self.gnn_level2.append(
                    layer_cls(
                        in_dim,
                        out_dim,
                        dropout=dropout if not is_last else 0.0,
                        activation=not is_last,
                    )
                )
        else:
            # For pooled encoders, add projections to align dimensions
            self.cat_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.domain_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

    def forward(self) -> Dict[int, torch.Tensor]:
        """Encode substrate graph to per-level node embeddings.

        Returns:
            Dict mapping level (0, 1, 2) to node embeddings:
                - 0: [num_items, hidden_dim]
                - 1: [num_categories, hidden_dim]
                - 2: [num_domains, hidden_dim]
        """
        if self.encoder_type == "rgcn":
            return self._forward_rgcn()
        elif self.encoder_type.startswith("unified_"):
            return self._forward_unified()
        elif self.encoder_type == "independent":
            return self._forward_independent()
        else:
            return self._forward_pooled()

    def _forward_rgcn(self) -> Dict[int, torch.Tensor]:
        """RGCN encoding: single heterogeneous graph."""
        # Get initial embeddings
        if self.use_embedding:
            indices = torch.arange(self.substrate.num_nodes, device=self.rgcn_edge_index.device)
            x = self.node_embedding(indices)  # [num_nodes, embed_dim]
        else:
            x = self.node_proj(self.node_onehot)  # [num_nodes, embed_dim]

        # Apply RGCN layers
        for layer in self.gnn_layers:
            x = layer(x, self.rgcn_edge_index, self.rgcn_edge_type)

        # Extract level-specific embeddings
        x0 = x[self.rgcn_item_indices]    # [num_items, hidden_dim]
        x1 = x[self.rgcn_cat_indices]     # [num_categories, hidden_dim]
        x2 = x[self.rgcn_domain_indices]  # [num_domains, hidden_dim]

        # Apply final norm if enabled
        if self.final_norm is not None:
            x0 = self.final_norm(x0)
            x1 = self.final_norm(x1)
            x2 = self.final_norm(x2)

        return {0: x0, 1: x1, 2: x2}

    def _forward_unified(self) -> Dict[int, torch.Tensor]:
        """Unified GNN encoding: homogeneous GNN over unified hierarchical graph."""
        # Get initial embeddings
        if self.use_embedding:
            indices = torch.arange(self.substrate.num_nodes, device=self.unified_edge_index.device)
            x = self.node_embedding(indices)  # [num_nodes, embed_dim]
        else:
            x = self.node_proj(self.node_onehot)  # [num_nodes, embed_dim]

        # Apply GNN layers (homogeneous - no edge_type!)
        for layer in self.gnn_layers:
            x = layer(x, self.unified_edge_index)

        # Extract level-specific embeddings
        x0 = x[self.unified_item_indices]    # [num_items, hidden_dim]
        x1 = x[self.unified_cat_indices]     # [num_categories, hidden_dim]
        x2 = x[self.unified_domain_indices]  # [num_domains, hidden_dim]

        # Apply final norm if enabled
        if self.final_norm is not None:
            x0 = self.final_norm(x0)
            x1 = self.final_norm(x1)
            x2 = self.final_norm(x2)

        return {0: x0, 1: x1, 2: x2}

    def _forward_independent(self) -> Dict[int, torch.Tensor]:
        """Independent encoding: separate GNN per level."""
        # Level 0
        if self.use_embedding:
            x0 = self.item_embedding.weight  # [num_items, embed_dim]
        else:
            x0 = self.item_proj(self.item_onehot)  # [16, embed_dim]
        for layer in self.gnn_level0:
            x0 = layer(x0, self.edge_index_0)

        # Level 1
        if self.use_embedding:
            x1 = self.cat_embedding.weight  # [num_categories, embed_dim]
        else:
            x1 = self.cat_embed_proj(self.cat_onehot)  # [4, embed_dim]
        for layer in self.gnn_level1:
            x1 = layer(x1, self.edge_index_1)

        # Level 2
        if self.use_embedding:
            x2 = self.domain_embedding.weight  # [num_domains, embed_dim]
        else:
            x2 = self.domain_embed_proj(self.domain_onehot)  # [2, embed_dim]
        for layer in self.gnn_level2:
            x2 = layer(x2, self.edge_index_2)

        # Apply final norm if enabled
        if self.final_norm is not None:
            x0 = self.final_norm(x0)
            x1 = self.final_norm(x1)
            x2 = self.final_norm(x2)

        return {0: x0, 1: x1, 2: x2}

    def _forward_pooled(self) -> Dict[int, torch.Tensor]:
        """Pooled encoding: L0 GNN + pool to higher levels."""
        # Level 0 GNN
        if self.use_embedding:
            x0 = self.item_embedding.weight  # [num_items, embed_dim]
        else:
            x0 = self.item_proj(self.item_onehot)  # [16, embed_dim]
        for layer in self.gnn_level0:
            x0 = layer(x0, self.edge_index_0)

        # Pool to level 1 (categories)
        if self.encoder_type == "sum_pool":
            x1 = self._scatter_sum(x0, self.item_to_cat, self.num_categories)
        else:  # mean_pool
            x1 = self._scatter_mean(x0, self.item_to_cat, self.num_categories)
        x1 = self.cat_proj(x1)

        # Pool to level 2 (domains)
        if self.encoder_type == "sum_pool":
            x2 = self._scatter_sum(x1, self.cat_to_domain, self.num_domains)
        else:  # mean_pool
            x2 = self._scatter_mean(x1, self.cat_to_domain, self.num_domains)
        x2 = self.domain_proj(x2)

        # Apply final norm if enabled
        if self.final_norm is not None:
            x0 = self.final_norm(x0)
            x1 = self.final_norm(x1)
            x2 = self.final_norm(x2)

        return {0: x0, 1: x1, 2: x2}

    def _scatter_sum(
        self,
        src: torch.Tensor,
        index: torch.Tensor,
        num_targets: int,
    ) -> torch.Tensor:
        """Scatter sum operation: aggregate src into targets based on index.

        Args:
            src: Source features [N, D]
            index: Target indices for each source [N]
            num_targets: Number of target nodes

        Returns:
            Aggregated features [num_targets, D]
        """
        out = torch.zeros(num_targets, src.size(1), device=src.device, dtype=src.dtype)
        index_expanded = index.unsqueeze(-1).expand(-1, src.size(1))
        out.scatter_add_(0, index_expanded, src)
        return out

    def _scatter_mean(
        self,
        src: torch.Tensor,
        index: torch.Tensor,
        num_targets: int,
    ) -> torch.Tensor:
        """Scatter mean operation: aggregate src into targets based on index.

        Args:
            src: Source features [N, D]
            index: Target indices for each source [N]
            num_targets: Number of target nodes

        Returns:
            Aggregated features [num_targets, D]
        """
        # Sum
        out = self._scatter_sum(src, index, num_targets)

        # Count
        ones = torch.ones(src.size(0), device=src.device, dtype=src.dtype)
        count = torch.zeros(num_targets, device=src.device, dtype=src.dtype)
        count.scatter_add_(0, index, ones)
        count = count.clamp(min=1).unsqueeze(-1)

        return out / count

    def get_item_to_idx(self) -> Dict[str, int]:
        """Get item-to-index mapping for trajectory encoding."""
        return self.item_to_idx

    def get_category_to_idx(self) -> Dict[str, int]:
        """Get category-to-index mapping."""
        return self.cat_to_idx

    def get_domain_to_idx(self) -> Dict[str, int]:
        """Get domain-to-index mapping."""
        return self.domain_to_idx


def create_substrate_encoder(
    substrate: HierarchicalGraph,
    embed_dim: int = 32,
    hidden_dim: int = 128,
    num_gnn_layers: int = 2,
    gnn_type: str = "gcn",
    encoder_type: str = "sum_pool",
    dropout: float = 0.1,
    use_embedding: bool = True,
    use_final_norm: bool = False,
) -> SubstrateEncoder:
    """Factory function to create substrate encoder.

    Args:
        substrate: HierarchicalGraph instance
        embed_dim: Initial embedding dimension
        hidden_dim: Output hidden dimension
        num_gnn_layers: Number of GNN layers
        gnn_type: Type of GNN ('gcn', 'gat', 'gin')
        encoder_type: Encoding strategy ('independent', 'sum_pool', 'mean_pool', 'rgcn',
                      'unified_gcn', 'unified_gat', 'unified_gin')
        dropout: Dropout rate
        use_embedding: If True, use nn.Embedding; if False, use one-hot + nn.Linear
        use_final_norm: If True, apply LayerNorm after GNN output (default: False)

    Returns:
        SubstrateEncoder instance
    """
    return SubstrateEncoder(
        substrate=substrate,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_gnn_layers=num_gnn_layers,
        gnn_type=gnn_type,
        encoder_type=encoder_type,
        dropout=dropout,
        use_embedding=use_embedding,
        use_final_norm=use_final_norm,
    )
