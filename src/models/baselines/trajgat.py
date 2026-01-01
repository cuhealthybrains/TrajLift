"""TrajGAT baseline model for trajectory classification.

A trajectory-based Graph Attention Network with hierarchical structure,
inspired by TrajGAT (KDD 2022) which uses hierarchical spatial encoding.

Reference:
- TrajGAT: https://dl.acm.org/doi/10.1145/3534678.3539358
- SR-GNN: https://github.com/CRIPAC-DIG/SR-GNN

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Input: (node_ids [B, T], deltas [B, T-1], lengths [B], substrate)
      ↓
    Build Hierarchical Session Graphs:
        - Nodes: items + their parent categories + domains
        - Edges:
          * item ↔ item: consecutive transitions (bidirectional)
          * item ↔ category: hierarchy edges (belongs_to / contains)
          * category ↔ domain: hierarchy edges
      ↓
    Node Embedding:
        - Items: nn.Embedding(num_items, embed_dim)
        - Categories: nn.Embedding(num_categories, embed_dim)
        - Domains: nn.Embedding(num_domains, embed_dim)
      ↓
    Time Encoding: Time2Vec → aggregate per item node (mean of incoming deltas)
      ↓
    GAT Layers: num_gat_layers × GATConv
        - Multi-head attention over hierarchical graph
        - Learns to aggregate information from parent/child nodes
      ↓
    Readout (per session):
        Local: h_last (embedding of last visited item)
        Global: soft-attention weighted sum over item sequence
      ↓
    Combine: Linear([local; global]) → hidden_dim
      ↓
    MLP Classifier: Linear → ReLU → Dropout → Linear → logits

Key Design Choices:
    - Hierarchical graph: Items + Categories + Domains in session graph
    - Node types: Separate embeddings for each level
    - Edge types: Transition edges + hierarchy edges (all bidirectional)
    - GNN type: GAT with multi-head attention
    - Time encoding: Time2Vec on item nodes only

Hyperparameters (configure in configs/model/trajgat.yaml):
    - embed_dim: 64 (embedding dimension for all node types)
    - hidden_dim: 64 (GAT output and classifier dimension)
    - num_gat_layers: 2 (number of GAT layers)
    - num_heads: 4 (attention heads per layer)
    - time_embed_dim: 16 (Time2Vec dimension, 0 to disable)
    - dropout: 0.1 (dropout in GAT and classifier)

==============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from typing import Dict, List, Tuple, Optional

from ..modules.time import Time2Vec
from ..modules.classifiers import create_classifier
from src.data.structures import HierarchicalGraph


class TrajGAT(nn.Module):
    """Trajectory Graph Attention Network with hierarchical structure.

    Args:
        substrate: HierarchicalGraph defining the hierarchy
        embed_dim: Embedding dimension for all node types
        hidden_dim: GAT hidden dimension
        num_classes: Number of output classes
        num_gat_layers: Number of GAT layers
        num_heads: Number of attention heads in GAT
        time_embed_dim: Time2Vec embedding dimension (0 to disable)
        dropout: Dropout rate
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 4,
        num_gat_layers: int = 2,
        num_heads: int = 4,
        time_embed_dim: int = 16,
        dropout: float = 0.1,
        classifier_type: str = "mlp",
    ):
        super().__init__()

        self.substrate = substrate
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim

        # Count nodes at each level
        self.num_items = len(substrate.nodes.get("level_0", []))
        self.num_categories = len(substrate.nodes.get("level_1", []))
        self.num_domains = len(substrate.nodes.get("level_2", []))

        # Separate embeddings for each node type
        self.item_embedding = nn.Embedding(self.num_items, embed_dim)
        self.category_embedding = nn.Embedding(self.num_categories, embed_dim)
        self.domain_embedding = nn.Embedding(self.num_domains, embed_dim)

        # Time encoding (optional, for items only)
        if time_embed_dim > 0:
            self.time_encoding = Time2Vec(time_embed_dim)
            gat_input_dim = embed_dim + time_embed_dim
        else:
            self.time_encoding = None
            gat_input_dim = embed_dim

        # Input projection for categories and domains (no time encoding)
        self.cat_proj = nn.Linear(embed_dim, gat_input_dim)
        self.domain_proj = nn.Linear(embed_dim, gat_input_dim)

        # GAT layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_gat_layers):
            in_dim = gat_input_dim if i == 0 else hidden_dim * num_heads
            out_dim = hidden_dim
            is_last = i == num_gat_layers - 1
            concat = not is_last

            self.gat_layers.append(
                GATConv(
                    in_dim,
                    out_dim,
                    heads=num_heads,
                    concat=concat,
                    dropout=dropout,
                )
            )

        # Attention for global embedding
        self.attn_linear1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.attn_linear2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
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

        # Build hierarchy lookup tables
        self._build_hierarchy_lookups()

    def _build_hierarchy_lookups(self):
        """Build lookup tables for hierarchy navigation."""
        # Item index → category index
        self.item_to_cat = {}
        for i, item_id in enumerate(self.substrate.nodes["level_0"]):
            cat_id = self.substrate.get_category(item_id)
            if cat_id:
                cat_idx = self.substrate.nodes["level_1"].index(cat_id)
                self.item_to_cat[i] = cat_idx

        # Category index → domain index
        self.cat_to_domain = {}
        for i, cat_id in enumerate(self.substrate.nodes["level_1"]):
            domain_id = self.substrate.get_parent(cat_id)
            if domain_id:
                domain_idx = self.substrate.nodes["level_2"].index(domain_id)
                self.cat_to_domain[i] = domain_idx

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass.

        Args:
            batch: Dictionary containing:
                - 'node_ids': LongTensor [B, T] - padded node indices (items)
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
        """Encode sessions using hierarchical GAT.

        Args:
            node_ids: Padded item node IDs [B, T]
            deltas: Padded time deltas [B, T-1]
            lengths: Sequence lengths [B]

        Returns:
            Session representations [B, hidden_dim]
        """
        batch_size = node_ids.size(0)
        device = node_ids.device

        # Build hierarchical session graphs
        (
            node_features,
            edge_index,
            item_node_counts,
            alias_inputs,
        ) = self._build_hierarchical_graphs(node_ids, deltas, lengths, device)

        # Apply GAT layers
        x = node_features
        for i, gat_layer in enumerate(self.gat_layers):
            if edge_index.size(1) > 0:
                x = gat_layer(x, edge_index)
            if i < len(self.gat_layers) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        # Compute session representations (only from item nodes)
        session_reprs = []
        node_offset = 0

        for b in range(batch_size):
            num_item_nodes = item_node_counts[b]
            seq_len = lengths[b].item()

            # Get item node embeddings for this session
            session_h = x[node_offset : node_offset + num_item_nodes]

            # Get sequence of item embeddings using alias
            alias = alias_inputs[b][:seq_len]
            seq_h = session_h[alias]  # [seq_len, hidden_dim]

            # Local embedding: last item
            local_emb = seq_h[-1]

            # Global embedding: soft-attention
            global_emb = self._compute_attention(seq_h, local_emb)

            # Combine
            combined = torch.cat([local_emb, global_emb], dim=-1)
            session_repr = self.combine(combined)
            session_reprs.append(session_repr)

            # Offset includes items + categories + domains for this session
            # (computed in _build_hierarchical_graphs)
            node_offset += num_item_nodes + self._get_hierarchy_node_count(b)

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

    def _build_hierarchical_graphs(
        self,
        node_ids: torch.Tensor,
        deltas: torch.Tensor,
        lengths: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[torch.Tensor]]:
        """Build hierarchical session graphs.

        For each session, we create a graph with:
        - Item nodes (unique items in the trajectory)
        - Category nodes (categories of visited items)
        - Domain nodes (domains of visited items)
        - Edges: item transitions + hierarchy edges

        Returns:
            node_features: All node features [total_nodes, input_dim]
            edge_index: Edge indices [2, total_edges]
            item_node_counts: Number of unique items per session
            alias_inputs: Mapping from sequence position to item node index
        """
        batch_size = node_ids.size(0)

        all_features = []
        edge_src, edge_dst = [], []
        item_node_counts = []
        alias_inputs = []
        self._hierarchy_counts = []  # Store for offset calculation

        node_offset = 0

        for b in range(batch_size):
            seq_len = lengths[b].item()
            seq = node_ids[b, :seq_len]
            seq_deltas = deltas[b, : seq_len - 1] if seq_len > 1 else None

            # Get unique items
            unique_items, inverse_indices = torch.unique(seq, return_inverse=True)
            num_items = len(unique_items)
            item_node_counts.append(num_items)
            alias_inputs.append(inverse_indices)

            # Get categories and domains for these items
            cat_set = set()
            domain_set = set()
            item_to_local_cat = {}

            for i, item_idx in enumerate(unique_items.tolist()):
                if item_idx in self.item_to_cat:
                    cat_idx = self.item_to_cat[item_idx]
                    cat_set.add(cat_idx)
                    item_to_local_cat[i] = cat_idx

                    if cat_idx in self.cat_to_domain:
                        domain_set.add(self.cat_to_domain[cat_idx])

            unique_cats = sorted(cat_set)
            unique_domains = sorted(domain_set)
            num_cats = len(unique_cats)
            num_doms = len(unique_domains)

            self._hierarchy_counts.append(num_cats + num_doms)

            # Create node features

            # 1. Item features with time encoding
            item_embeds = self.item_embedding(unique_items)  # [num_items, embed_dim]

            if self.time_encoding is not None and seq_deltas is not None:
                # Aggregate time features per item
                time_agg = torch.zeros(num_items, device=device)
                time_count = torch.zeros(num_items, device=device)

                for t in range(seq_len - 1):
                    dst_local = inverse_indices[t + 1].item()
                    time_agg[dst_local] += seq_deltas[t]
                    time_count[dst_local] += 1

                time_count = time_count.clamp(min=1)
                time_features = time_agg / time_count
                time_embeds = self.time_encoding(time_features)  # [num_items, time_dim]
                item_features = torch.cat([item_embeds, time_embeds], dim=-1)
            else:
                if self.time_encoding is not None:
                    # Pad with zeros
                    time_pad = torch.zeros(num_items, self.time_embed_dim, device=device)
                    item_features = torch.cat([item_embeds, time_pad], dim=-1)
                else:
                    item_features = item_embeds

            all_features.append(item_features)

            # 2. Category features
            if num_cats > 0:
                cat_indices = torch.tensor(unique_cats, device=device, dtype=torch.long)
                cat_embeds = self.category_embedding(cat_indices)
                cat_features = self.cat_proj(cat_embeds)
                all_features.append(cat_features)

                # Map global category index to local index
                cat_to_local = {c: i for i, c in enumerate(unique_cats)}

            # 3. Domain features
            if num_doms > 0:
                dom_indices = torch.tensor(unique_domains, device=device, dtype=torch.long)
                dom_embeds = self.domain_embedding(dom_indices)
                dom_features = self.domain_proj(dom_embeds)
                all_features.append(dom_features)

                dom_to_local = {d: i for i, d in enumerate(unique_domains)}

            # Build edges

            # Node indices in the combined graph
            item_start = node_offset
            cat_start = item_start + num_items
            dom_start = cat_start + num_cats

            # a) Item-item edges (transitions, bidirectional)
            for t in range(seq_len - 1):
                src_local = inverse_indices[t].item()
                dst_local = inverse_indices[t + 1].item()

                src = item_start + src_local
                dst = item_start + dst_local

                edge_src.extend([src, dst])
                edge_dst.extend([dst, src])

            # b) Item-category edges (hierarchy, bidirectional)
            if num_cats > 0:
                for item_local, cat_global in item_to_local_cat.items():
                    cat_local = cat_to_local[cat_global]
                    item_idx = item_start + item_local
                    cat_idx = cat_start + cat_local

                    edge_src.extend([item_idx, cat_idx])
                    edge_dst.extend([cat_idx, item_idx])

            # c) Category-domain edges (hierarchy, bidirectional)
            if num_cats > 0 and num_doms > 0:
                for cat_global in unique_cats:
                    if cat_global in self.cat_to_domain:
                        dom_global = self.cat_to_domain[cat_global]
                        if dom_global in dom_to_local:
                            cat_local = cat_to_local[cat_global]
                            dom_local = dom_to_local[dom_global]

                            cat_idx = cat_start + cat_local
                            dom_idx = dom_start + dom_local

                            edge_src.extend([cat_idx, dom_idx])
                            edge_dst.extend([dom_idx, cat_idx])

            node_offset += num_items + num_cats + num_doms

        # Stack all features
        node_features = torch.cat(all_features, dim=0)

        # Create edge index
        if edge_src:
            edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)

        return node_features, edge_index, item_node_counts, alias_inputs

    def _get_hierarchy_node_count(self, batch_idx: int) -> int:
        """Get number of hierarchy nodes (cats + domains) for a batch item."""
        return self._hierarchy_counts[batch_idx]

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get trajectory embeddings (before classification head)."""
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]
        return self._encode_sessions(node_ids, deltas, lengths)

    @classmethod
    def from_config(cls, config: Dict, substrate: HierarchicalGraph) -> "TrajGAT":
        """Create model from configuration dictionary."""
        return cls(
            substrate=substrate,
            embed_dim=config.get("embed_dim", 64),
            hidden_dim=config.get("hidden_dim", 64),
            num_classes=config.get("num_classes", 4),
            num_gat_layers=config.get("num_gat_layers", 2),
            num_heads=config.get("num_heads", 4),
            time_embed_dim=config.get("time_embed_dim", 16),
            dropout=config.get("dropout", 0.1),
            classifier_type=config.get("classifier_type", "mlp"),
        )
