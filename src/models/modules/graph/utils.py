"""Utilities for converting graph structures to PyTorch Geometric format."""

import torch
from torch_geometric.data import Data, HeteroData
from typing import Dict, List, Tuple, Optional

from src.data.structures import HierarchicalGraph


def build_hierarchy_only_graph(substrate: HierarchicalGraph) -> torch.Tensor:
    """Build graph with ONLY inter-level edges (pure tree structure).

    IGNORES substrate.edges (no same-level edges).
    ONLY uses substrate.hierarchy for parent-child edges.

    Edges (bidirectional):
      - Item ↔ Category (from hierarchy)
      - Category ↔ Domain (from hierarchy)

    NO same-level edges (item-item, category-category, domain-domain)

    Args:
        substrate: HierarchicalGraph instance

    Returns:
        edge_index: [2, num_edges] tensor
    """
    src_list, dst_list = [], []

    # Item → Category edges (from hierarchy)
    for item_id in substrate.nodes.get("level_0", []):
        cat_id = substrate.hierarchy.get(item_id)
        if cat_id:
            item_idx = substrate.encode_node(item_id)
            cat_idx = substrate.encode_node(cat_id)
            # Bidirectional
            src_list.extend([item_idx, cat_idx])
            dst_list.extend([cat_idx, item_idx])

    # Category → Domain edges (from hierarchy)
    for cat_id in substrate.nodes.get("level_1", []):
        domain_id = substrate.hierarchy.get(cat_id)
        if domain_id:
            cat_idx = substrate.encode_node(cat_id)
            domain_idx = substrate.encode_node(domain_id)
            # Bidirectional
            src_list.extend([cat_idx, domain_idx])
            dst_list.extend([domain_idx, cat_idx])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    return edge_index


def build_pyg_graph(
    substrate: HierarchicalGraph,
    node_features: Optional[torch.Tensor] = None,
) -> Data:
    """Convert HierarchicalGraph to PyG Data (item-level only).

    Creates a homogeneous graph with only item-level nodes and edges.

    Args:
        substrate: HierarchicalGraph instance
        node_features: Optional node features [num_items, feature_dim]
            If None, uses one-hot encoding

    Returns:
        PyG Data object with:
            - x: Node features [num_items, feature_dim]
            - edge_index: Edge indices [2, num_edges * 2] (bidirectional)
    """
    num_items = substrate.num_items
    item_nodes = substrate.item_nodes

    # Create node features (one-hot if not provided)
    if node_features is None:
        x = torch.eye(num_items, dtype=torch.float32)
    else:
        x = node_features

    # Build edge index (bidirectional)
    edges = substrate.get_item_edges()
    src_nodes = []
    dst_nodes = []

    for src, dst in edges:
        src_idx = substrate.encode_node(src)
        dst_idx = substrate.encode_node(dst)
        # Add both directions
        src_nodes.extend([src_idx, dst_idx])
        dst_nodes.extend([dst_idx, src_idx])

    edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)

    return Data(x=x, edge_index=edge_index)


def build_hetero_graph(
    substrate: HierarchicalGraph,
    item_features: Optional[torch.Tensor] = None,
    category_features: Optional[torch.Tensor] = None,
    domain_features: Optional[torch.Tensor] = None,
) -> HeteroData:
    """Convert HierarchicalGraph to PyG HeteroData (full hierarchy).

    Creates a heterogeneous graph with all levels and edge types:
    - Node types: 'item', 'category', 'domain'
    - Edge types: 'item-connects-item', 'item-belongs_to-category',
                  'category-belongs_to-domain', etc.

    Args:
        substrate: HierarchicalGraph instance
        item_features: Optional item features [num_items, dim]
        category_features: Optional category features [num_categories, dim]
        domain_features: Optional domain features [num_domains, dim]

    Returns:
        PyG HeteroData object
    """
    data = HeteroData()

    # Get node counts
    num_items = len(substrate.nodes.get("level_0", []))
    num_categories = len(substrate.nodes.get("level_1", []))
    num_domains = len(substrate.nodes.get("level_2", []))

    # Node features (one-hot if not provided)
    if item_features is None:
        data["item"].x = torch.eye(num_items, dtype=torch.float32)
    else:
        data["item"].x = item_features

    if category_features is None:
        data["category"].x = torch.eye(num_categories, dtype=torch.float32)
    else:
        data["category"].x = category_features

    if domain_features is None:
        data["domain"].x = torch.eye(num_domains, dtype=torch.float32)
    else:
        data["domain"].x = domain_features

    # Build mappings for each level
    item_to_idx = {n: i for i, n in enumerate(substrate.nodes["level_0"])}
    cat_to_idx = {n: i for i, n in enumerate(substrate.nodes["level_1"])}
    domain_to_idx = {n: i for i, n in enumerate(substrate.nodes["level_2"])}

    # Item-level edges (bidirectional)
    item_edges = substrate.edges.get("level_0", [])
    if item_edges:
        src, dst = [], []
        for e in item_edges:
            s, d = item_to_idx[e[0]], item_to_idx[e[1]]
            src.extend([s, d])
            dst.extend([d, s])
        data["item", "connects", "item"].edge_index = torch.tensor(
            [src, dst], dtype=torch.long
        )

    # Item -> Category (belongs_to)
    item_to_cat_src, item_to_cat_dst = [], []
    for item_id in substrate.nodes["level_0"]:
        cat_id = substrate.get_category(item_id)
        if cat_id:
            item_to_cat_src.append(item_to_idx[item_id])
            item_to_cat_dst.append(cat_to_idx[cat_id])

    if item_to_cat_src:
        data["item", "belongs_to", "category"].edge_index = torch.tensor(
            [item_to_cat_src, item_to_cat_dst], dtype=torch.long
        )
        # Reverse edge
        data["category", "contains", "item"].edge_index = torch.tensor(
            [item_to_cat_dst, item_to_cat_src], dtype=torch.long
        )

    # Category -> Domain (belongs_to)
    cat_to_domain_src, cat_to_domain_dst = [], []
    for cat_id in substrate.nodes["level_1"]:
        domain_id = substrate.get_parent(cat_id)
        if domain_id:
            cat_to_domain_src.append(cat_to_idx[cat_id])
            cat_to_domain_dst.append(domain_to_idx[domain_id])

    if cat_to_domain_src:
        data["category", "belongs_to", "domain"].edge_index = torch.tensor(
            [cat_to_domain_src, cat_to_domain_dst], dtype=torch.long
        )
        # Reverse edge
        data["domain", "contains", "category"].edge_index = torch.tensor(
            [cat_to_domain_dst, cat_to_domain_src], dtype=torch.long
        )

    # Category-level edges
    cat_edges = substrate.edges.get("level_1", [])
    if cat_edges:
        src, dst = [], []
        for e in cat_edges:
            s, d = cat_to_idx[e[0]], cat_to_idx[e[1]]
            src.extend([s, d])
            dst.extend([d, s])
        data["category", "connects", "category"].edge_index = torch.tensor(
            [src, dst], dtype=torch.long
        )

    # Domain-level edges
    domain_edges = substrate.edges.get("level_2", [])
    if domain_edges:
        src, dst = [], []
        for e in domain_edges:
            s, d = domain_to_idx[e[0]], domain_to_idx[e[1]]
            src.extend([s, d])
            dst.extend([d, s])
        data["domain", "connects", "domain"].edge_index = torch.tensor(
            [src, dst], dtype=torch.long
        )

    return data


def build_rgcn_graph(
    substrate: HierarchicalGraph,
    node_features: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build graph for RGCN with edge types.

    Creates a flat graph with all nodes but typed edges based on relationships.

    Edge types:
        0: item-item (same category)
        1: item-item (same domain, different category)
        2: item-category (belongs_to)
        3: category-item (contains)
        4: category-category (same domain)
        5: category-domain (belongs_to)
        6: domain-category (contains)
        7: domain-domain

    Args:
        substrate: HierarchicalGraph instance
        node_features: Optional node features [num_nodes, dim]

    Returns:
        Tuple of:
            - x: Node features [num_nodes, dim]
            - edge_index: Edge indices [2, num_edges]
            - edge_type: Edge type indices [num_edges]
            - num_relations: Number of edge types
    """
    num_nodes = substrate.num_nodes

    # Node features
    if node_features is None:
        x = torch.eye(num_nodes, dtype=torch.float32)
    else:
        x = node_features

    src_list, dst_list, type_list = [], [], []

    # Helper to get node indices
    def get_idx(node_id: str) -> int:
        return substrate.encode_node(node_id)

    # Item-item edges
    for edge in substrate.edges.get("level_0", []):
        src_id, dst_id = edge[0], edge[1]
        src_idx, dst_idx = get_idx(src_id), get_idx(dst_id)

        # Determine edge type based on category relationship
        if substrate.are_same_category(src_id, dst_id):
            edge_type = 0  # same category
        else:
            edge_type = 1  # same domain, different category

        # Bidirectional
        src_list.extend([src_idx, dst_idx])
        dst_list.extend([dst_idx, src_idx])
        type_list.extend([edge_type, edge_type])

    # Item -> Category edges
    for item_id in substrate.nodes["level_0"]:
        cat_id = substrate.get_category(item_id)
        if cat_id:
            item_idx, cat_idx = get_idx(item_id), get_idx(cat_id)
            src_list.extend([item_idx, cat_idx])
            dst_list.extend([cat_idx, item_idx])
            type_list.extend([2, 3])  # belongs_to, contains

    # Category-category edges
    for edge in substrate.edges.get("level_1", []):
        src_idx, dst_idx = get_idx(edge[0]), get_idx(edge[1])
        src_list.extend([src_idx, dst_idx])
        dst_list.extend([dst_idx, src_idx])
        type_list.extend([4, 4])

    # Category -> Domain edges
    for cat_id in substrate.nodes["level_1"]:
        domain_id = substrate.get_parent(cat_id)
        if domain_id:
            cat_idx, domain_idx = get_idx(cat_id), get_idx(domain_id)
            src_list.extend([cat_idx, domain_idx])
            dst_list.extend([domain_idx, cat_idx])
            type_list.extend([5, 6])  # belongs_to, contains

    # Domain-domain edges
    for edge in substrate.edges.get("level_2", []):
        src_idx, dst_idx = get_idx(edge[0]), get_idx(edge[1])
        src_list.extend([src_idx, dst_idx])
        dst_list.extend([dst_idx, src_idx])
        type_list.extend([7, 7])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_type = torch.tensor(type_list, dtype=torch.long)
    num_relations = 8

    return x, edge_index, edge_type, num_relations


def build_session_graph(
    node_ids: torch.Tensor,
    lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build session graphs from trajectory batch (for SR-GNN style models).

    Creates directed graphs where edges represent consecutive visits.

    Args:
        node_ids: Padded node IDs [B, T]
        lengths: Actual sequence lengths [B]

    Returns:
        Tuple of:
            - edge_index: Edge indices [2, total_edges]
            - edge_weight: Edge weights (visit counts) [total_edges]
            - batch: Batch assignment for each node [total_nodes]
    """
    batch_size, max_len = node_ids.shape
    device = node_ids.device

    all_src, all_dst = [], []
    all_batch = []
    node_offset = 0

    for b in range(batch_size):
        seq_len = lengths[b].item()
        seq = node_ids[b, :seq_len]

        # Create unique node mapping for this session
        unique_nodes = seq.unique()
        num_unique = len(unique_nodes)

        # Map original node IDs to local indices
        node_map = {n.item(): i + node_offset for i, n in enumerate(unique_nodes)}

        # Create edges (consecutive transitions)
        for t in range(seq_len - 1):
            src = node_map[seq[t].item()]
            dst = node_map[seq[t + 1].item()]
            all_src.append(src)
            all_dst.append(dst)

        # Batch assignment
        all_batch.extend([b] * num_unique)
        node_offset += num_unique

    if not all_src:
        # Handle empty case
        return (
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros(0, dtype=torch.float32, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
        )

    edge_index = torch.tensor([all_src, all_dst], dtype=torch.long, device=device)

    # Compute edge weights (count duplicate edges)
    # For simplicity, we'll use weight=1 for now
    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=device)

    batch = torch.tensor(all_batch, dtype=torch.long, device=device)

    return edge_index, edge_weight, batch
