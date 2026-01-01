"""Trajectory lifter for hierarchical lifting and TrajectoryGraph construction.

This module handles:
1. Lifting trajectories from item-level to category and domain levels
2. Building TrajectoryGraph objects with both graph and sequence views
3. Applying time encoding to form position embeddings

The lifter outputs TrajectoryGraph objects that can be used by:
- LSTM/Transformer encoders (using sequence view)
- Graphormer/GAT encoders (using graph view)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Union

from ..modules.time import Time2Vec
from src.data.structures import HierarchicalGraph
from .trajectory_graph import TrajectoryGraph, build_trajectory_graph


def lift_trajectory_pointwise(
    node_ids: torch.Tensor,
    deltas: torch.Tensor,
    lengths: torch.Tensor,
    hierarchy_map: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift trajectory to higher level using pointwise mapping.

    Direct mapping preserving sequence length K. Uses raw deltas.

    Args:
        node_ids: Item-level node IDs [B, T]
        deltas: Time deltas [B, T-1]
        lengths: Sequence lengths [B]
        hierarchy_map: Mapping from item index to parent index [num_items]

    Returns:
        lifted_ids: Parent-level node IDs [B, T]
        lifted_deltas: Same as input deltas [B, T-1]
        lifted_lengths: Same as input lengths [B]
    """
    lifted_ids = hierarchy_map[node_ids]  # [B, T]
    return lifted_ids, deltas.clone(), lengths.clone()


def lift_trajectory_coalesced(
    node_ids: torch.Tensor,
    deltas: torch.Tensor,
    lengths: torch.Tensor,
    hierarchy_map: torch.Tensor,
    padding_idx: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift trajectory to higher level with coalescing.

    Merges consecutive same-parent nodes and computes dwell time.

    Args:
        node_ids: Item-level node IDs [B, T]
        deltas: Time deltas [B, T-1]
        lengths: Sequence lengths [B]
        hierarchy_map: Mapping from item index to parent index [num_items]
        padding_idx: Index to use for padding

    Returns:
        lifted_ids: Parent-level node IDs [B, T'] (T' <= T, padded)
        lifted_deltas: Dwell times [B, T'-1]
        lifted_lengths: New sequence lengths [B]
    """
    batch_size, max_len = node_ids.shape
    device = node_ids.device

    all_lifted_ids = []
    all_lifted_deltas = []
    all_lifted_lengths = []

    for b in range(batch_size):
        seq_len = lengths[b].item()
        seq = node_ids[b, :seq_len]
        seq_deltas = deltas[b, :seq_len - 1] if seq_len > 1 else deltas[b, :0]

        # Map to parent level
        parent_seq = hierarchy_map[seq]  # [seq_len]

        # Coalesce consecutive same-parent nodes
        lifted_nodes = []
        dwell_times = []

        current_parent = parent_seq[0].item()
        accumulated_dwell = 0.0

        for t in range(seq_len):
            parent = parent_seq[t].item()

            if t == 0:
                lifted_nodes.append(parent)
            elif parent != current_parent:
                dwell_times.append(accumulated_dwell)
                lifted_nodes.append(parent)
                accumulated_dwell = 0.0
                current_parent = parent

            if t < seq_len - 1:
                accumulated_dwell += seq_deltas[t].item()

        all_lifted_ids.append(torch.tensor(lifted_nodes, dtype=torch.long, device=device))
        all_lifted_deltas.append(torch.tensor(dwell_times, dtype=torch.float, device=device))
        all_lifted_lengths.append(len(lifted_nodes))

    # Pad to max lifted length
    max_lifted_len = max(all_lifted_lengths)

    lifted_ids = torch.full((batch_size, max_lifted_len), padding_idx, dtype=torch.long, device=device)
    lifted_deltas = torch.zeros((batch_size, max(1, max_lifted_len - 1)), dtype=torch.float, device=device)

    for b in range(batch_size):
        lifted_len = all_lifted_lengths[b]
        lifted_ids[b, :lifted_len] = all_lifted_ids[b]
        if lifted_len > 1:
            lifted_deltas[b, :lifted_len - 1] = all_lifted_deltas[b]

    lifted_lengths = torch.tensor(all_lifted_lengths, dtype=torch.long, device=device)

    return lifted_ids, lifted_deltas, lifted_lengths


def lift_trajectory_coalesced_separated(
    node_ids: torch.Tensor,
    deltas: torch.Tensor,
    lengths: torch.Tensor,
    hierarchy_map: torch.Tensor,
    padding_idx: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift trajectory with separate dwell and transition times.

    This version separates two types of time information:
    - dwell_times[i]: Time spent within cluster i (accumulated internal deltas)
    - trans_times[i]: Time to transition from cluster i to cluster i+1

    This separation preserves more information compared to the original version
    which mixed dwell and transition times together.

    Args:
        node_ids: Item-level node IDs [B, T]
        deltas: Time deltas [B, T-1]
        lengths: Sequence lengths [B]
        hierarchy_map: Mapping from item index to parent index [num_items]
        padding_idx: Index to use for padding

    Returns:
        lifted_ids: Parent-level node IDs [B, T'] (T' <= T, padded)
        dwell_times: Time spent within each cluster [B, T']
        trans_times: Transition time between clusters [B, T'-1]
        lifted_lengths: New sequence lengths [B]

    Example:
        For trajectory: [A1, A2, A3, B1, B2] with deltas [0.1, 0.2, 0.5, 0.3]
        Where A1, A2, A3 -> cluster P1 and B1, B2 -> cluster P2

        lifted_ids:  [P1, P2]
        dwell_times: [0.3, 0.3]   # P1: d0+d1=0.3, P2: d3=0.3
        trans_times: [0.5]        # d2=0.5 (transition from P1 to P2)
    """
    batch_size, max_len = node_ids.shape
    device = node_ids.device

    all_lifted_ids = []
    all_dwell_times = []
    all_trans_times = []
    all_lifted_lengths = []

    for b in range(batch_size):
        seq_len = lengths[b].item()
        seq = node_ids[b, :seq_len]
        seq_deltas = deltas[b, :seq_len - 1] if seq_len > 1 else deltas[b, :0]

        # Map to parent level
        parent_seq = hierarchy_map[seq]  # [seq_len]

        # Coalesce consecutive same-parent nodes
        lifted_nodes = []
        dwell_times_list = []
        trans_times_list = []

        current_parent = parent_seq[0].item()
        accumulated_dwell = 0.0

        for t in range(seq_len):
            parent = parent_seq[t].item()

            if t == 0:
                lifted_nodes.append(parent)
            elif parent != current_parent:
                # Cluster transition: save previous cluster's dwell time
                dwell_times_list.append(accumulated_dwell)
                # The last delta before transition is the transition time
                # (already recorded as last_trans below)
                lifted_nodes.append(parent)
                accumulated_dwell = 0.0
                current_parent = parent

            if t < seq_len - 1:
                next_parent = parent_seq[t + 1].item()
                if next_parent == parent:
                    # Within same cluster: accumulate dwell time
                    accumulated_dwell += seq_deltas[t].item()
                else:
                    # Crossing to new cluster: record transition time
                    trans_times_list.append(seq_deltas[t].item())

        # Save the last cluster's dwell time
        dwell_times_list.append(accumulated_dwell)

        all_lifted_ids.append(torch.tensor(lifted_nodes, dtype=torch.long, device=device))
        all_dwell_times.append(torch.tensor(dwell_times_list, dtype=torch.float, device=device))
        all_trans_times.append(torch.tensor(trans_times_list, dtype=torch.float, device=device))
        all_lifted_lengths.append(len(lifted_nodes))

    # Pad to max lifted length
    max_lifted_len = max(all_lifted_lengths)

    lifted_ids = torch.full((batch_size, max_lifted_len), padding_idx, dtype=torch.long, device=device)
    dwell_times = torch.zeros((batch_size, max_lifted_len), dtype=torch.float, device=device)
    trans_times = torch.zeros((batch_size, max(1, max_lifted_len - 1)), dtype=torch.float, device=device)

    for b in range(batch_size):
        lifted_len = all_lifted_lengths[b]
        lifted_ids[b, :lifted_len] = all_lifted_ids[b]
        dwell_times[b, :lifted_len] = all_dwell_times[b]
        if lifted_len > 1 and len(all_trans_times[b]) > 0:
            trans_times[b, :lifted_len - 1] = all_trans_times[b]

    lifted_lengths = torch.tensor(all_lifted_lengths, dtype=torch.long, device=device)

    return lifted_ids, dwell_times, trans_times, lifted_lengths


class TrajectoryLifter(nn.Module):
    """Lift trajectories to each hierarchy level and build TrajectoryGraph objects.

    This module:
    1. Builds hierarchy mappings (item->cat, cat->domain, item->domain)
    2. Lifts trajectories using pointwise or coalesced mode
    3. Builds TrajectoryGraph objects with both graph and sequence views

    The output TrajectoryGraph contains:
    - Graph view: unique nodes, edges, degrees, distances (for GNN encoders)
    - Sequence view: position embeddings (for LSTM/Transformer encoders)

    Args:
        substrate: HierarchicalGraph instance
        hidden_dim: Hidden dimension from node embeddings
        time_dim: Time2Vec embedding dimension (0 to disable)
        lifting_mode: 'pointwise' or 'coalesced'
        compute_distances: Whether to compute shortest path distances for graph view
        embed_dropout: Dropout rate for position embeddings (0 to disable, default: 0)
        new_time: If True, use separated dwell/transition time encoding (default: False)
        fused_projection: If True, concat(node_emb, dwell_emb, trans_emb) and project
                          to hidden_dim in one step. Only works with new_time=True.
                          Output position_emb will be [B, T, hidden_dim] instead of
                          [B, T, hidden_dim + time_dim]. (default: False)
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        hidden_dim: int = 128,
        time_dim: int = 16,
        lifting_mode: str = "coalesced",
        compute_distances: bool = False,
        embed_dropout: float = 0.0,
        new_time: bool = False,
        fused_projection: bool = False,
    ):
        super().__init__()

        self.substrate = substrate
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.lifting_mode = lifting_mode.lower()
        self.compute_distances = compute_distances
        self.new_time = new_time
        self.fused_projection = fused_projection

        # Build hierarchy mappings
        self._build_hierarchy_tensors()

        # Time encoding
        if time_dim > 0:
            self.time_encoding = Time2Vec(time_dim)
        else:
            self.time_encoding = None

        # New time mode: learnable [no_time] embedding
        if new_time and time_dim > 0:
            # Learnable embedding for position 0 where no transition exists
            self.no_time_embedding = nn.Parameter(torch.zeros(time_dim))
            nn.init.normal_(self.no_time_embedding, std=0.02)

            if fused_projection:
                # Fused projection: concat(node_emb, dwell_emb, trans_emb) -> hidden_dim
                # Input: hidden_dim + 2*time_dim, Output: hidden_dim
                self.input_proj = nn.Linear(hidden_dim + 2 * time_dim, hidden_dim)
                self.time_fusion = None  # Not needed in fused mode
            else:
                # Original design: separate time fusion then concat
                self.time_fusion = nn.Linear(2 * time_dim, time_dim)
                self.input_proj = None
        else:
            self.no_time_embedding = None
            self.time_fusion = None
            self.input_proj = None

        # Optional dropout for position embeddings
        if embed_dropout > 0:
            self.embed_dropout = nn.Dropout(embed_dropout)
        else:
            self.embed_dropout = None

        # Output dimension depends on fused_projection mode
        if fused_projection and new_time and time_dim > 0:
            self.output_dim = hidden_dim  # Already projected to hidden_dim
        else:
            self.output_dim = hidden_dim + (time_dim if time_dim > 0 else 0)

    def _build_hierarchy_tensors(self):
        """Build hierarchy lookup tensors."""
        item_nodes = self.substrate.nodes.get("level_0", [])
        cat_nodes = self.substrate.nodes.get("level_1", [])
        domain_nodes = self.substrate.nodes.get("level_2", [])

        cat_to_idx = {n: i for i, n in enumerate(cat_nodes)}
        domain_to_idx = {n: i for i, n in enumerate(domain_nodes)}

        # Item index -> category index
        item_to_cat = []
        for item in item_nodes:
            cat = self.substrate.get_category(item)
            item_to_cat.append(cat_to_idx[cat] if cat else 0)
        self.register_buffer("item_to_cat", torch.tensor(item_to_cat, dtype=torch.long))

        # Item index -> domain index
        item_to_domain = []
        for item in item_nodes:
            domain = self.substrate.get_domain(item)
            item_to_domain.append(domain_to_idx[domain] if domain else 0)
        self.register_buffer("item_to_domain", torch.tensor(item_to_domain, dtype=torch.long))

        # Category index -> domain index
        cat_to_domain = []
        for cat in cat_nodes:
            domain = self.substrate.get_parent(cat)
            cat_to_domain.append(domain_to_idx[domain] if domain else 0)
        self.register_buffer("cat_to_domain", torch.tensor(cat_to_domain, dtype=torch.long))

        # Store counts
        self.num_items = len(item_nodes)
        self.num_categories = len(cat_nodes)
        self.num_domains = len(domain_nodes)

    def forward(
        self,
        node_embeddings: Dict[int, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[int, TrajectoryGraph]:
        """Lift trajectories and build TrajectoryGraph at all levels.

        Args:
            node_embeddings: Dict from SubstrateEncoder
                - 0: [num_items, hidden_dim]
                - 1: [num_categories, hidden_dim]
                - 2: [num_domains, hidden_dim]
            batch: Dictionary containing:
                - 'node_ids': LongTensor [B, T] - item-level node indices
                - 'deltas': FloatTensor [B, T-1] - time deltas
                - 'lengths': LongTensor [B] - sequence lengths

        Returns:
            graphs: Dict mapping level (0, 1, 2) to TrajectoryGraph
        """
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]

        graphs = {}

        # Level 0: item-level (no lifting needed, use original deltas)
        if self.new_time and self.fused_projection:
            # For level 0 in fused_projection mode:
            # - dwell_times = 0 (no dwell at item level, just transitions)
            # - trans_times = deltas (original deltas are all transitions)
            batch_size, max_len = node_ids.shape
            device = node_ids.device
            dwell_times_0 = torch.zeros(batch_size, max_len, device=device)
            trans_times_0 = deltas  # [B, T-1]
            graphs[0] = self._build_level_graph_new_time(
                node_ids=node_ids,
                dwell_times=dwell_times_0,
                trans_times=trans_times_0,
                lengths=lengths,
                node_emb=node_embeddings[0],
            )
        else:
            graphs[0] = self._build_level_graph(
                node_ids=node_ids,
                deltas=deltas,
                lengths=lengths,
                node_emb=node_embeddings[0],
            )

        # Level 1: category-level
        if self.lifting_mode == "coalesced":
            if self.new_time:
                # Use separated dwell/transition times
                cat_ids, cat_dwell, cat_trans, cat_lengths = lift_trajectory_coalesced_separated(
                    node_ids, deltas, lengths, self.item_to_cat
                )
                graphs[1] = self._build_level_graph_new_time(
                    node_ids=cat_ids,
                    dwell_times=cat_dwell,
                    trans_times=cat_trans,
                    lengths=cat_lengths,
                    node_emb=node_embeddings[1],
                )
            else:
                cat_ids, cat_deltas, cat_lengths = lift_trajectory_coalesced(
                    node_ids, deltas, lengths, self.item_to_cat
                )
                graphs[1] = self._build_level_graph(
                    node_ids=cat_ids,
                    deltas=cat_deltas,
                    lengths=cat_lengths,
                    node_emb=node_embeddings[1],
                )
        else:
            cat_ids, cat_deltas, cat_lengths = lift_trajectory_pointwise(
                node_ids, deltas, lengths, self.item_to_cat
            )
            graphs[1] = self._build_level_graph(
                node_ids=cat_ids,
                deltas=cat_deltas,
                lengths=cat_lengths,
                node_emb=node_embeddings[1],
            )

        # Level 2: domain-level
        if self.lifting_mode == "coalesced":
            if self.new_time:
                # Get the dwell/trans from level 1 result for further lifting
                # Note: we need to re-lift from cat_ids with their dwell times
                domain_ids, domain_dwell, domain_trans, domain_lengths = lift_trajectory_coalesced_separated(
                    cat_ids, cat_dwell, cat_lengths, self.cat_to_domain
                )
                graphs[2] = self._build_level_graph_new_time(
                    node_ids=domain_ids,
                    dwell_times=domain_dwell,
                    trans_times=domain_trans,
                    lengths=domain_lengths,
                    node_emb=node_embeddings[2],
                )
            else:
                domain_ids, domain_deltas, domain_lengths = lift_trajectory_coalesced(
                    cat_ids, cat_deltas, cat_lengths, self.cat_to_domain
                )
                graphs[2] = self._build_level_graph(
                    node_ids=domain_ids,
                    deltas=domain_deltas,
                    lengths=domain_lengths,
                    node_emb=node_embeddings[2],
                )
        else:
            domain_ids, domain_deltas, domain_lengths = lift_trajectory_pointwise(
                node_ids, deltas, lengths, self.item_to_domain
            )
            graphs[2] = self._build_level_graph(
                node_ids=domain_ids,
                deltas=domain_deltas,
                lengths=domain_lengths,
                node_emb=node_embeddings[2],
            )

        return graphs

    def _build_level_graph(
        self,
        node_ids: torch.Tensor,
        deltas: torch.Tensor,
        lengths: torch.Tensor,
        node_emb: torch.Tensor,
    ) -> TrajectoryGraph:
        """Build TrajectoryGraph at a single level.

        Args:
            node_ids: Node indices [B, T]
            deltas: Time deltas [B, T-1]
            lengths: Sequence lengths [B]
            node_emb: Node embeddings [num_nodes, hidden_dim]

        Returns:
            TrajectoryGraph with both graph and sequence views
        """
        graph = build_trajectory_graph(
            node_ids=node_ids,
            deltas=deltas,
            lengths=lengths,
            node_embeddings=node_emb,
            time_encoding=self.time_encoding,
            compute_distances=self.compute_distances,
        )

        # Apply dropout to position embeddings if enabled
        if self.embed_dropout is not None:
            graph.position_emb = self.embed_dropout(graph.position_emb)

        return graph

    def _build_level_graph_new_time(
        self,
        node_ids: torch.Tensor,
        dwell_times: torch.Tensor,
        trans_times: torch.Tensor,
        lengths: torch.Tensor,
        node_emb: torch.Tensor,
    ) -> TrajectoryGraph:
        """Build TrajectoryGraph with separated dwell/transition time encoding.

        Args:
            node_ids: Node indices [B, T]
            dwell_times: Time spent within each cluster [B, T]
            trans_times: Transition time between clusters [B, T-1]
            lengths: Sequence lengths [B]
            node_emb: Node embeddings [num_nodes, hidden_dim]

        Returns:
            TrajectoryGraph with both graph and sequence views
        """
        graph = build_trajectory_graph(
            node_ids=node_ids,
            deltas=dwell_times[:, :-1] if dwell_times.size(1) > 1 else dwell_times[:, :0],  # Placeholder for graph view edges
            lengths=lengths,
            node_embeddings=node_emb,
            time_encoding=self.time_encoding,
            compute_distances=self.compute_distances,
            # New time mode parameters
            dwell_times=dwell_times,
            trans_times=trans_times,
            no_time_embedding=self.no_time_embedding,
            time_fusion=self.time_fusion,
            # Fused projection mode
            input_proj=self.input_proj,
        )

        # Apply dropout to position embeddings if enabled
        if self.embed_dropout is not None:
            graph.position_emb = self.embed_dropout(graph.position_emb)

        return graph

    def forward_legacy(
        self,
        node_embeddings: Dict[int, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """Legacy forward method that returns position embeddings and lengths.

        This provides backward compatibility with code that expects the old interface.

        Args:
            node_embeddings: Dict from SubstrateEncoder
            batch: Dictionary containing node_ids, deltas, lengths

        Returns:
            position_emb: Dict mapping level to position embeddings
                - 0: [B, T0, hidden_dim + time_dim]
                - 1: [B, T1, hidden_dim + time_dim]
                - 2: [B, T2, hidden_dim + time_dim]
            lengths: Dict mapping level to sequence lengths
                - 0: [B]
                - 1: [B]
                - 2: [B]
        """
        graphs = self.forward(node_embeddings, batch)

        position_emb = {}
        level_lengths = {}

        for level, graph in graphs.items():
            position_emb[level] = graph.position_emb
            level_lengths[level] = graph.lengths

        return position_emb, level_lengths


def create_trajectory_lifter(
    substrate: HierarchicalGraph,
    hidden_dim: int = 128,
    time_dim: int = 16,
    lifting_mode: str = "coalesced",
    compute_distances: bool = False,
    embed_dropout: float = 0.0,
    new_time: bool = False,
    fused_projection: bool = False,
) -> TrajectoryLifter:
    """Factory function to create trajectory lifter.

    Args:
        substrate: HierarchicalGraph instance
        hidden_dim: Hidden dimension
        time_dim: Time2Vec dimension (0 to disable)
        lifting_mode: 'pointwise' or 'coalesced'
        compute_distances: Whether to compute shortest path distances
        embed_dropout: Dropout rate for position embeddings (default: 0.0)
        new_time: If True, use separated dwell/transition time encoding (default: False)
        fused_projection: If True, use simplified fused projection mode (default: False)
                          Only works when new_time=True.

    Returns:
        TrajectoryLifter instance
    """
    return TrajectoryLifter(
        substrate=substrate,
        hidden_dim=hidden_dim,
        time_dim=time_dim,
        lifting_mode=lifting_mode,
        compute_distances=compute_distances,
        embed_dropout=embed_dropout,
        new_time=new_time,
        fused_projection=fused_projection,
    )
