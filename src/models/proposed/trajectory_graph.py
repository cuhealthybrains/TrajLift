"""Trajectory graph data structure for GNN-based sequence encoders.

This module defines the TrajectoryGraph dataclass which provides both:
1. Graph view: unique nodes, edges, edge features for GNN-based processing
2. Sequence view: position embeddings for LSTM/Transformer processing

The unified structure allows the seq_encoder to choose which view to use
based on the encoder type.
"""

import torch
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class TrajectoryGraph:
    """Graph representation of lifted trajectory at one level.

    This dataclass provides two views of the trajectory:

    Graph View (for GNN encoders like Graphormer, GAT):
        - unique_nodes: Padded unique node IDs in the trajectory
        - node_features: Node embeddings looked up from substrate
        - node_mask: Valid node mask (True = valid)
        - edge_index: Edges in COO format (within local indices)
        - edge_attr: Time deltas on edges
        - edge_batch: Batch index for each edge
        - in_degree, out_degree: For centrality encoding
        - distances: Shortest path distances (for Graphormer spatial encoding)

    Sequence View (for LSTM/Transformer encoders):
        - position_emb: Position embeddings [B, T, D+time_dim]
        - lengths: Sequence lengths [B]

    Attributes:
        # Graph view
        unique_nodes: torch.Tensor  # [B, max_N] padded unique node ids
        node_features: torch.Tensor  # [B, max_N, D] node embeddings
        node_mask: torch.Tensor  # [B, max_N] valid node mask (True = valid)
        edge_index: torch.Tensor  # [2, total_E] edges (local indices)
        edge_attr: torch.Tensor  # [total_E] time deltas
        edge_batch: torch.Tensor  # [total_E] batch index for each edge
        in_degree: torch.Tensor  # [B, max_N] in-degree per node
        out_degree: torch.Tensor  # [B, max_N] out-degree per node
        node_counts: List[int]  # Number of unique nodes per sample
        distances: Optional[torch.Tensor]  # [B, max_N, max_N] shortest paths (optional)

        # Sequence view
        position_emb: torch.Tensor  # [B, T, D+time_dim]
        lengths: torch.Tensor  # [B]
    """

    # Graph view
    unique_nodes: torch.Tensor
    node_features: torch.Tensor
    node_mask: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    edge_batch: torch.Tensor
    in_degree: torch.Tensor
    out_degree: torch.Tensor
    node_counts: List[int]
    distances: Optional[torch.Tensor] = None

    # Sequence view
    position_emb: torch.Tensor = None
    lengths: torch.Tensor = None

    # Spectral accumulation (optional, only for spectral diffusion mode)
    static_repr: Optional[torch.Tensor] = None  # [B, hidden_dim]

    @property
    def batch_size(self) -> int:
        """Return batch size."""
        return self.unique_nodes.size(0)

    @property
    def max_nodes(self) -> int:
        """Return maximum number of unique nodes across batch."""
        return self.unique_nodes.size(1)

    @property
    def hidden_dim(self) -> int:
        """Return node feature dimension."""
        return self.node_features.size(-1)

    @property
    def num_edges(self) -> int:
        """Return total number of edges."""
        return self.edge_index.size(1)

    @property
    def device(self) -> torch.device:
        """Return device of tensors."""
        return self.unique_nodes.device


def build_trajectory_graph(
    node_ids: torch.Tensor,
    deltas: torch.Tensor,
    lengths: torch.Tensor,
    node_embeddings: torch.Tensor,
    time_encoding: Optional[torch.nn.Module] = None,
    compute_distances: bool = False,
    # New time mode parameters (optional)
    dwell_times: Optional[torch.Tensor] = None,
    trans_times: Optional[torch.Tensor] = None,
    no_time_embedding: Optional[torch.Tensor] = None,
    time_fusion: Optional[torch.nn.Module] = None,
    # Fused projection mode (optional)
    input_proj: Optional[torch.nn.Module] = None,
) -> TrajectoryGraph:
    """Build trajectory graph from lifted trajectory data.

    This function constructs both graph view and sequence view from
    the trajectory data.

    Args:
        node_ids: Node indices [B, T] (can be lifted/coalesced)
        deltas: Time deltas [B, T-1]
        lengths: Sequence lengths [B]
        node_embeddings: Node embeddings [num_nodes, D] for lookup
        time_encoding: Optional Time2Vec module for encoding deltas
        compute_distances: Whether to compute shortest path distances
        dwell_times: [B, T] Time spent within each cluster (new_time mode)
        trans_times: [B, T-1] Transition time between clusters (new_time mode)
        no_time_embedding: Learnable embedding for position 0 (new_time mode)
        time_fusion: Linear layer to fuse dwell and trans embeddings (new_time mode)
        input_proj: Linear layer for fused projection mode. If provided, concat
                    (node_emb, dwell_emb, trans_emb) and project to hidden_dim.
                    Mutually exclusive with time_fusion.

    Returns:
        TrajectoryGraph with both graph and sequence views
    """
    batch_size, max_len = node_ids.shape
    device = node_ids.device
    hidden_dim = node_embeddings.size(-1)
    time_dim = time_encoding.embed_dim if time_encoding is not None else 0

    # =========================================================================
    # Build Graph View
    # =========================================================================

    # First pass: find max unique nodes and compute per-sample info
    node_counts = []
    per_sample_unique = []
    per_sample_inverse = []

    for b in range(batch_size):
        seq_len = lengths[b].item()
        seq = node_ids[b, :seq_len]
        unique, inverse = seq.unique(return_inverse=True)
        per_sample_unique.append(unique)
        per_sample_inverse.append(inverse)
        node_counts.append(len(unique))

    max_N = max(node_counts)

    # Initialize batched tensors for graph view
    unique_nodes = torch.zeros(batch_size, max_N, dtype=torch.long, device=device)
    node_features = torch.zeros(batch_size, max_N, hidden_dim, dtype=torch.float, device=device)
    node_mask = torch.zeros(batch_size, max_N, dtype=torch.bool, device=device)
    in_degree = torch.zeros(batch_size, max_N, dtype=torch.long, device=device)
    out_degree = torch.zeros(batch_size, max_N, dtype=torch.long, device=device)

    # Adjacency for distance computation
    if compute_distances:
        adj = torch.zeros(batch_size, max_N, max_N, dtype=torch.bool, device=device)

    # Collect edges
    all_edge_src = []
    all_edge_dst = []
    all_edge_time = []
    all_edge_batch = []

    for b in range(batch_size):
        seq_len = lengths[b].item()
        unique = per_sample_unique[b]
        inverse = per_sample_inverse[b]
        num_unique = len(unique)
        seq_deltas = deltas[b, :seq_len - 1] if seq_len > 1 else None

        # Fill unique nodes and features
        unique_nodes[b, :num_unique] = unique
        node_features[b, :num_unique] = node_embeddings[unique]
        node_mask[b, :num_unique] = True

        # Build edges and degrees
        for t in range(seq_len - 1):
            src = inverse[t].item()
            dst = inverse[t + 1].item()

            out_degree[b, src] += 1
            in_degree[b, dst] += 1

            if compute_distances:
                adj[b, src, dst] = True

            # Collect edge data
            all_edge_src.append(src)
            all_edge_dst.append(dst)
            all_edge_batch.append(b)
            if seq_deltas is not None:
                all_edge_time.append(seq_deltas[t].item())
            else:
                all_edge_time.append(0.0)

    # Stack edge tensors
    if all_edge_src:
        edge_index = torch.tensor(
            [all_edge_src, all_edge_dst], dtype=torch.long, device=device
        )
        edge_attr = torch.tensor(all_edge_time, dtype=torch.float, device=device)
        edge_batch = torch.tensor(all_edge_batch, dtype=torch.long, device=device)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_attr = torch.zeros(0, dtype=torch.float, device=device)
        edge_batch = torch.zeros(0, dtype=torch.long, device=device)

    # Compute distances if needed
    distances = None
    if compute_distances:
        distances = _compute_shortest_paths_batched(adj, node_mask)

    # =========================================================================
    # Build Sequence View
    # =========================================================================

    # Look up node embeddings for sequence
    pos_emb = node_embeddings[node_ids]  # [B, T, D]

    # Check if using fused projection mode (new simplified design)
    use_fused_proj = (
        input_proj is not None
        and dwell_times is not None
        and trans_times is not None
        and no_time_embedding is not None
        and time_encoding is not None
    )

    # Check if using new time mode with separate fusion (original design)
    use_new_time = (
        time_fusion is not None
        and dwell_times is not None
        and trans_times is not None
        and no_time_embedding is not None
        and time_encoding is not None
    )

    if use_fused_proj and max_len > 1:
        # Fused projection mode: concat(node_emb, dwell_emb, trans_emb) -> hidden_dim
        dwell_emb = time_encoding(dwell_times)  # [B, T, time_dim]
        trans_emb = time_encoding(trans_times)  # [B, T-1, time_dim]

        # Pad position 0 with no_time_embedding
        no_time_pad = no_time_embedding.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        trans_emb = torch.cat([no_time_pad, trans_emb], dim=1)  # [B, T, time_dim]

        # Concat all three and project in one step
        combined = torch.cat([pos_emb, dwell_emb, trans_emb], dim=-1)  # [B, T, D+2*time_dim]
        pos_emb = input_proj(combined)  # [B, T, hidden_dim]

    elif use_fused_proj and max_len == 1:
        # Single position case
        dwell_emb = time_encoding(dwell_times)  # [B, 1, time_dim]
        no_time_pad = no_time_embedding.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        combined = torch.cat([pos_emb, dwell_emb, no_time_pad], dim=-1)  # [B, 1, D+2*time_dim]
        pos_emb = input_proj(combined)  # [B, 1, hidden_dim]

    elif use_new_time and max_len > 1:
        # New time mode (original design): encode dwell and transition times separately, then fuse
        dwell_emb = time_encoding(dwell_times)  # [B, T, time_dim]

        # trans_times is [B, T-1], need to shift and pad for position 0
        trans_emb = time_encoding(trans_times)  # [B, T-1, time_dim]

        # Position 0 uses no_time_embedding since there's no prior transition
        no_time_pad = no_time_embedding.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        trans_emb = torch.cat([no_time_pad, trans_emb], dim=1)  # [B, T, time_dim]

        # Concat and fuse: [B, T, 2*time_dim] -> [B, T, time_dim]
        combined = torch.cat([dwell_emb, trans_emb], dim=-1)
        time_emb = time_fusion(combined)  # [B, T, time_dim]

        pos_emb = torch.cat([pos_emb, time_emb], dim=-1)  # [B, T, D+time_dim]

    elif use_new_time and max_len == 1:
        # Single position: just use dwell time with no_time for trans
        dwell_emb = time_encoding(dwell_times)  # [B, 1, time_dim]
        no_time_pad = no_time_embedding.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        combined = torch.cat([dwell_emb, no_time_pad], dim=-1)
        time_emb = time_fusion(combined)  # [B, 1, time_dim]
        pos_emb = torch.cat([pos_emb, time_emb], dim=-1)

    elif time_encoding is not None and max_len > 1:
        # Original time mode: use deltas with zero padding for position 0
        time_emb = time_encoding(deltas)  # [B, T-1, time_dim]
        # Pad first position with zeros
        time_pad = torch.zeros(
            batch_size, 1, time_dim, device=device, dtype=pos_emb.dtype
        )
        time_emb = torch.cat([time_pad, time_emb], dim=1)  # [B, T, time_dim]
        pos_emb = torch.cat([pos_emb, time_emb], dim=-1)  # [B, T, D+time_dim]

    elif time_encoding is not None and max_len == 1:
        time_pad = torch.zeros(
            batch_size, 1, time_dim, device=device, dtype=pos_emb.dtype
        )
        pos_emb = torch.cat([pos_emb, time_pad], dim=-1)

    return TrajectoryGraph(
        # Graph view
        unique_nodes=unique_nodes,
        node_features=node_features,
        node_mask=node_mask,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_batch=edge_batch,
        in_degree=in_degree,
        out_degree=out_degree,
        node_counts=node_counts,
        distances=distances,
        # Sequence view
        position_emb=pos_emb,
        lengths=lengths,
    )


def _compute_shortest_paths_batched(
    adj: torch.Tensor, node_mask: torch.Tensor
) -> torch.Tensor:
    """Compute all-pairs shortest paths using batched Floyd-Warshall.

    Args:
        adj: Adjacency matrix [B, N, N] (True = edge exists)
        node_mask: Valid node mask [B, N]

    Returns:
        distances: Shortest path distances [B, N, N], -1 for unreachable
    """
    B, N, _ = adj.shape
    device = adj.device

    INF = N + 1
    dist = torch.full((B, N, N), INF, dtype=torch.long, device=device)

    # Self-loops have distance 0 (only for valid nodes)
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0).expand(B, -1, -1)
    valid_diag = eye & node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)
    dist[valid_diag] = 0

    # Direct edges have distance 1
    dist[adj] = 1

    # Floyd-Warshall (batched)
    for k in range(N):
        dist_via_k = dist[:, :, k:k+1] + dist[:, k:k+1, :]
        dist = torch.minimum(dist, dist_via_k)

    # Mark unreachable as -1
    dist[dist >= INF] = -1

    # Mark padding nodes as unreachable
    invalid_mask = ~node_mask
    dist[invalid_mask.unsqueeze(-1).expand_as(dist)] = -1
    dist[invalid_mask.unsqueeze(-2).expand_as(dist)] = -1

    return dist
