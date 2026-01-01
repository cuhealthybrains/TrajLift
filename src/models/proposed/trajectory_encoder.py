"""Trajectory encoder with hierarchical lifting and time encoding."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from typing import Dict, List, Optional, Tuple

from ..modules.time import Time2Vec
from ..modules.encoders import LSTMEncoder, TransformerEncoder
from src.data.structures import HierarchicalGraph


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
    # Simple index lookup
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

    # Process each sample (variable output lengths)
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
                # New parent: save accumulated dwell and start new run
                dwell_times.append(accumulated_dwell)
                lifted_nodes.append(parent)
                accumulated_dwell = 0.0
                current_parent = parent

            # Accumulate delta (transition from t to t+1)
            if t < seq_len - 1:
                accumulated_dwell += seq_deltas[t].item()

        # dwell_times now has len(lifted_nodes) - 1 elements
        # (one for each transition between consecutive lifted nodes)
        # No need to append the final accumulated_dwell since there's no
        # transition after the last node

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


class TrajectoryEncoder(nn.Module):
    """Encode trajectories at multiple hierarchy levels.

    Lifts item-level trajectories to category and domain levels,
    applies time encoding, and sequence encoding.

    Args:
        substrate: HierarchicalGraph instance
        hidden_dim: Hidden dimension for output
        time_dim: Time2Vec embedding dimension (0 to disable)
        lifting_mode: 'pointwise' or 'coalesced'
        seq_encoder_type: 'sum_pool', 'mean_pool', 'lstm', 'transformer'
        seq_encoder_layers: Number of layers for lstm/transformer
        dropout: Dropout rate
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        hidden_dim: int = 128,
        time_dim: int = 16,
        lifting_mode: str = "coalesced",
        seq_encoder_type: str = "lstm",
        seq_encoder_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.substrate = substrate
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.lifting_mode = lifting_mode.lower()
        self.seq_encoder_type = seq_encoder_type.lower()

        # Build hierarchy mappings as tensors for efficient GPU lookup
        self._build_hierarchy_tensors()

        # Time encoding (optional)
        if time_dim > 0:
            self.time_encoding = Time2Vec(time_dim)
        else:
            self.time_encoding = None

        # Sequence encoder (shared across all levels)
        # Input dim = hidden_dim (node embedding) + time_dim
        seq_input_dim = hidden_dim + (time_dim if time_dim > 0 else 0)

        if seq_encoder_type == "lstm":
            self.seq_encoder = LSTMEncoder(
                input_dim=seq_input_dim,
                hidden_dim=hidden_dim,
                num_layers=seq_encoder_layers,
                dropout=dropout,
                bidirectional=False,
            )
            self.pool_proj = None
        elif seq_encoder_type == "transformer":
            self.seq_encoder = TransformerEncoder(
                input_dim=seq_input_dim,
                hidden_dim=hidden_dim,
                num_layers=seq_encoder_layers,
                num_heads=4,
                dropout=dropout,
            )
            self.pool_proj = None
        else:
            # sum_pool or mean_pool: need projection to hidden_dim
            self.seq_encoder = None
            if seq_input_dim != hidden_dim:
                self.pool_proj = nn.Linear(seq_input_dim, hidden_dim)
            else:
                self.pool_proj = None

    def _build_hierarchy_tensors(self):
        """Build hierarchy lookup tensors."""
        # Item -> category mapping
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
    ) -> Dict[int, torch.Tensor]:
        """Encode trajectories at all hierarchy levels.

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
            Dict mapping level (0, 1, 2) to trajectory embeddings [B, hidden_dim]
        """
        node_ids = batch["node_ids"]
        deltas = batch["deltas"]
        lengths = batch["lengths"]

        level_embeddings = {}

        # Level 0: item-level (no lifting needed)
        level_embeddings[0] = self._encode_level(
            node_ids=node_ids,
            deltas=deltas,
            lengths=lengths,
            node_emb=node_embeddings[0],
        )

        # Level 1: category-level
        if self.lifting_mode == "coalesced":
            cat_ids, cat_deltas, cat_lengths = lift_trajectory_coalesced(
                node_ids, deltas, lengths, self.item_to_cat
            )
        else:  # pointwise
            cat_ids, cat_deltas, cat_lengths = lift_trajectory_pointwise(
                node_ids, deltas, lengths, self.item_to_cat
            )

        level_embeddings[1] = self._encode_level(
            node_ids=cat_ids,
            deltas=cat_deltas,
            lengths=cat_lengths,
            node_emb=node_embeddings[1],
        )

        # Level 2: domain-level
        if self.lifting_mode == "coalesced":
            # For coalesced, lift from category-level
            domain_ids, domain_deltas, domain_lengths = lift_trajectory_coalesced(
                cat_ids, cat_deltas, cat_lengths, self.cat_to_domain
            )
        else:  # pointwise
            # Direct mapping from items to domains
            domain_ids, domain_deltas, domain_lengths = lift_trajectory_pointwise(
                node_ids, deltas, lengths, self.item_to_domain
            )

        level_embeddings[2] = self._encode_level(
            node_ids=domain_ids,
            deltas=domain_deltas,
            lengths=domain_lengths,
            node_emb=node_embeddings[2],
        )

        return level_embeddings

    def _encode_level(
        self,
        node_ids: torch.Tensor,
        deltas: torch.Tensor,
        lengths: torch.Tensor,
        node_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Encode trajectory at a single level.

        Args:
            node_ids: Node indices [B, T]
            deltas: Time deltas [B, T-1]
            lengths: Sequence lengths [B]
            node_emb: Node embeddings [num_nodes, hidden_dim]

        Returns:
            Trajectory embeddings [B, hidden_dim]
        """
        batch_size, seq_len = node_ids.shape

        # Look up node embeddings
        traj_emb = node_emb[node_ids]  # [B, T, hidden_dim]

        # Add time encoding if available
        if self.time_encoding is not None and seq_len > 1:
            time_emb = self.time_encoding(deltas)  # [B, T-1, time_dim]
            # Pad first position with zeros
            time_pad = torch.zeros(
                batch_size, 1, self.time_dim,
                device=deltas.device, dtype=deltas.dtype
            )
            time_emb = torch.cat([time_pad, time_emb], dim=1)  # [B, T, time_dim]
            traj_emb = torch.cat([traj_emb, time_emb], dim=-1)  # [B, T, hidden_dim + time_dim]
        elif self.time_encoding is not None and seq_len == 1:
            # Single element sequence
            time_pad = torch.zeros(
                batch_size, 1, self.time_dim,
                device=deltas.device, dtype=deltas.dtype
            )
            traj_emb = torch.cat([traj_emb, time_pad], dim=-1)

        # Apply sequence encoder
        if self.seq_encoder is not None:
            # LSTM or Transformer
            _, final = self.seq_encoder(traj_emb, lengths)
            return final
        elif self.seq_encoder_type == "sum_pool":
            pooled = self._sum_pool(traj_emb, lengths)
        else:  # mean_pool
            pooled = self._mean_pool(traj_emb, lengths)

        # Project to hidden_dim if needed (for pooling methods)
        if self.pool_proj is not None:
            pooled = self.pool_proj(pooled)
        return pooled

    def _sum_pool(
        self,
        traj_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Sum pooling over valid positions.

        Args:
            traj_emb: Trajectory embeddings [B, T, D]
            lengths: Sequence lengths [B]

        Returns:
            Pooled embeddings [B, D]
        """
        batch_size, seq_len, dim = traj_emb.shape
        mask = self._create_mask(lengths, seq_len, traj_emb.device)
        mask = mask.unsqueeze(-1).float()  # [B, T, 1]
        return (traj_emb * mask).sum(dim=1)

    def _mean_pool(
        self,
        traj_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Mean pooling over valid positions.

        Args:
            traj_emb: Trajectory embeddings [B, T, D]
            lengths: Sequence lengths [B]

        Returns:
            Pooled embeddings [B, D]
        """
        batch_size, seq_len, dim = traj_emb.shape
        mask = self._create_mask(lengths, seq_len, traj_emb.device)
        mask = mask.unsqueeze(-1).float()  # [B, T, 1]
        sum_emb = (traj_emb * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1)
        return sum_emb / count

    def _create_mask(
        self,
        lengths: torch.Tensor,
        seq_len: int,
        device: torch.device,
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
        lengths_expanded = lengths.unsqueeze(1)
        return positions < lengths_expanded


def create_trajectory_encoder(
    substrate: HierarchicalGraph,
    hidden_dim: int = 128,
    time_dim: int = 16,
    lifting_mode: str = "coalesced",
    seq_encoder_type: str = "lstm",
    seq_encoder_layers: int = 2,
    dropout: float = 0.1,
) -> TrajectoryEncoder:
    """Factory function to create trajectory encoder.

    Args:
        substrate: HierarchicalGraph instance
        hidden_dim: Hidden dimension
        time_dim: Time2Vec dimension (0 to disable)
        lifting_mode: 'pointwise' or 'coalesced'
        seq_encoder_type: 'sum_pool', 'mean_pool', 'lstm', 'transformer'
        seq_encoder_layers: Number of layers for lstm/transformer
        dropout: Dropout rate

    Returns:
        TrajectoryEncoder instance
    """
    return TrajectoryEncoder(
        substrate=substrate,
        hidden_dim=hidden_dim,
        time_dim=time_dim,
        lifting_mode=lifting_mode,
        seq_encoder_type=seq_encoder_type,
        seq_encoder_layers=seq_encoder_layers,
        dropout=dropout,
    )
