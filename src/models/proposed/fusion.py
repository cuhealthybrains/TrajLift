"""Hierarchical fusion modules for combining level representations.

This module provides two types of fusion:

1. Level Fusion (time-first mode):
   - Input: {level: [B, D]} - per-level trajectory embeddings
   - Output: [B, D] - fused representation
   - Classes: ConcatFusion, SumFusion, AttentionFusion (also aliased as Level*)

2. Position Fusion (level-first mode):
   - Input: {level: [B, T_level, D]} - per-level position embeddings
   - Output: [B, T_max, D] - fused sequence, [B] - fused lengths
   - Classes: PositionConcatFusion, PositionSumFusion, PositionAttentionFusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class ConcatFusion(nn.Module):
    """Concatenation-based fusion of level representations.

    Concatenates representations from all levels and projects to output dimension.

    Args:
        hidden_dim: Output dimension (default dimension of level representations)
        num_levels: Number of hierarchy levels (default: 3)
        dropout: Dropout rate
        input_dim: Input dimension per level (default: same as hidden_dim)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        dropout: float = 0.1,
        input_dim: int = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels
        self.input_dim = input_dim if input_dim is not None else hidden_dim

        # Project concatenated representation back to hidden_dim
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim * num_levels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self, level_embeddings: Dict[int, torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Fuse level representations via concatenation.

        Args:
            level_embeddings: Dict mapping level (0, 1, 2) to embeddings [B, hidden_dim]

        Returns:
            fused: Fused representation [B, hidden_dim]
            attention_weights: None (no attention in concat fusion)
        """
        # Stack in level order: [B, num_levels, hidden_dim]
        stacked = torch.stack(
            [level_embeddings[i] for i in range(self.num_levels)],
            dim=1
        )
        batch_size = stacked.size(0)

        # Flatten and project: [B, num_levels * hidden_dim] -> [B, hidden_dim]
        concat = stacked.view(batch_size, -1)
        fused = self.proj(concat)

        return fused, None


class SumFusion(nn.Module):
    """Sum-based fusion of level representations.

    Simply sums representations from all levels (with optional learnable weights).

    Args:
        hidden_dim: Output dimension
        num_levels: Number of hierarchy levels (default: 3)
        learnable_weights: Whether to use learnable level weights
        input_dim: Input dimension per level (default: same as hidden_dim)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        learnable_weights: bool = False,
        input_dim: int = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels
        self.learnable_weights = learnable_weights
        self.input_dim = input_dim if input_dim is not None else hidden_dim

        if learnable_weights:
            # Learnable weights for each level
            self.level_weights = nn.Parameter(torch.ones(num_levels))

        # Project to hidden_dim if input_dim differs
        if self.input_dim != hidden_dim:
            self.proj = nn.Linear(self.input_dim, hidden_dim)
        else:
            self.proj = None

    def forward(
        self, level_embeddings: Dict[int, torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Fuse level representations via (weighted) sum.

        Args:
            level_embeddings: Dict mapping level (0, 1, 2) to embeddings [B, input_dim]

        Returns:
            fused: Fused representation [B, hidden_dim]
            attention_weights: Normalized level weights [num_levels] if learnable, else None
        """
        # Stack: [B, num_levels, input_dim]
        stacked = torch.stack(
            [level_embeddings[i] for i in range(self.num_levels)],
            dim=1
        )

        if self.learnable_weights:
            # Normalize weights via softmax
            weights = F.softmax(self.level_weights, dim=0)  # [num_levels]
            # Weighted sum: [B, num_levels, input_dim] * [num_levels, 1, 1]
            fused = (stacked * weights.view(1, -1, 1)).sum(dim=1)
        else:
            # Simple sum
            fused = stacked.sum(dim=1)
            weights = None

        # Project to hidden_dim if needed
        if self.proj is not None:
            fused = self.proj(fused)

        return fused, weights.detach() if weights is not None else None


class GatedFusion(nn.Module):
    """Gated fusion of level representations.

    Uses learnable gates: z = Σ_l (g_l ⊙ z^(l))
    where g_l = σ(W_l * z^(l) + b_l) is element-wise gate.

    Args:
        hidden_dim: Output dimension
        num_levels: Number of hierarchy levels (default: 3)
        dropout: Dropout rate
        input_dim: Input dimension per level (default: same as hidden_dim)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        dropout: float = 0.1,
        input_dim: int = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels
        self.input_dim = input_dim if input_dim is not None else hidden_dim

        # Per-level gate networks (operate on input_dim)
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.input_dim, self.input_dim),
                nn.Sigmoid()
            )
            for _ in range(num_levels)
        ])
        self.dropout = nn.Dropout(dropout)

        # Project to hidden_dim if input_dim differs
        if self.input_dim != hidden_dim:
            self.proj = nn.Linear(self.input_dim, hidden_dim)
        else:
            self.proj = None

    def forward(
        self, level_embeddings: Dict[int, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse level representations via gating.

        Args:
            level_embeddings: Dict mapping level (0, 1, 2) to embeddings [B, input_dim]

        Returns:
            fused: Fused representation [B, hidden_dim]
            gate_summary: Average gate activation per level [B, num_levels]
        """
        gated_outputs = []
        gate_values = []

        for level in range(self.num_levels):
            emb = level_embeddings[level]  # [B, input_dim]
            gate = self.gates[level](emb)  # [B, input_dim]
            gated_outputs.append(gate * emb)
            gate_values.append(gate.mean(dim=-1))  # [B] average gate activation

        # Sum gated outputs
        fused = torch.stack(gated_outputs, dim=0).sum(dim=0)  # [B, input_dim]
        fused = self.dropout(fused)

        # Project to hidden_dim if needed
        if self.proj is not None:
            fused = self.proj(fused)

        # Return gate summary for interpretability
        gate_summary = torch.stack(gate_values, dim=1)  # [B, num_levels]
        return fused, gate_summary


class AttentionFusion(nn.Module):
    """Attention-based fusion of level representations.

    Computes sample-specific attention weights over levels for interpretability.

    Args:
        hidden_dim: Output dimension
        num_levels: Number of hierarchy levels (default: 3)
        dropout: Dropout rate
        input_dim: Input dimension per level (default: same as hidden_dim)
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        dropout: float = 0.1,
        input_dim: int = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels
        self.input_dim = input_dim if input_dim is not None else hidden_dim

        # Query projection (from mean of levels)
        self.query_proj = nn.Linear(self.input_dim, hidden_dim)

        # Key projection (for each level)
        self.key_proj = nn.Linear(self.input_dim, hidden_dim)

        # Value projection (for weighted sum)
        self.value_proj = nn.Linear(self.input_dim, hidden_dim)

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        self.scale = hidden_dim ** 0.5

    def forward(
        self, level_embeddings: Dict[int, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse level representations via attention.

        Args:
            level_embeddings: Dict mapping level (0, 1, 2) to embeddings [B, input_dim]

        Returns:
            fused: Fused representation [B, hidden_dim]
            attention_weights: Per-sample attention weights [B, num_levels]
        """
        # Stack: [B, num_levels, input_dim]
        stacked = torch.stack(
            [level_embeddings[i] for i in range(self.num_levels)],
            dim=1
        )
        batch_size = stacked.size(0)

        # Compute query from mean of all levels
        mean_repr = stacked.mean(dim=1)  # [B, input_dim]
        query = self.query_proj(mean_repr)  # [B, hidden_dim]

        # Compute keys for each level
        keys = self.key_proj(stacked)  # [B, num_levels, hidden_dim]

        # Compute values for each level
        values = self.value_proj(stacked)  # [B, num_levels, hidden_dim]

        # Attention scores: [B, num_levels]
        # query: [B, hidden_dim] -> [B, 1, hidden_dim]
        # keys: [B, num_levels, hidden_dim]
        scores = torch.bmm(
            query.unsqueeze(1),  # [B, 1, hidden_dim]
            keys.transpose(1, 2)  # [B, hidden_dim, num_levels]
        ).squeeze(1) / self.scale  # [B, num_levels]

        # Attention weights
        attn_weights = F.softmax(scores, dim=-1)  # [B, num_levels]

        # Weighted combination of values
        # attn_weights: [B, num_levels] -> [B, num_levels, 1]
        weighted = values * attn_weights.unsqueeze(-1)  # [B, num_levels, hidden_dim]
        fused = weighted.sum(dim=1)  # [B, hidden_dim]

        # Output projection
        fused = self.out_proj(fused)

        return fused, attn_weights


# Aliases for clarity (Level* = original names for time-first fusion)
LevelConcatFusion = ConcatFusion
LevelSumFusion = SumFusion
LevelGatedFusion = GatedFusion
LevelAttentionFusion = AttentionFusion


def create_fusion(
    fusion_type: str,
    hidden_dim: int,
    num_levels: int = 3,
    dropout: float = 0.1,
    input_dim: int = None,
    **kwargs,
) -> nn.Module:
    """Factory function to create level fusion module (time-first mode).

    Args:
        fusion_type: Type of fusion ('concat', 'sum', 'gated', 'attention')
        hidden_dim: Output dimension
        num_levels: Number of hierarchy levels
        dropout: Dropout rate
        input_dim: Input dimension per level (default: same as hidden_dim)
        **kwargs: Additional arguments for specific fusion types

    Returns:
        Fusion module
    """
    fusion_type = fusion_type.lower()

    if fusion_type == "concat":
        return ConcatFusion(hidden_dim, num_levels, dropout, input_dim)
    elif fusion_type == "sum":
        learnable = kwargs.get("learnable_weights", False)
        return SumFusion(hidden_dim, num_levels, learnable, input_dim)
    elif fusion_type == "gated":
        return GatedFusion(hidden_dim, num_levels, dropout, input_dim)
    elif fusion_type == "attention":
        return AttentionFusion(hidden_dim, num_levels, dropout, input_dim)
    else:
        raise ValueError(
            f"Unknown fusion type: {fusion_type}. "
            f"Available: concat, sum, gated, attention"
        )


# Alias for backward compatibility
create_level_fusion = create_fusion


# =============================================================================
# Position Fusion (level-first mode)
# =============================================================================


class PositionConcatFusion(nn.Module):
    """Concatenation-based fusion across levels at each position.

    For level-first fusion: fuse level information before sequence encoding.

    Args:
        hidden_dim: Dimension of position embeddings at each level
        num_levels: Number of hierarchy levels (default: 3)
        dropout: Dropout rate
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels

        # Project concatenated representation back to hidden_dim
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * num_levels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        position_embeddings: Dict[int, torch.Tensor],
        lengths: Dict[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse position embeddings across levels via concatenation.

        Args:
            position_embeddings: Dict mapping level to position embeddings
                - level: [B, T_level, D]
            lengths: Dict mapping level to sequence lengths
                - level: [B]

        Returns:
            fused_seq: Fused sequence [B, T_max, hidden_dim]
            fused_lengths: Fused sequence lengths [B]
        """
        batch_size = position_embeddings[0].size(0)
        device = position_embeddings[0].device

        # Find max sequence length across all levels
        max_lens = [position_embeddings[i].size(1) for i in range(self.num_levels)]
        T_max = max(max_lens)

        # Pad each level to T_max
        padded = []
        for level in range(self.num_levels):
            emb = position_embeddings[level]  # [B, T_level, D]
            T_level = emb.size(1)
            if T_level < T_max:
                pad = torch.zeros(
                    batch_size, T_max - T_level, self.hidden_dim,
                    device=device, dtype=emb.dtype
                )
                emb = torch.cat([emb, pad], dim=1)
            padded.append(emb)

        # Stack and concatenate: [B, T_max, num_levels * D]
        concat = torch.cat(padded, dim=-1)

        # Project: [B, T_max, D]
        fused_seq = self.proj(concat)

        # Fused lengths = max length across levels for each sample
        fused_lengths = torch.stack(
            [lengths[i] for i in range(self.num_levels)], dim=1
        ).max(dim=1).values

        return fused_seq, fused_lengths


class PositionSumFusion(nn.Module):
    """Sum-based fusion across levels at each position.

    Args:
        hidden_dim: Dimension of position embeddings at each level
        num_levels: Number of hierarchy levels (default: 3)
        learnable_weights: Whether to use learnable level weights
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        learnable_weights: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels
        self.learnable_weights = learnable_weights

        if learnable_weights:
            self.level_weights = nn.Parameter(torch.ones(num_levels))

    def forward(
        self,
        position_embeddings: Dict[int, torch.Tensor],
        lengths: Dict[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse position embeddings across levels via (weighted) sum.

        Args:
            position_embeddings: Dict mapping level to position embeddings
                - level: [B, T_level, D]
            lengths: Dict mapping level to sequence lengths
                - level: [B]

        Returns:
            fused_seq: Fused sequence [B, T_max, hidden_dim]
            fused_lengths: Fused sequence lengths [B]
        """
        batch_size = position_embeddings[0].size(0)
        device = position_embeddings[0].device

        # Find max sequence length
        max_lens = [position_embeddings[i].size(1) for i in range(self.num_levels)]
        T_max = max(max_lens)

        # Pad each level to T_max and create masks
        padded = []
        masks = []
        for level in range(self.num_levels):
            emb = position_embeddings[level]  # [B, T_level, D]
            T_level = emb.size(1)
            level_len = lengths[level]

            # Create mask for valid positions
            positions = torch.arange(T_max, device=device).unsqueeze(0)
            mask = (positions < level_len.unsqueeze(1)).float()  # [B, T_max]

            if T_level < T_max:
                pad = torch.zeros(
                    batch_size, T_max - T_level, self.hidden_dim,
                    device=device, dtype=emb.dtype
                )
                emb = torch.cat([emb, pad], dim=1)

            padded.append(emb)
            masks.append(mask)

        # Stack: [B, T_max, num_levels, D]
        stacked = torch.stack(padded, dim=2)
        mask_stacked = torch.stack(masks, dim=2)  # [B, T_max, num_levels]

        if self.learnable_weights:
            weights = F.softmax(self.level_weights, dim=0)  # [num_levels]
            # Weighted sum with mask: [B, T_max, D]
            weighted = stacked * weights.view(1, 1, -1, 1) * mask_stacked.unsqueeze(-1)
            fused_seq = weighted.sum(dim=2)
        else:
            # Simple sum with mask
            fused_seq = (stacked * mask_stacked.unsqueeze(-1)).sum(dim=2)

        # Fused lengths = max length across levels for each sample
        fused_lengths = torch.stack(
            [lengths[i] for i in range(self.num_levels)], dim=1
        ).max(dim=1).values

        return fused_seq, fused_lengths


class PositionGatedFusion(nn.Module):
    """Gated fusion across levels at each position.

    Uses learnable gates per level: z_t = Σ_l (g_l(z_t^(l)) ⊙ z_t^(l))

    Args:
        hidden_dim: Dimension of position embeddings at each level
        num_levels: Number of hierarchy levels (default: 3)
        dropout: Dropout rate
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels

        # Per-level gate networks
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Sigmoid()
            )
            for _ in range(num_levels)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        position_embeddings: Dict[int, torch.Tensor],
        lengths: Dict[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse position embeddings across levels via gating.

        Args:
            position_embeddings: Dict mapping level to position embeddings
                - level: [B, T_level, D]
            lengths: Dict mapping level to sequence lengths
                - level: [B]

        Returns:
            fused_seq: Fused sequence [B, T_max, hidden_dim]
            fused_lengths: Fused sequence lengths [B]
        """
        batch_size = position_embeddings[0].size(0)
        device = position_embeddings[0].device

        # Find max sequence length
        max_lens = [position_embeddings[i].size(1) for i in range(self.num_levels)]
        T_max = max(max_lens)

        # Pad each level to T_max and create masks
        padded = []
        masks = []
        for level in range(self.num_levels):
            emb = position_embeddings[level]  # [B, T_level, D]
            T_level = emb.size(1)
            level_len = lengths[level]

            # Create mask for valid positions
            positions = torch.arange(T_max, device=device).unsqueeze(0)
            mask = (positions < level_len.unsqueeze(1)).float()  # [B, T_max]

            if T_level < T_max:
                pad = torch.zeros(
                    batch_size, T_max - T_level, self.hidden_dim,
                    device=device, dtype=emb.dtype
                )
                emb = torch.cat([emb, pad], dim=1)

            padded.append(emb)
            masks.append(mask)

        # Compute gated outputs
        gated_outputs = []
        for level in range(self.num_levels):
            emb = padded[level]  # [B, T_max, D]
            mask = masks[level]  # [B, T_max]
            gate = self.gates[level](emb)  # [B, T_max, D]
            gated = gate * emb * mask.unsqueeze(-1)  # Apply mask
            gated_outputs.append(gated)

        # Sum gated outputs
        fused_seq = torch.stack(gated_outputs, dim=0).sum(dim=0)  # [B, T_max, D]
        fused_seq = self.dropout(fused_seq)

        # Fused lengths = max length across levels for each sample
        fused_lengths = torch.stack(
            [lengths[i] for i in range(self.num_levels)], dim=1
        ).max(dim=1).values

        return fused_seq, fused_lengths


class PositionAttentionFusion(nn.Module):
    """Attention-based fusion across levels at each position.

    Computes position-specific attention weights over levels.

    Args:
        hidden_dim: Dimension of position embeddings at each level
        num_levels: Number of hierarchy levels (default: 3)
        dropout: Dropout rate
    """

    def __init__(
        self,
        hidden_dim: int,
        num_levels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_levels = num_levels

        # Query projection (from mean of levels at each position)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)

        # Key projection (for each level)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        self.scale = hidden_dim ** 0.5

    def forward(
        self,
        position_embeddings: Dict[int, torch.Tensor],
        lengths: Dict[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse position embeddings across levels via attention.

        Args:
            position_embeddings: Dict mapping level to position embeddings
                - level: [B, T_level, D]
            lengths: Dict mapping level to sequence lengths
                - level: [B]

        Returns:
            fused_seq: Fused sequence [B, T_max, hidden_dim]
            fused_lengths: Fused sequence lengths [B]
        """
        batch_size = position_embeddings[0].size(0)
        device = position_embeddings[0].device

        # Find max sequence length
        max_lens = [position_embeddings[i].size(1) for i in range(self.num_levels)]
        T_max = max(max_lens)

        # Pad each level to T_max and create masks
        padded = []
        masks = []
        for level in range(self.num_levels):
            emb = position_embeddings[level]  # [B, T_level, D]
            T_level = emb.size(1)
            level_len = lengths[level]

            # Create mask for valid positions
            positions = torch.arange(T_max, device=device).unsqueeze(0)
            mask = (positions < level_len.unsqueeze(1)).float()  # [B, T_max]

            if T_level < T_max:
                pad = torch.zeros(
                    batch_size, T_max - T_level, self.hidden_dim,
                    device=device, dtype=emb.dtype
                )
                emb = torch.cat([emb, pad], dim=1)

            padded.append(emb)
            masks.append(mask)

        # Stack: [B, T_max, num_levels, D]
        stacked = torch.stack(padded, dim=2)
        mask_stacked = torch.stack(masks, dim=2)  # [B, T_max, num_levels]

        # Compute query from mean of levels at each position
        # Mean only over valid levels
        mask_expanded = mask_stacked.unsqueeze(-1)  # [B, T_max, num_levels, 1]
        valid_count = mask_stacked.sum(dim=2, keepdim=True).clamp(min=1)  # [B, T_max, 1]
        mean_repr = (stacked * mask_expanded).sum(dim=2) / valid_count  # [B, T_max, D]
        query = self.query_proj(mean_repr)  # [B, T_max, D]

        # Compute keys for each level
        keys = self.key_proj(stacked)  # [B, T_max, num_levels, D]

        # Attention scores: [B, T_max, num_levels]
        # query: [B, T_max, D] -> [B, T_max, 1, D]
        # keys: [B, T_max, num_levels, D]
        scores = torch.einsum("btd,btld->btl", query, keys) / self.scale

        # Mask out invalid positions
        attn_mask = mask_stacked.clone()
        attn_mask[attn_mask == 0] = float("-inf")
        attn_mask[attn_mask == 1] = 0
        scores = scores + (1 - mask_stacked) * (-1e9)

        # Attention weights
        attn_weights = F.softmax(scores, dim=-1)  # [B, T_max, num_levels]
        attn_weights = attn_weights * mask_stacked  # Zero out invalid

        # Weighted combination
        weighted = stacked * attn_weights.unsqueeze(-1)  # [B, T_max, num_levels, D]
        fused = weighted.sum(dim=2)  # [B, T_max, D]

        # Output projection
        fused_seq = self.out_proj(fused)

        # Fused lengths = max length across levels for each sample
        fused_lengths = torch.stack(
            [lengths[i] for i in range(self.num_levels)], dim=1
        ).max(dim=1).values

        return fused_seq, fused_lengths


def create_position_fusion(
    fusion_type: str,
    hidden_dim: int,
    num_levels: int = 3,
    dropout: float = 0.1,
    **kwargs,
) -> nn.Module:
    """Factory function to create position fusion module (level-first mode).

    Args:
        fusion_type: Type of fusion ('concat', 'sum', 'gated', 'attention')
        hidden_dim: Dimension of position embeddings
        num_levels: Number of hierarchy levels
        dropout: Dropout rate
        **kwargs: Additional arguments for specific fusion types

    Returns:
        Position fusion module
    """
    fusion_type = fusion_type.lower()

    if fusion_type == "concat":
        return PositionConcatFusion(hidden_dim, num_levels, dropout)
    elif fusion_type == "sum":
        learnable = kwargs.get("learnable_weights", False)
        return PositionSumFusion(hidden_dim, num_levels, learnable)
    elif fusion_type == "gated":
        return PositionGatedFusion(hidden_dim, num_levels, dropout)
    elif fusion_type == "attention":
        return PositionAttentionFusion(hidden_dim, num_levels, dropout)
    else:
        raise ValueError(
            f"Unknown position fusion type: {fusion_type}. "
            f"Available: concat, sum, gated, attention"
        )
