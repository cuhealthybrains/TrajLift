"""Diffusion-based trajectory lifter using multi-scale spectral graph diffusion.

This module implements trajectory encoding via heat diffusion on the hierarchical graph:
1. One-hot encode trajectory to [B, T, N]
2. Transform to spectral domain: X_spectral = X @ U
3. Apply multi-scale heat kernels: exp(-tau_k * Lambda)
4. Transform back and concatenate scales

Multi-scale diffusion times (micro/meso/macro) automatically discover hierarchy:
- tau_micro ≈ 0.1: energy stays within immediate neighborhood
- tau_meso ≈ 1.0: energy equilibrates within category
- tau_macro ≈ 10.0: energy spreads across categories within domain

The spectral gap in the ultrametric-weighted Laplacian creates natural
separation between these diffusion regimes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List

from src.data.structures import HierarchicalGraph
from .trajectory_graph import TrajectoryGraph
from .spectral_substrate_encoder import SpectralSubstrateEncoder


class DiffusionLifter(nn.Module):
    """Trajectory lifter using multi-scale spectral graph diffusion.

    Takes one-hot encoded trajectories and applies heat diffusion at multiple
    time scales to capture hierarchical structure. The output is a TrajectoryGraph
    with diffused position embeddings that encode local and global context.

    Args:
        substrate: HierarchicalGraph instance
        substrate_encoder: SpectralSubstrateEncoder for spectral operators
        hidden_dim: Output hidden dimension
        num_scales: Number of diffusion scales (default: 3 for micro/meso/macro)
        time_modulated: If True, modulate diffusion times by inter-event latency
        dropout: Dropout rate applied before projection
        latency_max: Maximum latency for clipping (default: 20.0 seconds)
        use_log_time: If True, apply log(1+t) transform to time; if False, use raw time
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        substrate_encoder: SpectralSubstrateEncoder,
        hidden_dim: int = 128,
        num_scales: int = 3,
        time_modulated: bool = True,
        dropout: float = 0.1,
        latency_max: float = 20.0,
        use_log_time: bool = True,
    ):
        super().__init__()

        self.substrate = substrate
        self.substrate_encoder = substrate_encoder
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        self.time_modulated = time_modulated
        self.use_log_time = use_log_time

        num_items = len(substrate.nodes["level_0"])  # 16
        self.num_items = num_items

        # Build item-to-index mapping
        self.item_to_idx = {
            node: i for i, node in enumerate(substrate.nodes["level_0"])
        }

        # Learnable diffusion times (parameterized via softplus for positivity)
        # Initialize: micro ~ 0.1, meso ~ 1.0, macro ~ 10.0
        # softplus(x) = log(1 + exp(x))
        # softplus(-2) ≈ 0.13, softplus(0) ≈ 0.69, softplus(2.3) ≈ 2.3
        # We want: softplus(beta_k) * scale -> desired tau
        # Using direct parameterization: tau_k = softplus(log_tau_k)
        init_log_tau = torch.tensor([-2.0, 0.0, 2.3])[:num_scales]
        self.log_tau = nn.Parameter(init_log_tau)

        # Optional latency modulation
        if time_modulated:
            # Initialize gamma=0.1 so modulation is moderate
            # With latency in [0, ~3] after log transform, gamma*latency ~ [0, 0.3]
            self.latency_scale = nn.Parameter(torch.full((num_scales,), 0.1))

        # Latency clipping threshold, in seconds
        self.register_buffer("latency_max", torch.tensor(latency_max))

        # Dropout BEFORE projection to preserve structural info
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # Output projection: [num_scales * N] -> [hidden_dim]
        self.output_proj = nn.Linear(num_scales * num_items, hidden_dim)

        # Output dimension (for interface compatibility)
        self.output_dim = hidden_dim

    def forward(
        self,
        node_embeddings: Dict[int, torch.Tensor],  # Unused, for interface
        batch: Dict[str, torch.Tensor],
    ) -> Dict[int, TrajectoryGraph]:
        """Apply spectral diffusion to trajectories.

        Args:
            node_embeddings: Ignored (kept for interface compatibility with TrajectoryLifter)
            batch: Dict with:
                - 'node_ids': LongTensor [B, T] - item-level node indices
                - 'deltas': FloatTensor [B, T-1] - time deltas
                - 'lengths': LongTensor [B] - sequence lengths

        Returns:
            Dict with single key 0 mapping to TrajectoryGraph
            (spectral mode operates at item-level only, hierarchy is in the kernel)
        """
        node_ids = batch["node_ids"]  # [B, T]
        deltas = batch["deltas"]      # [B, T-1]
        lengths = batch["lengths"]    # [B]

        B, T = node_ids.shape
        device = node_ids.device
        N = self.num_items

        # Get spectral operators from substrate encoder
        U, Lambda = self.substrate_encoder.get_spectral_operators()
        U = U.to(device)
        Lambda = Lambda.to(device)

        # One-hot encoding: [B, T, N]
        # Clamp node_ids to valid range to avoid index errors
        node_ids_clamped = node_ids.clamp(0, N - 1)
        X = F.one_hot(node_ids_clamped, num_classes=N).float()

        # Project to spectral domain: [B, T, N]
        # X_spectral[b, t, :] = X[b, t, :] @ U
        X_spectral = X @ U

        # Compute base diffusion times: tau_k = softplus(log_tau_k)
        tau_base = F.softplus(self.log_tau)  # [num_scales]

        # Prepare latency modulation if enabled
        if self.time_modulated:
            # Pad deltas: position 0 gets latency 0 (no prior transition)
            deltas_padded = F.pad(deltas, (1, 0), value=0.0)[:, :T]  # [B, T]
            # Clip to max latency
            deltas_clipped = deltas_padded.clamp(max=self.latency_max)

            if self.use_log_time:
                # Log transform: log(1 + t) compresses [0, 20+] to [0, ~3]
                deltas_processed = torch.log1p(deltas_clipped)
            else:
                # Raw time: normalize by latency_max to get [0, 1] range
                deltas_processed = deltas_clipped / self.latency_max

        # Multi-scale diffusion
        diffused_scales = []
        for k in range(self.num_scales):
            tau_k = tau_base[k]

            if self.time_modulated:
                # Modulate by latency: tau = tau_base * (1 + gamma * latency)
                # gamma_k is per-scale learnable
                tau = tau_k * (1.0 + self.latency_scale[k] * deltas_processed)
                tau = tau.unsqueeze(-1)  # [B, T, 1]
            else:
                tau = tau_k  # scalar

            # Heat kernel: exp(-tau * Lambda)
            # Lambda: [N], tau: [B, T, 1] or scalar
            kernel = torch.exp(-tau * Lambda)  # [B, T, N] or [N]

            # Filter in spectral domain
            X_filtered = X_spectral * kernel  # [B, T, N]

            # Transform back to node domain: [B, T, N]
            Z_k = X_filtered @ U.T

            # Pure additive residual for micro scale (k=0)
            # This handles numerical precision when tau≈0: U @ U^T should be I,
            # but floating-point errors can accumulate. Adding X directly ensures
            # the original signal is preserved.
            if k == 0:  # micro scale
                Z_k = X + Z_k  # Simple additive residual

            diffused_scales.append(Z_k)

        # Concatenate scales: [B, T, num_scales * N]
        Z_concat = torch.cat(diffused_scales, dim=-1)

        # Dropout BEFORE projection to preserve structural info in final embedding
        if self.dropout is not None:
            Z_concat = self.dropout(Z_concat)

        # Project to hidden_dim: [B, T, hidden_dim]
        position_emb = self.output_proj(Z_concat)

        # Build TrajectoryGraph (sequence view only, graph view is minimal)
        graph = self._build_trajectory_graph(node_ids, lengths, position_emb)

        # Return single-level output (spectral mode encodes hierarchy in kernel)
        return {0: graph}

    def _build_trajectory_graph(
        self,
        node_ids: torch.Tensor,
        lengths: torch.Tensor,
        position_emb: torch.Tensor,
    ) -> TrajectoryGraph:
        """Build TrajectoryGraph with diffused embeddings.

        Creates a minimal TrajectoryGraph with sequence view populated.
        Graph view is minimal since we don't use GNN-based seq_encoder
        with spectral diffusion.
        """
        B, T = node_ids.shape
        device = node_ids.device

        # Create padding mask
        mask = self._create_mask(lengths, T, device)

        # Minimal graph view (for interface compatibility)
        return TrajectoryGraph(
            unique_nodes=node_ids,  # Use original node_ids
            node_features=position_emb,  # Diffused embeddings
            node_mask=mask,
            edge_index=torch.zeros((2, 0), dtype=torch.long, device=device),
            edge_attr=torch.zeros(0, dtype=torch.float, device=device),
            edge_batch=torch.zeros(0, dtype=torch.long, device=device),
            in_degree=torch.zeros(B, T, dtype=torch.long, device=device),
            out_degree=torch.zeros(B, T, dtype=torch.long, device=device),
            node_counts=[T] * B,  # Each sample has T "nodes" in sequence view
            distances=None,
            # Sequence view (main output)
            position_emb=position_emb,
            lengths=lengths,
        )

    def _create_mask(
        self,
        lengths: torch.Tensor,
        max_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Create padding mask from lengths.

        Returns:
            mask: [B, max_len] where True indicates valid positions
        """
        arange = torch.arange(max_len, device=device)
        return arange.unsqueeze(0) < lengths.unsqueeze(1)

    def get_diffusion_times(self) -> Dict[str, float]:
        """Get current diffusion times (for logging/analysis).

        Returns:
            Dict mapping scale name to diffusion time tau_k
        """
        tau = F.softplus(self.log_tau)
        names = ["micro", "meso", "macro"][:self.num_scales]
        return {name: tau[i].item() for i, name in enumerate(names)}

    def get_latency_scales(self) -> Optional[Dict[str, float]]:
        """Get latency modulation scales (for logging/analysis).

        Returns:
            Dict mapping scale name to gamma_k, or None if time_modulated=False
        """
        if not self.time_modulated:
            return None
        names = ["micro", "meso", "macro"][:self.num_scales]
        return {name: self.latency_scale[i].item() for i, name in enumerate(names)}


class DiffusionLifterWithTimeResidual(nn.Module):
    """Diffusion lifter with explicit time residual output.

    For each scale k (micro, meso, macro):
        Z_mod_k   = Diffuse(X, τ_mod_k)      # [B, T, N] time-modulated
        Z_base_k  = Diffuse(X, τ_base_k)     # [B, T, N] fixed tau (no time mod)
        Z_time_k  = Z_mod_k - Z_base_k       # [B, T, N] time residual
        Z_k       = [Z_mod_k || Z_time_k]    # [B, T, 2N] per-scale output

    Identity Highway Residual fusion:
        H0 = Z_micro                         # [B, T, 2N] - micro as main highway
        H1 = H0 + gate1 × Z_meso             # [B, T, 2N] - add meso context
        Z  = H1 + gate2 × Z_macro            # [B, T, 2N] - add macro context
        → project → [B, T, hidden_dim]

    Key insight: Z_time = Z_mod - Z_base isolates the pure time component,
    achieving ~100% accuracy on timing classification when the node signal
    (~7% SNR) drowns out the time signal in Z_mod alone.

    Args:
        substrate: HierarchicalGraph instance
        substrate_encoder: SpectralSubstrateEncoder for spectral operators
        hidden_dim: Output hidden dimension
        num_scales: Number of diffusion scales (default: 3)
        time_modulated: Must be True (required for time residual)
        dropout: Dropout rate
        latency_max: Maximum latency for clipping
        use_log_time: If True, apply log(1+t) transform to time
        log_tau_init: Initial log tau values (from AdaptiveInitializer)
        time_gamma: Scaling factor for time modulation
        normalize_separately: If True, apply LayerNorm to Z_mod and Z_time separately
            before concatenation. This balances the magnitude of structure and time
            signals when Z_time << Z_mod (default: True).
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        substrate_encoder: SpectralSubstrateEncoder,
        hidden_dim: int = 128,
        num_scales: int = 3,
        time_modulated: bool = True,
        dropout: float = 0.1,
        latency_max: float = 20.0,
        use_log_time: bool = True,
        log_tau_init: Optional[List[float]] = None,
        time_gamma: Optional[float] = None,
        normalize_separately: bool = True,
        scale_fusion_type: str = "gate_residual",
        selected_scales: Optional[List[int]] = None,
    ):
        super().__init__()

        if not time_modulated:
            raise ValueError(
                "DiffusionLifterWithTimeResidual requires time_modulated=True"
            )

        self.substrate = substrate
        self.substrate_encoder = substrate_encoder
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        self.time_modulated = time_modulated
        self.use_log_time = use_log_time

        # Scale selection: which canonical scales (0=micro, 1=meso, 2=macro) to use
        if selected_scales is not None:
            self.selected_scales = selected_scales
        else:
            self.selected_scales = list(range(num_scales))  # default: all
        self.num_active_scales = len(self.selected_scales)

        num_items = len(substrate.nodes["level_0"])
        self.num_items = num_items

        # Build item-to-index mapping
        self.item_to_idx = {
            node: i for i, node in enumerate(substrate.nodes["level_0"])
        }

        # Learnable diffusion times: select from canonical values by index
        all_defaults = torch.tensor([-2.0, 0.0, 2.3])
        if log_tau_init is not None:
            all_log_tau = torch.tensor(log_tau_init, dtype=torch.float32)
            init_log_tau = all_log_tau[self.selected_scales]
        else:
            init_log_tau = all_defaults[self.selected_scales]
        self.log_tau = nn.Parameter(init_log_tau)

        # Latency modulation scale (required for time residual)
        if time_gamma is not None:
            self.latency_scale = nn.Parameter(
                torch.full((self.num_active_scales,), time_gamma)
            )
        else:
            self.latency_scale = nn.Parameter(
                torch.full((self.num_active_scales,), 0.1)
            )

        # Latency clipping threshold
        self.register_buffer("latency_max", torch.tensor(latency_max))

        # Separate normalization for Z_mod and Z_time
        # This balances structure and time signals when ||Z_time|| << ||Z_mod||
        self.normalize_separately = normalize_separately
        if normalize_separately:
            self.mod_norm = nn.LayerNorm(num_items)   # for Z_mod [B, T, N]
            self.time_norm = nn.LayerNorm(num_items)  # for Z_time [B, T, N]
        else:
            self.mod_norm = None
            self.time_norm = None

        # Scale fusion type: "gate_residual" (Identity Highway) or "concat"
        self.scale_fusion_type = scale_fusion_type
        if scale_fusion_type == "concat":
            # Concat all active scales then project to 2N
            self.concat_proj = nn.Linear(
                self.num_active_scales * 2 * num_items, 2 * num_items
            )
            self.residual_gates = nn.ModuleList()
        else:
            # Gates for residual fusion: first active scale is highway,
            # each subsequent active scale adds context via gated residual
            self.residual_gates = nn.ModuleList([
                nn.Linear(2 * num_items, 2 * num_items)
                for _ in range(self.num_active_scales - 1)
            ])
            self.concat_proj = None

        # Dropout before projection
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # Output projection: 2N → hidden_dim
        self.output_proj = nn.Linear(2 * num_items, hidden_dim)

        # Output dimension
        self.output_dim = hidden_dim

    def _compute_scale_output(
        self,
        X_spectral: torch.Tensor,
        tau_base: torch.Tensor,
        tau_mod: torch.Tensor,
        U: torch.Tensor,
        Lambda: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [Z_mod || Z_time] for one scale.

        Args:
            X_spectral: [B, T, N] trajectory in spectral domain
            tau_base: scalar or [1] base diffusion time (fixed)
            tau_mod: [B, T, 1] time-modulated diffusion time
            U: [N, N] eigenvector matrix
            Lambda: [N] eigenvalues

        Returns:
            [B, T, 2N] concatenation of Z_mod and Z_time
        """
        # Z_base: fixed tau (no time modulation)
        kernel_base = torch.exp(-tau_base * Lambda)  # [N]
        X_base_filtered = X_spectral * kernel_base  # [B, T, N]
        Z_base = X_base_filtered @ U.T  # [B, T, N]

        # Z_mod: time-modulated tau
        kernel_mod = torch.exp(-tau_mod * Lambda)  # [B, T, N]
        X_mod_filtered = X_spectral * kernel_mod  # [B, T, N]
        Z_mod = X_mod_filtered @ U.T  # [B, T, N]

        # Z_time: pure time component (residual)
        Z_time = Z_mod - Z_base  # [B, T, N]

        # Apply separate normalization if enabled
        # This balances ||Z_mod|| and ||Z_time|| so downstream layers
        # can learn from both signals equally
        if self.mod_norm is not None:
            Z_mod = self.mod_norm(Z_mod)
            Z_time = self.time_norm(Z_time)

        # Concatenate: [B, T, 2N]
        return torch.cat([Z_mod, Z_time], dim=-1)

    def forward(
        self,
        node_embeddings: Dict[int, torch.Tensor],  # Unused, for interface
        batch: Dict[str, torch.Tensor],
    ) -> Dict[int, TrajectoryGraph]:
        """Apply spectral diffusion with time residual to trajectories.

        Args:
            node_embeddings: Ignored (interface compatibility)
            batch: Dict with node_ids, deltas, lengths

        Returns:
            Dict with single key 0 mapping to TrajectoryGraph
        """
        node_ids = batch["node_ids"]  # [B, T]
        deltas = batch["deltas"]      # [B, T-1]
        lengths = batch["lengths"]    # [B]

        B, T = node_ids.shape
        device = node_ids.device
        N = self.num_items

        # Get spectral operators
        U, Lambda = self.substrate_encoder.get_spectral_operators()
        U = U.to(device)
        Lambda = Lambda.to(device)

        # One-hot encoding: [B, T, N]
        node_ids_clamped = node_ids.clamp(0, N - 1)
        X = F.one_hot(node_ids_clamped, num_classes=N).float()

        # Project to spectral domain: [B, T, N]
        X_spectral = X @ U

        # Compute base diffusion times: tau_k = softplus(log_tau_k)
        tau_base = F.softplus(self.log_tau)  # [num_scales]

        # Prepare latency for time modulation
        # Pad deltas: position 0 gets latency 0
        deltas_padded = F.pad(deltas, (1, 0), value=0.0)[:, :T]  # [B, T]
        deltas_clipped = deltas_padded.clamp(max=self.latency_max)

        if self.use_log_time:
            deltas_processed = torch.log1p(deltas_clipped)
        else:
            deltas_processed = deltas_clipped / self.latency_max

        # Compute per-scale outputs [Z_mod || Z_time] for active scales
        scale_outputs = []
        for k in range(self.num_active_scales):
            tau_base_k = tau_base[k]  # scalar
            # Time-modulated tau
            tau_mod_k = tau_base_k * (1.0 + self.latency_scale[k] * deltas_processed)
            tau_mod_k = tau_mod_k.unsqueeze(-1)  # [B, T, 1]

            Z_k = self._compute_scale_output(X_spectral, tau_base_k, tau_mod_k, U, Lambda)
            scale_outputs.append(Z_k)

        # Scale fusion: either concat or gate_residual (Identity Highway)
        if self.scale_fusion_type == "concat":
            # Concat all active scales: [B, T, num_active * 2N] -> [B, T, 2N]
            Z = torch.cat(scale_outputs, dim=-1)
            Z = self.concat_proj(Z)
        else:
            # Identity Highway Residual fusion
            # First active scale is main highway, others add via gated residual
            Z = scale_outputs[0]  # [B, T, 2N]
            for i, gate in enumerate(self.residual_gates):
                Z = Z + torch.sigmoid(gate(Z)) * scale_outputs[i + 1]

        # Dropout before projection
        if self.dropout is not None:
            Z = self.dropout(Z)

        # Project to hidden_dim: [B, T, hidden_dim]
        position_emb = self.output_proj(Z)

        # Build TrajectoryGraph
        graph = self._build_trajectory_graph(node_ids, lengths, position_emb)

        return {0: graph}

    def _build_trajectory_graph(
        self,
        node_ids: torch.Tensor,
        lengths: torch.Tensor,
        position_emb: torch.Tensor,
    ) -> TrajectoryGraph:
        """Build TrajectoryGraph with diffused embeddings."""
        B, T = node_ids.shape
        device = node_ids.device

        mask = self._create_mask(lengths, T, device)

        return TrajectoryGraph(
            unique_nodes=node_ids,
            node_features=position_emb,
            node_mask=mask,
            edge_index=torch.zeros((2, 0), dtype=torch.long, device=device),
            edge_attr=torch.zeros(0, dtype=torch.float, device=device),
            edge_batch=torch.zeros(0, dtype=torch.long, device=device),
            in_degree=torch.zeros(B, T, dtype=torch.long, device=device),
            out_degree=torch.zeros(B, T, dtype=torch.long, device=device),
            node_counts=[T] * B,
            distances=None,
            position_emb=position_emb,
            lengths=lengths,
        )

    def _create_mask(
        self,
        lengths: torch.Tensor,
        max_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Create padding mask from lengths."""
        arange = torch.arange(max_len, device=device)
        return arange.unsqueeze(0) < lengths.unsqueeze(1)

    def get_diffusion_times(self) -> Dict[str, float]:
        """Get current diffusion times."""
        tau = F.softplus(self.log_tau)
        all_names = ["micro", "meso", "macro"]
        return {
            all_names[s]: tau[i].item()
            for i, s in enumerate(self.selected_scales)
        }

    def get_latency_scales(self) -> Dict[str, float]:
        """Get latency modulation scales."""
        all_names = ["micro", "meso", "macro"]
        return {
            all_names[s]: self.latency_scale[i].item()
            for i, s in enumerate(self.selected_scales)
        }


def create_diffusion_lifter(
    substrate: HierarchicalGraph,
    substrate_encoder: SpectralSubstrateEncoder,
    hidden_dim: int = 128,
    num_scales: int = 3,
    time_modulated: bool = True,
    dropout: float = 0.1,
    latency_max: float = 20.0,
    use_log_time: bool = True,
    # Additional parameters (for compatibility with model.py)
    spec_fusion_type: str = "concat",
    spectral_accumulation: str = "none",
    mean_latency: float = 2.5,
    # Adaptive initialization parameters
    time_gamma: Optional[float] = None,
    log_tau_init: Optional[List[float]] = None,
    # Time residual mode (default False for backward compatibility)
    time_residual: bool = False,
    # Separate normalization for Z_mod and Z_time (default True when time_residual=True)
    normalize_separately: bool = True,
    # Scale fusion type: "gate_residual" (Identity Highway) or "concat"
    scale_fusion_type: str = "gate_residual",
    # Scale selection: list of canonical scale indices to use (e.g., [0,2] for micro+macro)
    selected_scales: Optional[List[int]] = None,
) -> nn.Module:
    """Factory function to create diffusion lifter.

    Args:
        substrate: HierarchicalGraph instance
        substrate_encoder: SpectralSubstrateEncoder for spectral operators
        hidden_dim: Output hidden dimension
        num_scales: Number of diffusion scales
        time_modulated: If True, modulate diffusion by latency
        dropout: Dropout rate
        latency_max: Maximum latency for clipping
        use_log_time: If True, apply log(1+t) transform; if False, use normalized raw time
        spec_fusion_type: Fusion type (for compatibility, does not change lifter type)
        spectral_accumulation: Accumulation mode (unused currently)
        mean_latency: Mean latency for normalization (unused currently)
        time_gamma: Adaptive gamma for time modulation (from AdaptiveInitializer)
        log_tau_init: Adaptive log_tau initialization (from AdaptiveInitializer)
        time_residual: If True, use DiffusionLifterWithTimeResidual which outputs
            [Z_mod || Z_time] per scale with Identity Highway fusion.
            Default False for backward compatibility.
        normalize_separately: If True and time_residual=True, apply LayerNorm
            to Z_mod and Z_time separately before concatenation. This balances
            structure and time signals when ||Z_time|| << ||Z_mod||.
            Default True.

    Returns:
        DiffusionLifter or DiffusionLifterWithTimeResidual instance
    """
    if time_residual:
        # Time residual mode - outputs [Z_mod || Z_time] per scale
        return DiffusionLifterWithTimeResidual(
            substrate=substrate,
            substrate_encoder=substrate_encoder,
            hidden_dim=hidden_dim,
            num_scales=num_scales,
            time_modulated=time_modulated,
            dropout=dropout,
            latency_max=latency_max,
            use_log_time=use_log_time,
            log_tau_init=log_tau_init,
            time_gamma=time_gamma,
            normalize_separately=normalize_separately,
            scale_fusion_type=scale_fusion_type,
            selected_scales=selected_scales,
        )
    else:
        # Default: original DiffusionLifter (backward compatible)
        return DiffusionLifter(
            substrate=substrate,
            substrate_encoder=substrate_encoder,
            hidden_dim=hidden_dim,
            num_scales=num_scales,
            time_modulated=time_modulated,
            dropout=dropout,
            latency_max=latency_max,
            use_log_time=use_log_time,
        )
