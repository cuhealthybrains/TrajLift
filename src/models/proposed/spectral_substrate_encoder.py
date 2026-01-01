"""Spectral substrate encoder with ultrametric-weighted adjacency.

This module implements a substrate encoder that encodes the hierarchical structure
via edge weights in a single item-level adjacency matrix, using ultrametric distance.
All items share a virtual root, creating a 3-level hierarchy:
- LCA = Category (Distance 2): w_sib = 1.0 (siblings)
- LCA = Domain (Distance 4): w_cousin = 0.1 (cousins)
- LCA = Root (Distance 6): w_global = 0.01 (cross-domain)

The spectral gaps between weight levels create distinct diffusion regimes:
- Small tau (~1): energy equilibrates within category
- Medium tau (~10): energy leaks across categories within domain
- Large tau (~100): energy diffuses globally across domains

Key insight: hierarchy is encoded via edge weights, not separate graphs per level.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional

from src.data.structures import HierarchicalGraph


class SpectralSubstrateEncoder(nn.Module):
    """Substrate encoder with ultrametric-weighted adjacency and spectral decomposition.

    The hierarchical structure is encoded in edge weights (3-level hierarchy with virtual root):
    - Sibling edges (same category, LCA distance 2): weight = w_sib
    - Cousin edges (same domain, diff category, LCA distance 4): weight = w_cousin
    - Cross-domain edges (LCA = root, distance 6): weight = w_global

    The spectral decomposition of the normalized Laplacian provides:
    - Eigenvectors U: orthonormal basis for the graph
    - Eigenvalues Lambda: frequencies for diffusion filtering

    Args:
        substrate: HierarchicalGraph instance
        hidden_dim: Output hidden dimension (for node projection)
        learnable_adjacency: If True, learn edge weights; if False, use fixed priors
        w_sib_init: Initial sibling weight (default: 1.0)
        w_cousin_init: Initial cousin weight (default: 0.1)
        w_global_init: Initial cross-domain weight (default: 0.01)
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        hidden_dim: int = 128,
        learnable_adjacency: bool = False,
        w_sib_init: float = 1.0,
        w_cousin_init: float = 0.1,
        w_global_init: float = 0.01,
    ):
        super().__init__()

        self.substrate = substrate
        self.hidden_dim = hidden_dim
        self.learnable_adjacency = learnable_adjacency

        num_items = len(substrate.nodes["level_0"])  # 16 for standard hierarchy
        self.num_items = num_items

        # Pre-compute binary masks for efficient adjacency construction
        self._build_hierarchy_masks(num_items)

        if learnable_adjacency:
            # Learnable parameters with smart initialization
            # Use inverse sigmoid to initialize near the desired values
            # sigmoid(x) = target -> x = log(target / (1 - target))
            # For w_sib_init=0.9: x = log(0.9/0.1) = 2.2
            # For w_cousin_init=0.1: x = log(0.1/0.9) = -2.2
            theta_sib_init = torch.log(
                torch.tensor(w_sib_init / (1 - w_sib_init + 1e-8))
            )
            theta_cousin_init = torch.log(
                torch.tensor(w_cousin_init / (1 - w_cousin_init + 1e-8))
            )
            theta_global_init = torch.log(
                torch.tensor(w_global_init / (1 - w_global_init + 1e-8))
            )
            self.theta_sib = nn.Parameter(torch.tensor(theta_sib_init.item()))
            self.theta_cousin = nn.Parameter(torch.tensor(theta_cousin_init.item()))
            self.theta_global = nn.Parameter(torch.tensor(theta_global_init.item()))
        else:
            # Fixed constants
            self.register_buffer("w_sib", torch.tensor(w_sib_init))
            self.register_buffer("w_cousin", torch.tensor(w_cousin_init))
            self.register_buffer("w_global", torch.tensor(w_global_init))

        # Compute initial spectral decomposition
        self._compute_spectral_decomposition()

        # Node projection: one-hot -> hidden_dim
        # Initialize with eigenvectors to preserve graph geometry
        self.node_proj = nn.Linear(num_items, hidden_dim)
        self._init_node_proj_with_eigenvectors()

    def _init_node_proj_with_eigenvectors(self):
        """Initialize node_proj weights with Laplacian eigenvectors.

        This preserves graph geometry: nodes that are structurally similar
        (siblings) will have similar embeddings, while distant nodes (strangers)
        will have different embeddings.

        The eigenvectors of the normalized Laplacian naturally encode the
        hierarchical structure via the spectral gap.
        """
        # Get eigenvectors: U is [N, N], columns are eigenvectors
        if self.learnable_adjacency:
            U = self._eigenvectors
        else:
            U = self.eigenvectors

        N = U.shape[0]
        H = self.hidden_dim

        with torch.no_grad():
            if H <= N:
                # Use first H eigenvectors (skip the constant eigenvector at index 0)
                # Eigenvectors are sorted by eigenvalue (ascending), so small eigenvalues
                # correspond to smooth/low-frequency functions on the graph
                # We skip index 0 (constant) and use indices 1 to H
                start_idx = 1 if H < N else 0
                end_idx = start_idx + H
                if end_idx > N:
                    end_idx = N
                    start_idx = max(0, end_idx - H)

                # U[:, start_idx:end_idx] is [N, H], we need [H, N] for Linear weight
                init_weight = U[:, start_idx:end_idx].T.clone()  # [H, N]

                # If we don't have enough eigenvectors, pad with zeros
                if init_weight.shape[0] < H:
                    padding = torch.zeros(H - init_weight.shape[0], N, device=U.device)
                    init_weight = torch.cat([init_weight, padding], dim=0)

                self.node_proj.weight.copy_(init_weight)
            else:
                # hidden_dim > num_items: use all eigenvectors and pad
                # U.T is [N, N], we need [H, N]
                init_weight = torch.zeros(H, N, device=U.device)
                init_weight[:N, :] = U.T.clone()
                self.node_proj.weight.copy_(init_weight)

            # Initialize bias to zero
            if self.node_proj.bias is not None:
                self.node_proj.bias.zero_()

    def _build_hierarchy_masks(self, num_items: int):
        """Build binary masks based on hierarchy structure.

        Creates:
        - mask_sibling[i,j] = 1 if same category and i != j
        - mask_cousin[i,j] = 1 if same domain but different category
        """
        mask_sib = torch.zeros(num_items, num_items)
        mask_cousin = torch.zeros(num_items, num_items)

        item_nodes = self.substrate.nodes["level_0"]

        for i, node_i in enumerate(item_nodes):
            cat_i = self.substrate.get_category(node_i)
            dom_i = self.substrate.get_domain(node_i)

            for j, node_j in enumerate(item_nodes):
                if i == j:
                    continue
                cat_j = self.substrate.get_category(node_j)
                dom_j = self.substrate.get_domain(node_j)

                if cat_i == cat_j:
                    # Same category -> sibling
                    mask_sib[i, j] = 1.0
                elif dom_i == dom_j:
                    # Same domain, different category -> cousin
                    mask_cousin[i, j] = 1.0

        self.register_buffer("mask_sibling", mask_sib)
        self.register_buffer("mask_cousin", mask_cousin)

    def _build_adjacency(self) -> torch.Tensor:
        """Build weighted adjacency matrix with 3-level hierarchy.

        Weight assignment (strict, based on closest relationship):
        - Same category (siblings): w_sib
        - Same domain, different category (cousins): w_cousin
        - Different domains (cross-domain via root): w_global
        - Diagonal (self-loops): 0
        """
        if self.learnable_adjacency:
            w_sib = torch.sigmoid(self.theta_sib)
            w_cousin = torch.sigmoid(self.theta_cousin)
            w_global = torch.sigmoid(self.theta_global)
        else:
            w_sib = self.w_sib
            w_cousin = self.w_cousin
            w_global = self.w_global

        N = self.num_items
        device = self.mask_sibling.device
        dtype = self.mask_sibling.dtype

        # Step 1: Initialize with global weight for all off-diagonal pairs
        # (all items connected via virtual root)
        adj = w_global * (torch.ones(N, N, device=device, dtype=dtype) - torch.eye(N, device=device, dtype=dtype))

        # Step 2: Overwrite same-domain pairs with cousin weight
        # (clear sibling and cousin positions, then add cousin weight)
        in_domain_mask = self.mask_cousin.bool() | self.mask_sibling.bool()
        adj = adj * (~in_domain_mask).float() + w_cousin * self.mask_cousin

        # Step 3: Overwrite same-category pairs with sibling weight
        adj = adj * (~self.mask_sibling.bool()).float() + w_sib * self.mask_sibling

        return adj

    def _compute_normalized_laplacian(self, adj: torch.Tensor) -> torch.Tensor:
        """Compute normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}

        Args:
            adj: Weighted adjacency matrix [N, N]

        Returns:
            L: Normalized Laplacian [N, N]
        """
        N = adj.size(0)
        degree = adj.sum(dim=1)

        # Handle isolated nodes (degree = 0)
        degree_inv_sqrt = torch.zeros_like(degree)
        mask = degree > 0
        degree_inv_sqrt[mask] = degree[mask].pow(-0.5)

        D_inv_sqrt = torch.diag(degree_inv_sqrt)
        A_norm = D_inv_sqrt @ adj @ D_inv_sqrt
        L = torch.eye(N, device=adj.device, dtype=adj.dtype) - A_norm
        return L

    def _safe_eigh(self, L: torch.Tensor, detach: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Robust eigendecomposition that handles ill-conditioned matrices.

        The 16x16 adjacency matrix has perfect symmetry causing repeated eigenvalues,
        which can cause convergence failures in float32. This method:
        1. Uses float64 (double precision) for numerical stability
        2. Adds diagonal jitter to break perfect symmetry (with retry)
        3. Falls back to CPU if CUDA fails
        4. Optionally detaches to avoid unstable gradients through eigh

        Args:
            L: Normalized Laplacian matrix [N, N]
            detach: If True, detach from computation graph (avoids unstable gradients)

        Returns:
            eigenvalues: [N] eigenvalues in ascending order
            eigenvectors: [N, N] corresponding eigenvectors
        """
        N = L.size(0)
        original_device = L.device
        original_dtype = L.dtype

        # Detach if requested (for learnable adjacency mode)
        # Gradients through eigh are unstable for repeated eigenvalues
        if detach:
            L = L.detach()

        # Convert to float64 for numerical stability
        L_double = L.to(dtype=torch.float64)

        # Try with increasing jitter levels
        jitter_levels = [1e-5, 1e-4, 1e-3, 1e-2]
        eigenvalues = None
        eigenvectors = None

        for jitter_scale in jitter_levels:
            jitter = jitter_scale * torch.eye(N, device=L_double.device, dtype=torch.float64)
            L_jittered = L_double + jitter

            try:
                # Try eigendecomposition on current device
                eigenvalues, eigenvectors = torch.linalg.eigh(L_jittered)
                break  # Success
            except RuntimeError:
                try:
                    # Fallback to CPU
                    L_cpu = L_jittered.cpu()
                    eigenvalues, eigenvectors = torch.linalg.eigh(L_cpu)
                    eigenvalues = eigenvalues.to(original_device)
                    eigenvectors = eigenvectors.to(original_device)
                    break  # Success
                except RuntimeError:
                    continue  # Try next jitter level

        # If all jitter levels failed, use numpy as final fallback
        if eigenvalues is None:
            import numpy as np
            L_np = L_double.detach().cpu().numpy()
            L_np = L_np + 1e-2 * np.eye(N)
            eigenvalues_np, eigenvectors_np = np.linalg.eigh(L_np)
            eigenvalues = torch.from_numpy(eigenvalues_np).to(device=original_device, dtype=torch.float64)
            eigenvectors = torch.from_numpy(eigenvectors_np).to(device=original_device, dtype=torch.float64)

        # Convert back to original dtype (float32)
        eigenvalues = eigenvalues.to(dtype=original_dtype)
        eigenvectors = eigenvectors.to(dtype=original_dtype)

        # Clamp eigenvalues to valid range [0, 2] for normalized Laplacian
        eigenvalues = eigenvalues.clamp(min=0.0, max=2.0)

        return eigenvalues, eigenvectors

    def _compute_spectral_decomposition(self):
        """Compute and cache eigenbasis of the normalized Laplacian.

        For fixed adjacency, this is cached as buffers.
        For learnable adjacency, this will be recomputed in forward pass.
        """
        adj = self._build_adjacency()
        L = self._compute_normalized_laplacian(adj)

        # Robust eigendecomposition (handles ill-conditioned matrices)
        # For learnable mode, detach to avoid unstable gradients through eigh
        eigenvalues, eigenvectors = self._safe_eigh(L, detach=self.learnable_adjacency)

        if not self.learnable_adjacency:
            # Cache as buffers (fixed, won't be recomputed)
            self.register_buffer("eigenvalues", eigenvalues)
            self.register_buffer("eigenvectors", eigenvectors)
        else:
            # Store as attributes (will be recomputed in forward)
            self._eigenvalues = eigenvalues
            self._eigenvectors = eigenvectors

    def get_spectral_operators(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get (U, Lambda) for diffusion.

        For learnable adjacency, this recomputes the decomposition with detached
        gradients (eigh gradients are unstable for repeated eigenvalues).
        For fixed adjacency, this returns cached buffers.

        Note: For learnable adjacency, gradients flow through the edge weights
        by recomputing the heat kernel directly, not through the eigendecomposition.

        Returns:
            eigenvectors: [N, N] orthonormal matrix U
            eigenvalues: [N] eigenvalues Lambda
        """
        if self.learnable_adjacency:
            # Recompute with detach=True to avoid unstable gradients through eigh
            adj = self._build_adjacency()
            L = self._compute_normalized_laplacian(adj)
            eigenvalues, eigenvectors = self._safe_eigh(L, detach=True)
            return eigenvectors, eigenvalues
        else:
            return self.eigenvectors, self.eigenvalues

    def forward(self) -> Dict[int, torch.Tensor]:
        """Return node embeddings (interface compatibility).

        For spectral diffusion mode, we use one-hot encoding in the lifter,
        so this returns projected one-hot embeddings.

        Returns:
            Dict with key 0 mapping to node embeddings [N, hidden_dim]
        """
        N = self.num_items
        device = self.mask_sibling.device

        # One-hot projected to hidden_dim
        one_hot = torch.eye(N, device=device)
        embeddings = self.node_proj(one_hot)  # [N, hidden_dim]

        # Only return item-level embeddings for spectral mode
        # Higher levels are implicit in the diffusion kernel
        return {0: embeddings}

    def get_learned_weights(self) -> Dict[str, float]:
        """Get current edge weights (for logging/analysis).

        Returns:
            Dict with 'w_sibling', 'w_cousin', and 'w_global' values
        """
        if self.learnable_adjacency:
            return {
                "w_sibling": torch.sigmoid(self.theta_sib).item(),
                "w_cousin": torch.sigmoid(self.theta_cousin).item(),
                "w_global": torch.sigmoid(self.theta_global).item(),
            }
        else:
            return {
                "w_sibling": self.w_sib.item(),
                "w_cousin": self.w_cousin.item(),
                "w_global": self.w_global.item(),
            }

    def get_spectral_info(self) -> Dict[str, torch.Tensor]:
        """Get spectral information for analysis.

        Returns:
            Dict with eigenvalues, eigenvectors, adjacency matrix
        """
        U, Lambda = self.get_spectral_operators()
        adj = self._build_adjacency()

        return {
            "eigenvalues": Lambda,
            "eigenvectors": U,
            "adjacency": adj,
            "weights": self.get_learned_weights(),
        }


def create_spectral_substrate_encoder(
    substrate: HierarchicalGraph,
    hidden_dim: int = 128,
    learnable_adjacency: bool = False,
    w_sib_init: float = 1.0,
    w_cousin_init: float = 0.1,
    w_global_init: float = 0.01,
) -> SpectralSubstrateEncoder:
    """Factory function to create spectral substrate encoder.

    Args:
        substrate: HierarchicalGraph instance
        hidden_dim: Output hidden dimension
        learnable_adjacency: If True, learn edge weights
        w_sib_init: Initial sibling weight
        w_cousin_init: Initial cousin weight
        w_global_init: Initial cross-domain weight

    Returns:
        SpectralSubstrateEncoder instance
    """
    return SpectralSubstrateEncoder(
        substrate=substrate,
        hidden_dim=hidden_dim,
        learnable_adjacency=learnable_adjacency,
        w_sib_init=w_sib_init,
        w_cousin_init=w_cousin_init,
        w_global_init=w_global_init,
    )
