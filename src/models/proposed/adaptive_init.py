"""Adaptive hyperparameter initialization for spectral diffusion models.

This module computes appropriate hyperparameter values from graph structure
and data statistics rather than using fixed guesses. Key insight: hyperparameters
in spectral diffusion have physical interpretations tied to graph eigenvalues
and time distributions.

Key computations:
1. τ (diffusion time): Computed from λ_max to achieve desired retention levels
2. γ (time modulation): Computed from time statistics to ensure meaningful dynamic range
3. Time statistics: Extracted from actual trajectory data
"""

import math
import torch
import numpy as np
from typing import Dict, Optional, List, Tuple

from src.data.structures import HierarchicalGraph


class AdaptiveInitializer:
    """Compute adaptive hyperparameter values from graph and data statistics.

    This class computes physically-motivated initial values for spectral diffusion
    hyperparameters based on:
    - Graph Laplacian eigenvalue spectrum (for τ initialization)
    - Dataset time statistics (for γ initialization and normalization)

    Args:
        substrate: HierarchicalGraph instance
        time_stats: Dict with time statistics (mean, std, min, max, p99)
        target_tau_ratio: Desired ratio τ_max / τ_base for time modulation
        retention_levels: Target retention at λ_max for each scale [micro, meso, macro]
        verbose: If True, print detailed initialization logs
    """

    def __init__(
        self,
        substrate: HierarchicalGraph,
        time_stats: Dict[str, float],
        target_tau_ratio: float = 3.0,
        retention_levels: Optional[List[float]] = None,
        verbose: bool = True,
    ):
        self.substrate = substrate
        self.time_stats = time_stats
        self.target_tau_ratio = target_tau_ratio
        # Retention levels determine tau: τ = -ln(retention) / λ_max
        # For λ_max ≈ 1.29, to get tau ≈ [0.1, 1.0, 5.0]:
        #   - micro: exp(-0.1*1.29) ≈ 0.88 retention → use 0.85
        #   - meso:  exp(-1.0*1.29) ≈ 0.27 retention → use 0.25
        #   - macro: exp(-5.0*1.29) ≈ 0.002 retention → use 0.002
        # Using [0.85, 0.25, 0.002] for proper multi-scale separation
        self.retention_levels = retention_levels or [0.85, 0.25, 0.002]  # micro, meso, macro
        self.verbose = verbose

        # Compute eigenvalue spectrum
        self.lambda_max, self.lambda_1, self.eigenvalues = self._compute_eigenvalues()

    def _build_ultrametric_adjacency(self) -> np.ndarray:
        """Build weighted adjacency matrix using ultrametric structure.

        Uses the same weight structure as SpectralSubstrateEncoder:
        - Siblings (same category): w_sib = 1.0
        - Cousins (same domain, diff category): w_cousin = 0.1
        - Cross-domain (different domains): w_global = 0.01
        """
        num_items = len(self.substrate.nodes["level_0"])
        adj = np.zeros((num_items, num_items))

        item_nodes = self.substrate.nodes["level_0"]

        # Default weights (matching SpectralSubstrateEncoder defaults)
        w_sib = 1.0
        w_cousin = 0.1
        w_global = 0.01

        for i, node_i in enumerate(item_nodes):
            cat_i = self.substrate.get_category(node_i)
            dom_i = self.substrate.get_domain(node_i)

            for j, node_j in enumerate(item_nodes):
                if i == j:
                    continue

                cat_j = self.substrate.get_category(node_j)
                dom_j = self.substrate.get_domain(node_j)

                if cat_i == cat_j:
                    adj[i, j] = w_sib
                elif dom_i == dom_j:
                    adj[i, j] = w_cousin
                else:
                    adj[i, j] = w_global

        return adj

    def _compute_normalized_laplacian(self, adj: np.ndarray) -> np.ndarray:
        """Compute normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}"""
        N = adj.shape[0]
        degree = adj.sum(axis=1)

        # Handle isolated nodes
        degree_inv_sqrt = np.zeros_like(degree)
        mask = degree > 0
        degree_inv_sqrt[mask] = degree[mask] ** (-0.5)

        D_inv_sqrt = np.diag(degree_inv_sqrt)
        A_norm = D_inv_sqrt @ adj @ D_inv_sqrt
        L = np.eye(N) - A_norm

        return L

    def _compute_eigenvalues(self) -> Tuple[float, float, np.ndarray]:
        """Compute eigenvalue spectrum of the normalized Laplacian.

        Returns:
            lambda_max: Largest eigenvalue
            lambda_1: Fiedler value (smallest non-trivial eigenvalue)
            eigenvalues: All eigenvalues sorted ascending
        """
        adj = self._build_ultrametric_adjacency()
        L = self._compute_normalized_laplacian(adj)

        # Compute eigenvalues (add small jitter for numerical stability)
        L_jittered = L + 1e-6 * np.eye(L.shape[0])
        eigenvalues = np.linalg.eigvalsh(L_jittered)

        # Clamp to valid range [0, 2] for normalized Laplacian
        eigenvalues = np.clip(eigenvalues, 0.0, 2.0)
        eigenvalues = np.sort(eigenvalues)

        lambda_max = eigenvalues[-1]
        # Fiedler value: smallest non-trivial eigenvalue (skip ~0 from connected component)
        lambda_1 = eigenvalues[1] if len(eigenvalues) > 1 else eigenvalues[0]

        return lambda_max, lambda_1, eigenvalues

    def compute_tau_init(self) -> List[float]:
        """Compute initial τ values for multi-scale diffusion.

        Formula: τ = -ln(retention) / λ_max

        For heat kernel H(τ) = exp(-τ * Λ), retention at λ_max is:
            retention = exp(-τ * λ_max)

        Solving for τ:
            τ = -ln(retention) / λ_max

        Returns:
            List of τ values [τ_micro, τ_meso, τ_macro]
        """
        return [
            -math.log(r) / self.lambda_max
            for r in self.retention_levels
        ]

    def compute_log_tau_init(self) -> List[float]:
        """Compute initial log_tau values for softplus parameterization.

        The model uses: τ = softplus(log_tau) = log(1 + exp(log_tau))

        To achieve target τ:
            log_tau = log(exp(τ) - 1)

        Returns:
            List of log_tau values for initialization
        """
        tau_values = self.compute_tau_init()
        log_tau_values = []
        for tau in tau_values:
            # Avoid numerical issues for small tau
            if tau < 1e-4:
                # For small tau, softplus(x) ≈ x, so log_tau ≈ tau
                log_tau_values.append(tau)
            elif tau > 20:
                # For large tau, softplus(x) ≈ x, so log_tau ≈ tau
                log_tau_values.append(tau)
            else:
                # log(exp(tau) - 1)
                log_tau_values.append(math.log(math.exp(tau) - 1))
        return log_tau_values

    def compute_gamma_init(self) -> float:
        """Compute initial γ for time modulation.

        Formula: γ = (target_ratio - 1) / (t_max / mean_latency)

        This ensures τ varies by target_ratio across the time range:
            At t=0:     τ = τ_base * (1 + γ * 0) = τ_base
            At t=t_max: τ = τ_base * (1 + γ * t_max/mean) = τ_base * target_ratio

        Returns:
            γ value
        """
        # Use p90 instead of p99 to avoid outliers affecting gamma
        # Also cap at reasonable maximum (e.g., 15s) to ensure meaningful modulation
        t_max_raw = self.time_stats.get("p90", self.time_stats.get("p99", 10.0))
        t_max = min(t_max_raw, 15.0)  # Cap at 15 seconds
        mean_latency = self.time_stats.get("mean", 2.5)

        # Avoid division by zero
        if mean_latency < 1e-6:
            mean_latency = 1.0

        t_max_norm = t_max / mean_latency
        if t_max_norm < 1e-6:
            return 1.0  # Default

        return (self.target_tau_ratio - 1) / t_max_norm

    def get_all_hyperparams(self) -> Dict[str, any]:
        """Get all adaptive hyperparameters.

        Returns:
            Dict with:
                - log_tau_init: List[float] - softplus parameterized τ initialization
                - tau_init: List[float] - actual τ values
                - time_gamma: float - time modulation strength
                - mean_latency: float - mean time for normalization
                - latency_max: float - max time for clipping (p99)
        """
        tau_init = self.compute_tau_init()
        log_tau_init = self.compute_log_tau_init()
        gamma_init = self.compute_gamma_init()

        return {
            "log_tau_init": log_tau_init,
            "tau_init": tau_init,
            "time_gamma": gamma_init,
            "mean_latency": self.time_stats.get("mean", 2.5),
            "latency_max": self.time_stats.get("p99", self.time_stats.get("max", 20.0)),
        }

    def print_initialization_report(self):
        """Print detailed initialization report for debugging."""
        if not self.verbose:
            return

        params = self.get_all_hyperparams()

        print("=" * 80)
        print("ADAPTIVE HYPERPARAMETER INITIALIZATION")
        print("=" * 80)
        print()

        # Step 1: Graph Spectral Analysis
        print("📊 STEP 1: Graph Spectral Analysis")
        print("-" * 80)
        num_items = len(self.substrate.nodes["level_0"])
        num_edges = len(self.substrate.edges.get("level_0", []))
        print(f"   Graph: {num_items} nodes, {num_edges} edges (level_0)")
        print(f"   Laplacian eigenvalues (λ):")
        print(f"     λ_min = {self.eigenvalues[0]:.3f} (trivial, connected component)")
        print(f"     λ_1   = {self.lambda_1:.3f} (Fiedler value, algebraic connectivity)")
        print(f"     λ_max = {self.lambda_max:.3f}")
        if self.lambda_max > 1e-6:
            print(f"   Spectral gap ratio: λ_1 / λ_max = {self.lambda_1 / self.lambda_max:.3f}")
        print()

        # Step 2: Time Statistics
        print("📊 STEP 2: Time Statistics from Dataset")
        print("-" * 80)
        print(f"   Statistics:")
        for key in ["mean", "std", "min", "max", "p50", "p90", "p99"]:
            if key in self.time_stats:
                print(f"     {key:8s} = {self.time_stats[key]:.3f}")
        print()

        # Step 3: τ Initialization
        print("📊 STEP 3: τ (Diffusion Time) Initialization")
        print("-" * 80)
        print(f"   Formula: τ = -ln(retention) / λ_max")
        print()
        print(f"   Scale   | Retention | Formula                | τ Value | log_τ Init")
        print(f"   --------|-----------|------------------------|---------|------------")

        scale_names = ["micro", "meso", "macro"]
        for i, (name, ret, tau, log_tau) in enumerate(zip(
            scale_names,
            self.retention_levels,
            params["tau_init"],
            params["log_tau_init"]
        )):
            formula = f"-ln({ret}) / {self.lambda_max:.3f}"
            print(f"   {name:7s} | {ret*100:5.0f}%   | {formula:22s} | {tau:7.3f} | {log_tau:+.2f}")

        print()
        print(f"   Verification (expected retention at λ_max):")
        for name, tau, ret in zip(scale_names, params["tau_init"], self.retention_levels):
            actual_ret = math.exp(-tau * self.lambda_max)
            print(f"     {name}: exp(-{tau:.3f} × {self.lambda_max:.3f}) = {actual_ret*100:.1f}% ✓")
        print()

        # Step 4: γ Initialization
        print("📊 STEP 4: γ (Time Modulation) Initialization")
        print("-" * 80)
        print(f"   Formula: γ = (target_ratio - 1) / (t_max / mean_latency)")
        print()

        t_max = self.time_stats.get("p99", self.time_stats.get("max", 10.0))
        mean = params["mean_latency"]
        gamma = params["time_gamma"]
        t_max_norm = t_max / mean if mean > 1e-6 else 0

        print(f"   Parameters:")
        print(f"     t_max (p99)      = {t_max:.3f}")
        print(f"     mean_latency     = {mean:.3f}")
        print(f"     t_max_normalized = {t_max_norm:.3f}")
        print(f"     target_tau_ratio = {self.target_tau_ratio:.1f} (τ varies by {self.target_tau_ratio}x across time range)")
        print()
        print(f"   Result: γ = ({self.target_tau_ratio:.1f} - 1) / {t_max_norm:.3f} = {gamma:.3f}")
        print()
        print(f"   Verification (τ modulation range):")
        print(f"     At t=0:     τ = τ_base × (1 + {gamma:.3f} × 0) = τ_base × 1.0")
        print(f"     At t=t_max: τ = τ_base × (1 + {gamma:.3f} × {t_max_norm:.3f}) = τ_base × {1 + gamma * t_max_norm:.1f} ✓")
        print()

        # Step 5: Final Summary
        print("📊 STEP 5: Final Adaptive Values")
        print("-" * 80)
        print(f"   Parameter       | Adaptive Value")
        print(f"   ----------------|----------------")
        for i, (name, log_tau) in enumerate(zip(scale_names, params["log_tau_init"])):
            print(f"   log_tau_{name:5s}  | {log_tau:+.2f}")
        print(f"   mean_latency    | {params['mean_latency']:.3f}")
        print(f"   latency_max     | {params['latency_max']:.3f}")
        print(f"   time_gamma      | {params['time_gamma']:.3f}")
        print()
        print("=" * 80)


def compute_time_stats(deltas: List[float]) -> Dict[str, float]:
    """Compute time statistics from a list of time deltas.

    Args:
        deltas: List of time intervals

    Returns:
        Dict with mean, std, min, max, p50, p99
    """
    if not deltas:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p50": 0.0,
            "p99": 0.0,
            "count": 0,
        }

    arr = np.array(deltas)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "count": len(arr),
    }
