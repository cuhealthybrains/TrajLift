"""Time encoding modules for temporal sequence modeling."""

import math
import torch
import torch.nn as nn
from typing import Optional


class Time2Vec(nn.Module):
    """Time2Vec: Learnable time encoding.

    Paper: "Time2Vec: Learning a General Time Representation" (Kazemi et al., 2019)

    Encodes time values into a vector with one linear component and (dim-1)
    periodic components. The periodic components use learnable frequencies
    and phases.

    Args:
        embed_dim: Output embedding dimension (must be >= 1)

    Input:
        t: FloatTensor of shape [...] - time values (e.g., delta times)

    Output:
        FloatTensor of shape [..., embed_dim] - time embeddings
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")

        self.embed_dim = embed_dim

        # Linear component (1 dimension)
        self.linear_weight = nn.Parameter(torch.randn(1))
        self.linear_bias = nn.Parameter(torch.zeros(1))

        # Periodic components (embed_dim - 1 dimensions)
        if embed_dim > 1:
            self.periodic_weight = nn.Parameter(torch.randn(embed_dim - 1))
            self.periodic_bias = nn.Parameter(torch.zeros(embed_dim - 1))

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with appropriate scale."""
        nn.init.uniform_(self.linear_weight, -0.1, 0.1)
        if self.embed_dim > 1:
            # Initialize frequencies at different scales for diverse time ranges
            nn.init.uniform_(self.periodic_weight, -math.pi, math.pi)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode time values.

        Args:
            t: Time values of any shape [...]

        Returns:
            Time embeddings of shape [..., embed_dim]
        """
        # Expand t for broadcasting: [...] -> [..., 1]
        t_expanded = t.unsqueeze(-1)

        # Linear component: [..., 1]
        linear = t_expanded * self.linear_weight + self.linear_bias

        if self.embed_dim == 1:
            return linear

        # Periodic components: [..., embed_dim - 1]
        periodic = torch.sin(t_expanded * self.periodic_weight + self.periodic_bias)

        # Concatenate: [..., embed_dim]
        return torch.cat([linear, periodic], dim=-1)


class SinusoidalTimeEncoding(nn.Module):
    """Fixed sinusoidal time encoding (similar to Transformer positional encoding).

    Uses fixed frequencies at exponentially spaced intervals.

    Args:
        embed_dim: Output embedding dimension (must be even)
        max_period: Maximum period for the sinusoidal functions

    Input:
        t: FloatTensor of shape [...] - time values

    Output:
        FloatTensor of shape [..., embed_dim] - time embeddings
    """

    def __init__(self, embed_dim: int, max_period: float = 10000.0):
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError(f"embed_dim must be even, got {embed_dim}")

        self.embed_dim = embed_dim

        # Compute frequency bands
        half_dim = embed_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half_dim, dtype=torch.float32) / half_dim
        )
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode time values.

        Args:
            t: Time values of any shape [...]

        Returns:
            Time embeddings of shape [..., embed_dim]
        """
        # [...] -> [..., 1] * [half_dim] -> [..., half_dim]
        t_scaled = t.unsqueeze(-1) * self.freqs

        # Interleave sin and cos
        return torch.cat([torch.sin(t_scaled), torch.cos(t_scaled)], dim=-1)


class CombinedTimeEncoding(nn.Module):
    """Combined time encoding: Time2Vec + optional linear projection.

    Useful when you want to combine time encoding with other features
    and project to a common dimension.

    Args:
        time_dim: Time2Vec embedding dimension
        output_dim: Output dimension (if None, uses time_dim)
    """

    def __init__(self, time_dim: int, output_dim: Optional[int] = None):
        super().__init__()
        self.time2vec = Time2Vec(time_dim)

        if output_dim is not None and output_dim != time_dim:
            self.proj = nn.Linear(time_dim, output_dim)
        else:
            self.proj = None

        self.output_dim = output_dim or time_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode time values.

        Args:
            t: Time values of any shape [...]

        Returns:
            Time embeddings of shape [..., output_dim]
        """
        out = self.time2vec(t)
        if self.proj is not None:
            out = self.proj(out)
        return out
