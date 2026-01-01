"""Sequence encoder modules for trajectory modeling."""

import math
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Optional, Tuple


class LSTMEncoder(nn.Module):
    """LSTM sequence encoder with support for variable-length sequences.

    Args:
        input_dim: Input feature dimension
        hidden_dim: LSTM hidden state dimension
        num_layers: Number of LSTM layers
        dropout: Dropout rate (applied between layers if num_layers > 1)
        bidirectional: Whether to use bidirectional LSTM

    Input:
        x: FloatTensor [B, T, input_dim] - input sequences
        lengths: LongTensor [B] - actual sequence lengths

    Output:
        output: FloatTensor [B, T, hidden_dim * num_directions] - all hidden states
        final: FloatTensor [B, hidden_dim * num_directions] - final hidden state
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

    @property
    def output_dim(self) -> int:
        """Output feature dimension."""
        return self.hidden_dim * self.num_directions

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequences.

        Args:
            x: Input sequences [B, T, input_dim]
            lengths: Sequence lengths [B]

        Returns:
            output: All hidden states [B, T, hidden_dim * num_directions]
            final: Final hidden state [B, hidden_dim * num_directions]
        """
        batch_size = x.size(0)

        # Clamp lengths to be at least 1 (for safety)
        lengths = lengths.clamp(min=1)

        # Pack sequence for efficient processing
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # Run LSTM
        packed_output, (h_n, _) = self.lstm(packed)

        # Unpack output
        output, _ = pad_packed_sequence(packed_output, batch_first=True)

        # Get final hidden state
        # h_n: [num_layers * num_directions, B, hidden_dim]
        if self.bidirectional:
            # Concatenate forward and backward final states
            h_forward = h_n[-2]  # [B, hidden_dim]
            h_backward = h_n[-1]  # [B, hidden_dim]
            final = torch.cat([h_forward, h_backward], dim=-1)
        else:
            final = h_n[-1]  # [B, hidden_dim]

        return output, final


class GRUEncoder(nn.Module):
    """GRU sequence encoder with support for variable-length sequences.

    Args:
        input_dim: Input feature dimension
        hidden_dim: GRU hidden state dimension
        num_layers: Number of GRU layers
        dropout: Dropout rate (applied between layers if num_layers > 1)
        bidirectional: Whether to use bidirectional GRU

    Input:
        x: FloatTensor [B, T, input_dim] - input sequences
        lengths: LongTensor [B] - actual sequence lengths

    Output:
        output: FloatTensor [B, T, hidden_dim * num_directions] - all hidden states
        final: FloatTensor [B, hidden_dim * num_directions] - final hidden state
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

    @property
    def output_dim(self) -> int:
        """Output feature dimension."""
        return self.hidden_dim * self.num_directions

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequences.

        Args:
            x: Input sequences [B, T, input_dim]
            lengths: Sequence lengths [B]

        Returns:
            output: All hidden states [B, T, hidden_dim * num_directions]
            final: Final hidden state [B, hidden_dim * num_directions]
        """
        # Clamp lengths to be at least 1
        lengths = lengths.clamp(min=1)

        # Pack sequence
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # Run GRU
        packed_output, h_n = self.gru(packed)

        # Unpack output
        output, _ = pad_packed_sequence(packed_output, batch_first=True)

        # Get final hidden state
        if self.bidirectional:
            h_forward = h_n[-2]
            h_backward = h_n[-1]
            final = torch.cat([h_forward, h_backward], dim=-1)
        else:
            final = h_n[-1]

        return output, final


class TransformerEncoder(nn.Module):
    """Transformer encoder for sequence modeling.

    Uses PyTorch's native TransformerEncoder with learnable positional encoding.

    Args:
        input_dim: Input feature dimension
        hidden_dim: Transformer hidden dimension (d_model)
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        ff_dim: Feedforward hidden dimension (default: 4 * hidden_dim)
        dropout: Dropout rate
        max_len: Maximum sequence length for positional encoding

    Input:
        x: FloatTensor [B, T, input_dim] - input sequences
        lengths: LongTensor [B] - actual sequence lengths (for padding mask)

    Output:
        output: FloatTensor [B, T, hidden_dim] - all hidden states
        final: FloatTensor [B, hidden_dim] - pooled representation (mean of valid positions)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        ff_dim: Optional[int] = None,
        dropout: float = 0.1,
        max_len: int = 512,
        pooling: str = "mean",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pooling = pooling.lower()

        # Validate pooling type
        if self.pooling not in ("mean", "sum", "cls"):
            raise ValueError(f"pooling must be 'mean', 'sum', or 'cls', got '{pooling}'")

        # Input projection if dimensions don't match
        if input_dim != hidden_dim:
            self.input_proj = nn.Linear(input_dim, hidden_dim)
        else:
            self.input_proj = None

        # Learnable [CLS] token for cls pooling
        if self.pooling == "cls":
            self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        else:
            self.cls_token = None

        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout, max_len)

        # Transformer layers
        ff_dim = ff_dim or hidden_dim * 4
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-norm for better training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

    @property
    def output_dim(self) -> int:
        """Output feature dimension."""
        return self.hidden_dim

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequences.

        Args:
            x: Input sequences [B, T, input_dim]
            lengths: Sequence lengths [B]

        Returns:
            output: All hidden states [B, T, hidden_dim] (without CLS token if used)
            final: Pooled representation [B, hidden_dim]
        """
        batch_size, seq_len, _ = x.shape

        # Project input if needed
        if self.input_proj is not None:
            x = self.input_proj(x)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Handle CLS token: append to end of sequence
        if self.pooling == "cls":
            # Expand CLS token for batch: [1, 1, hidden_dim] -> [B, 1, hidden_dim]
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            # Append CLS token to end: [B, T+1, hidden_dim]
            x = torch.cat([x, cls_tokens], dim=1)
            # Create padding mask for sequence + CLS token
            # CLS token is never masked (always valid)
            mask = self._create_padding_mask(lengths, seq_len + 1, x.device)
            # Unmask the CLS position (last position)
            mask[:, -1] = False
        else:
            # Create padding mask: True where padded
            # Shape: [B, T]
            mask = self._create_padding_mask(lengths, seq_len, x.device)

        # Apply transformer
        output = self.transformer(x, src_key_padding_mask=mask)

        # Apply pooling based on self.pooling
        if self.pooling == "cls":
            # Extract CLS token output (last position)
            final = output[:, -1, :]  # [B, hidden_dim]
            # Return output without CLS token
            output = output[:, :-1, :]  # [B, T, hidden_dim]
        else:
            # Expand mask for broadcasting: [B, T, 1]
            valid_mask = (~mask).unsqueeze(-1).float()
            sum_output = (output * valid_mask).sum(dim=1)  # [B, hidden_dim]

            if self.pooling == "sum":
                final = sum_output
            elif self.pooling == "mean":
                count = valid_mask.sum(dim=1).clamp(min=1)  # [B, 1]
                final = sum_output / count
            else:
                raise ValueError(f"Unknown pooling: {self.pooling}")

        return output, final

    def _create_padding_mask(
        self, lengths: torch.Tensor, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        """Create padding mask for transformer.

        Args:
            lengths: Sequence lengths [B]
            seq_len: Maximum sequence length
            device: Device for the mask

        Returns:
            mask: Boolean tensor [B, T] where True = padded position
        """
        batch_size = lengths.size(0)
        # Create position indices: [1, T]
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        # Compare with lengths: [B, 1]
        lengths = lengths.unsqueeze(1)
        # True where position >= length (i.e., padded)
        mask = positions >= lengths
        return mask


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer.

    Args:
        d_model: Embedding dimension
        dropout: Dropout rate
        max_len: Maximum sequence length
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer (not a parameter)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: Input tensor [B, T, d_model]

        Returns:
            Output tensor with positional encoding added [B, T, d_model]
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)
