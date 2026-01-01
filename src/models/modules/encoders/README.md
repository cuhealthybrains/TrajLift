# Sequence Encoders

## Overview
Sequence encoder wrappers for encoding variable-length trajectories. Provides unified interfaces for LSTM, GRU, and Transformer architectures with support for packed sequences and masking.

## File Structure
| File | Purpose |
|------|---------|
| `sequence.py` | LSTMEncoder, GRUEncoder, TransformerEncoder implementations |
| `__init__.py` | Public exports |

## API Reference

### LSTMEncoder
- **Purpose**: LSTM-based sequence encoder with optional bidirectionality
- **Signature**: `LSTMEncoder(input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.0, bidirectional: bool = False)`
- **Key Parameters**:
  - `input_dim: int` - Input feature dimension
  - `hidden_dim: int` - Hidden state dimension
  - `num_layers: int` - Number of LSTM layers
  - `dropout: float` - Dropout rate between layers
  - `bidirectional: bool` - Whether to use bidirectional LSTM
- **Forward**: `forward(x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]`
  - Input: `x` [B, L, input_dim], `lengths` [B]
  - Returns: `output` [B, L, hidden_dim * directions], `hidden` [B, hidden_dim * directions]
- **Architecture**: Uses packed sequences for efficient variable-length processing

### GRUEncoder
- **Purpose**: GRU-based sequence encoder with optional bidirectionality
- **Signature**: `GRUEncoder(input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.0, bidirectional: bool = False)`
- **Key Parameters**: Same as LSTMEncoder
- **Forward**: `forward(x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]`
  - Same interface as LSTMEncoder
- **Architecture**: Uses GRU cells instead of LSTM cells

### TransformerEncoder
- **Purpose**: Transformer-based sequence encoder with multi-head self-attention
- **Signature**: `TransformerEncoder(input_dim: int, hidden_dim: int, num_layers: int = 1, num_heads: int = 8, dropout: float = 0.0)`
- **Key Parameters**:
  - `input_dim: int` - Input feature dimension
  - `hidden_dim: int` - Hidden dimension (must be divisible by num_heads)
  - `num_layers: int` - Number of Transformer layers
  - `num_heads: int` - Number of attention heads
  - `dropout: float` - Dropout rate
- **Forward**: `forward(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor`
  - Input: `x` [B, L, input_dim], `mask` [B, L] (optional padding mask)
  - Returns: `output` [B, L, hidden_dim]
- **Architecture**: Stacked Transformer encoder layers with positional encoding

## Usage Pattern
All sequence encoders follow a common pattern:
1. Initialize with architecture hyperparameters
2. Pass input sequences with length information (LSTM/GRU) or padding mask (Transformer)
3. Retrieve encoded representations for downstream tasks

## Common Use Cases
- **Trajectory encoding**: Encode sequences of node visits with time features
- **Feature extraction**: Extract representations for classification or regression
- **Sequence-to-sequence**: Use as encoder in encoder-decoder architectures

## Dependencies
- **Internal**: None
- **External**:
  - `torch` - PyTorch neural networks and packed sequences
