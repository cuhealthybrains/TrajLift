# Time Encoding

## Overview
Time encoding modules for incorporating temporal information into neural networks. Provides learnable (Time2Vec) and fixed (Sinusoidal) time encodings for trajectory modeling.

## File Structure
| File | Purpose |
|------|---------|
| `time_encoding.py` | Time2Vec, Sinusoidal, and Combined time encoding implementations |
| `__init__.py` | Public exports |

## API Reference

### Time2Vec
- **Purpose**: Learnable time encoding with periodic and linear components
- **Signature**: `Time2Vec(output_dim: int)`
- **Key Parameters**:
  - `output_dim: int` - Dimension of output encoding (must be >= 2)
- **Forward**: `forward(time: torch.Tensor) -> torch.Tensor`
  - Input shape: [B, *] - Arbitrary batch dimensions
  - Output shape: [B, *, output_dim]
- **Architecture**:
  - Linear component: `w * t + b`
  - Periodic components: `sin(w_i * t + b_i)` for i=1...(output_dim-1)

### SinusoidalTimeEncoding
- **Purpose**: Fixed sinusoidal time encoding (non-learnable)
- **Signature**: `SinusoidalTimeEncoding(embed_dim: int, max_len: int = 5000)`
- **Key Parameters**:
  - `embed_dim: int` - Dimension of output encoding (must be even)
  - `max_len: int` - Maximum sequence length for positional encoding
- **Forward**: `forward(time: torch.Tensor) -> torch.Tensor`
  - Input shape: [B, *] - Time values
  - Output shape: [B, *, embed_dim]
- **Architecture**: Uses fixed sinusoidal basis functions with varying frequencies

### CombinedTimeEncoding
- **Purpose**: Combines Time2Vec with Sinusoidal encoding
- **Signature**: `CombinedTimeEncoding(time2vec_dim: int, sinusoidal_dim: int)`
- **Key Parameters**:
  - `time2vec_dim: int` - Dimension for Time2Vec component
  - `sinusoidal_dim: int` - Dimension for Sinusoidal component
- **Forward**: `forward(time: torch.Tensor) -> torch.Tensor`
  - Input shape: [B, *] - Time values
  - Output shape: [B, *, time2vec_dim + sinusoidal_dim]
- **Architecture**: Concatenates Time2Vec and Sinusoidal encodings

## Usage Pattern
All time encoders can be used as plug-in modules:
1. Initialize encoder with desired dimensions
2. Pass time tensors (in arbitrary units) to `forward()`
3. Concatenate output with other features for downstream models

## Dependencies
- **Internal**: None
- **External**:
  - `torch` - PyTorch neural networks and operations
