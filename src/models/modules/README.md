# Reusable Modules

## Overview
Reusable neural network components for building trajectory classification models. Import from here when implementing new models.

## Directory Structure

### time/
Time encoding modules for incorporating temporal information into neural networks.

**Modules**: Time2Vec, Sinusoidal encoding, Combined time encoding

### encoders/
Sequence encoder wrappers for encoding variable-length trajectories.

**Modules**: LSTMEncoder, GRUEncoder, TransformerEncoder

### graph/
Graph neural network layers and utilities for building PyG graphs from hierarchical structures.

**Modules**: GCN, GAT, GIN, RGCN layer wrappers, graph construction utilities

### pooling/
Pooling and fusion layers for aggregating sequence or graph representations.

**Status**: Currently integrated into baseline models, may be refactored into standalone modules.

## Usage Pattern
All modules follow PyTorch `nn.Module` interface:
- Initialize with configuration dictionary or parameters
- Call via `forward()` method
- Compatible with PyTorch optimizers and training loops

## Dependencies
- **Internal**: `src.data.structures` (for graph utilities)
- **External**:
  - `torch` - PyTorch neural networks
  - `torch_geometric` - Graph neural network layers
