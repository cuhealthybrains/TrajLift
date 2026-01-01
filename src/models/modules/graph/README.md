# Graph Layers

## Overview
Graph neural network layers and utilities for building PyG graphs from hierarchical structures. Provides wrappers for common GNN architectures and helper functions for graph construction.

## File Structure
| File | Purpose |
|------|---------|
| `layers.py` | GCN, GAT, GIN, RGCN layer wrappers and GraphEncoder |
| `utils.py` | Graph construction utilities for hierarchical structures |
| `__init__.py` | Public exports |

## API Reference

### GCNLayer
- **Purpose**: Graph Convolutional Network layer wrapper
- **Signature**: `GCNLayer(in_channels: int, out_channels: int, dropout: float = 0.0)`
- **Key Parameters**:
  - `in_channels: int` - Input feature dimension
  - `out_channels: int` - Output feature dimension
  - `dropout: float` - Dropout rate
- **Forward**: `forward(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor`
  - Input: `x` [N, in_channels], `edge_index` [2, E]
  - Returns: `output` [N, out_channels]

### GATLayer
- **Purpose**: Graph Attention Network layer wrapper
- **Signature**: `GATLayer(in_channels: int, out_channels: int, heads: int = 1, dropout: float = 0.0, concat: bool = True)`
- **Key Parameters**:
  - `in_channels: int` - Input feature dimension
  - `out_channels: int` - Output feature dimension per head
  - `heads: int` - Number of attention heads
  - `dropout: float` - Dropout rate
  - `concat: bool` - Whether to concatenate or average head outputs
- **Forward**: `forward(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor`
  - Input: `x` [N, in_channels], `edge_index` [2, E]
  - Returns: `output` [N, out_channels * heads] if concat else [N, out_channels]

### GINLayer
- **Purpose**: Graph Isomorphism Network layer wrapper
- **Signature**: `GINLayer(in_channels: int, out_channels: int, dropout: float = 0.0)`
- **Key Parameters**: Same as GCNLayer
- **Forward**: Same interface as GCNLayer
- **Architecture**: Uses MLP with sum aggregation for expressive power

### RGCNLayer
- **Purpose**: Relational GCN layer for heterogeneous graphs
- **Signature**: `RGCNLayer(in_channels: int, out_channels: int, num_relations: int, dropout: float = 0.0)`
- **Key Parameters**:
  - `in_channels: int` - Input feature dimension
  - `out_channels: int` - Output feature dimension
  - `num_relations: int` - Number of edge types
  - `dropout: float` - Dropout rate
- **Forward**: `forward(x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor`
  - Input: `x` [N, in_channels], `edge_index` [2, E], `edge_type` [E]
  - Returns: `output` [N, out_channels]

### GraphEncoder
- **Purpose**: Multi-layer graph encoder with configurable layer type
- **Signature**: `GraphEncoder(layer_type: str, in_channels: int, hidden_channels: int, num_layers: int, dropout: float = 0.0, **kwargs)`
- **Key Parameters**:
  - `layer_type: str` - One of ['gcn', 'gat', 'gin', 'rgcn']
  - `in_channels: int` - Input feature dimension
  - `hidden_channels: int` - Hidden layer dimension
  - `num_layers: int` - Number of graph layers
  - `dropout: float` - Dropout rate
- **Forward**: `forward(x: torch.Tensor, edge_index: torch.Tensor, **kwargs) -> torch.Tensor`
  - Returns final layer output after num_layers message passing steps

## Graph Construction Utilities

### build_pyg_graph
- **Purpose**: Convert HierarchicalGraph to PyTorch Geometric Data object
- **Signature**: `build_pyg_graph(graph: HierarchicalGraph, node_features: Optional[Dict[str, torch.Tensor]] = None) -> Data`
- **Key Parameters**:
  - `graph: HierarchicalGraph` - Hierarchical graph structure
  - `node_features: Optional[Dict[str, torch.Tensor]]` - Node feature dictionary
- **Returns**: PyG Data object with edge_index and optional node features

### build_hetero_graph
- **Purpose**: Build heterogeneous PyG graph with multiple edge types
- **Signature**: `build_hetero_graph(graph: HierarchicalGraph) -> Tuple[Data, Dict[str, int]]`
- **Key Parameters**:
  - `graph: HierarchicalGraph` - Hierarchical graph structure
- **Returns**:
  - `data: Data` - PyG Data object with edge_type attribute
  - `edge_type_map: Dict[str, int]` - Mapping from edge type name to integer ID
- **Edge Types**: Typically includes same-level, parent-child, child-parent, hierarchical relations

### build_trajectory_subgraph
- **Purpose**: Extract subgraph induced by trajectory nodes
- **Signature**: `build_trajectory_subgraph(graph: HierarchicalGraph, trajectory: Trajectory) -> Data`
- **Key Parameters**:
  - `graph: HierarchicalGraph` - Full hierarchical graph
  - `trajectory: Trajectory` - Trajectory defining node subset
- **Returns**: PyG Data object containing only nodes and edges in trajectory

## Dependencies
- **Internal**:
  - `src.data.structures` - Trajectory, HierarchicalGraph dataclasses
- **External**:
  - `torch` - PyTorch tensors and operations
  - `torch_geometric` - PyG graph layers (GCNConv, GATConv, GINConv, RGCNConv) and Data structures
