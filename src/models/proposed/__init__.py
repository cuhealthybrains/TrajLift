"""Proposed hierarchical trajectory classification model.

This module implements a modular hierarchical trajectory model with:
- SubstrateEncoder: Encodes static graph structure per level
- TrajectoryLifter: Lifts and builds TrajectoryGraph at each level
- SeqEncoderWrapper: Unified sequence/graph encoder interface
- HierarchicalFusion: Combines level representations
- PositionFusion: Combines levels at each position (level-first mode)

SeqEncoder Types:
- Sequence-based: lstm, transformer, sum_pool, mean_pool
- Graph-based: graphormer, gat (uses graph view from TrajectoryGraph)

Fusion Orders:
- time_first: Sequence encode each level → fuse levels
- level_first: Fuse levels at each position → sequence encode

Usage:
    from src.models.proposed import ProposedModel

    # Time-first mode with LSTM (default)
    model = ProposedModel.from_config(config, substrate)
    logits = model(batch)

    # With Graphormer seq encoder
    config['trajectory']['seq_encoder']['type'] = 'graphormer'
    model = ProposedModel.from_config(config, substrate)
    logits = model(batch)

    # Level-first mode
    config['fusion']['order'] = 'level_first'
    model = ProposedModel.from_config(config, substrate)
    logits = model(batch)
"""

from .model import ProposedModel
from .substrate_encoder import SubstrateEncoder, create_substrate_encoder
from .trajectory_encoder import (
    TrajectoryEncoder,
    create_trajectory_encoder,
    lift_trajectory_pointwise,
    lift_trajectory_coalesced,
)
from .lifter import (
    TrajectoryLifter,
    create_trajectory_lifter,
    lift_trajectory_pointwise as lifter_pointwise,
    lift_trajectory_coalesced as lifter_coalesced,
)
from .trajectory_graph import (
    TrajectoryGraph,
    build_trajectory_graph,
)
from .seq_encoder import (
    SeqEncoderWrapper,
    GraphormerSeqEncoder,
    GATSeqEncoder,
    create_seq_encoder,
)
from .fusion import (
    # Level fusion (time-first mode)
    ConcatFusion,
    SumFusion,
    AttentionFusion,
    LevelConcatFusion,
    LevelSumFusion,
    LevelAttentionFusion,
    create_fusion,
    create_level_fusion,
    # Position fusion (level-first mode)
    PositionConcatFusion,
    PositionSumFusion,
    PositionAttentionFusion,
    create_position_fusion,
)
# Spectral mode modules
from .spectral_substrate_encoder import (
    SpectralSubstrateEncoder,
    create_spectral_substrate_encoder,
)
from .diffusion_lifter import (
    DiffusionLifter,
    create_diffusion_lifter,
)

__all__ = [
    # Main model
    "ProposedModel",
    # Substrate encoder
    "SubstrateEncoder",
    "create_substrate_encoder",
    # Trajectory encoder (backward compat)
    "TrajectoryEncoder",
    "create_trajectory_encoder",
    "lift_trajectory_pointwise",
    "lift_trajectory_coalesced",
    # Trajectory lifter
    "TrajectoryLifter",
    "create_trajectory_lifter",
    # Trajectory graph
    "TrajectoryGraph",
    "build_trajectory_graph",
    # Sequence encoder
    "SeqEncoderWrapper",
    "GraphormerSeqEncoder",
    "GATSeqEncoder",
    "create_seq_encoder",
    # Level fusion modules
    "ConcatFusion",
    "SumFusion",
    "AttentionFusion",
    "LevelConcatFusion",
    "LevelSumFusion",
    "LevelAttentionFusion",
    "create_fusion",
    "create_level_fusion",
    # Position fusion modules
    "PositionConcatFusion",
    "PositionSumFusion",
    "PositionAttentionFusion",
    "create_position_fusion",
    # Spectral mode modules
    "SpectralSubstrateEncoder",
    "create_spectral_substrate_encoder",
    "DiffusionLifter",
    "create_diffusion_lifter",
]
