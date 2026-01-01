"""Proposed hierarchical trajectory classification model.

==============================================================================
IMPLEMENTATION DETAILS
==============================================================================

Architecture:
    Module 1 - SubstrateEncoder:
        Encode static hierarchical graph → node embeddings per level
        Options: independent, sum_pool, mean_pool, rgcn

    Module 2 - TrajectoryLifter:
        Lift trajectories to each level, build TrajectoryGraph
        Lifting modes: pointwise, coalesced
        Output: TrajectoryGraph with both graph and sequence views

    Module 3 - SeqEncoder + Fusion:
        Two fusion orders:
        - time_first: SeqEnc per level → LevelFusion
        - level_first: PositionFusion → SeqEnc

        SeqEncoder types:
        - Sequence-based: lstm, transformer, sum_pool, mean_pool
        - Graph-based: graphormer, gat (uses graph view from TrajectoryGraph)

    Classifier:
        MLP head for classification

Key Design Choices:
    - Modular architecture for ablation studies
    - All components configurable via config dict
    - Returns attention weights for interpretability (if attention fusion)
    - Substrate encoding is cacheable during evaluation
    - Supports both time-first and level-first fusion orders
    - SeqEncoder can use either sequence view or graph view from TrajectoryGraph

==============================================================================
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple

from .substrate_encoder import SubstrateEncoder, create_substrate_encoder
from .trajectory_encoder import TrajectoryEncoder, create_trajectory_encoder
from .lifter import TrajectoryLifter, create_trajectory_lifter
from .seq_encoder import SeqEncoderWrapper, create_seq_encoder
from .fusion import create_fusion, create_position_fusion
from .trajectory_graph import TrajectoryGraph
from ..modules.classifiers import create_classifier
from src.data.structures import HierarchicalGraph

# Spectral mode imports (lazy import pattern to avoid circular deps if needed)
# These are imported when spectral mode is explicitly requested
_spectral_imports_done = False
SpectralSubstrateEncoder = None
DiffusionLifter = None
create_diffusion_lifter = None
AdaptiveInitializer = None


def _ensure_spectral_imports():
    """Lazy import spectral modules only when needed."""
    global _spectral_imports_done, SpectralSubstrateEncoder, DiffusionLifter, create_diffusion_lifter, AdaptiveInitializer
    if not _spectral_imports_done:
        from .spectral_substrate_encoder import SpectralSubstrateEncoder as SSE
        from .diffusion_lifter import DiffusionLifter as DL
        from .diffusion_lifter import create_diffusion_lifter as create_dl
        from .adaptive_init import AdaptiveInitializer as AI
        SpectralSubstrateEncoder = SSE
        DiffusionLifter = DL
        create_diffusion_lifter = create_dl
        AdaptiveInitializer = AI
        _spectral_imports_done = True


class ProposedModel(nn.Module):
    """Proposed hierarchical trajectory classification model.

    Combines:
    1. SubstrateEncoder: Encodes static graph to per-level node embeddings
    2. TrajectoryLifter: Lifts and builds TrajectoryGraph at each level
    3. SeqEncoder + Fusion: Either time-first or level-first
    4. Classifier: MLP for final classification

    Fusion Order:
    - time_first: Sequence encode each level → fuse levels
    - level_first: Fuse levels at each position → sequence encode

    Args:
        substrate: HierarchicalGraph instance
        embed_dim: Initial embedding dimension
        hidden_dim: Hidden dimension throughout
        time_dim: Time2Vec embedding dimension (0 to disable)
        num_classes: Number of output classes
        substrate_type: SubstrateEncoder type ('independent', 'sum_pool', 'mean_pool', 'rgcn',
                        'unified_gcn', 'unified_gat', 'unified_gin')
        gnn_type: GNN type for substrate encoder ('gcn', 'gat', 'gin')
        num_gnn_layers: Number of GNN layers
        lifting_mode: Trajectory lifting mode ('pointwise', 'coalesced')
        seq_encoder_type: Sequence encoder type
            - Sequence-based: 'sum_pool', 'mean_pool', 'lstm', 'transformer'
            - Graph-based: 'graphormer', 'gat'
        seq_encoder_layers: Number of layers for encoder
        fusion_order: Fusion order ('time_first', 'level_first')
        fusion_type: Level fusion type for time_first ('concat', 'sum', 'attention')
        position_fusion_type: Position fusion type for level_first ('concat', 'sum', 'attention')
        dropout: Dropout rate
        num_levels: Number of hierarchy levels (default: 3)
        max_degree: Maximum degree for graphormer centrality encoding
        max_distance: Maximum distance for graphormer spatial encoding
        use_embedding: If True, use nn.Embedding; if False, use one-hot + nn.Linear
        transformer_pool: Pooling strategy for transformer encoder ('mean' or 'sum', default: 'mean')
        new_time: If True, use separated dwell/transition time encoding (default: False)
        fused_projection: If True and new_time=True, use simplified fusion:
            concat(node_emb, dwell_emb, trans_emb) -> Linear -> hidden_dim.
            This outputs position_emb directly in hidden_dim, avoiding extra projection
            in sequence encoders. (default: False)
    """

    # Graph-based encoder types that need distances computed
    GRAPH_ENCODER_TYPES = {"graphormer", "gat"}

    def __init__(
        self,
        substrate: HierarchicalGraph,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        time_dim: int = 16,
        num_classes: int = 4,
        substrate_type: str = "sum_pool",
        gnn_type: str = "gcn",
        num_gnn_layers: int = 2,
        lifting_mode: str = "coalesced",
        seq_encoder_type: str = "lstm",
        seq_encoder_layers: int = 2,
        seq_encoder_heads: int = 4,
        fusion_order: str = "time_first",
        fusion_type: str = "attention",
        position_fusion_type: str = "concat",
        dropout: float = 0.1,
        num_levels: int = 3,
        classifier_type: str = "mlp",
        pooling_mode: str = "single",
        # Graph encoder specific params
        max_degree: int = 32,
        max_distance: int = 16,
        # Substrate encoder params
        use_embedding: bool = True,
        # Optional normalization/dropout (default OFF for backward compatibility)
        substrate_final_norm: bool = False,
        embed_dropout: float = 0.0,
        seq_encoder_final_norm: bool = False,
        # Set pooling for vocabulary diversity (sequence encoders only)
        set_pooling: str = "none",
        # Transformer pooling strategy
        transformer_pool: str = "mean",
        # New time mode: separate dwell/transition times (default OFF)
        new_time: bool = False,
        # Fused projection: concat(node_emb, dwell_emb, trans_emb) -> hidden_dim
        # Only works with new_time=True (default OFF)
        fused_projection: bool = False,
        # Spectral mode parameters (NEW - only used when substrate_type="spectral")
        lifter_type: str = "standard",  # "standard" or "diffusion"
        learnable_adjacency: bool = False,  # Learn edge weights in spectral mode
        num_diffusion_scales: int = 3,  # Number of diffusion scales
        diffusion_time_modulated: bool = True,  # Modulate by latency
        latency_max: float = 20.0,  # Max latency for clipping (seconds)
        use_log_time: bool = True,  # Apply log(1+t) transform to time
        spec_fusion_type: str = "concat",  # 'concat', 'superposition', or 'residual'
        spectral_accumulation: str = "none",  # 'none', 'add', 'concat', 'gate'
        mean_latency: float = 2.5,  # Mean latency for time normalization
        time_gamma: float = 1.0,  # Scaling factor for time modulation
        # Adaptive initialization parameters
        adaptive_init: bool = False,  # If True, compute hyperparams from data/graph
        time_stats: Optional[Dict[str, float]] = None,  # Time statistics for adaptive init
        log_tau_init: Optional[list] = None,  # Externally computed log_tau initialization
        # Time residual mode (for explicit time signal extraction)
        time_residual: bool = False,  # If True, use DiffusionLifterWithTimeResidual
        # Normalize Z_mod and Z_time separately (only for time_residual mode)
        normalize_separately: bool = True,  # If True, apply LayerNorm to Z_mod and Z_time separately
        # Scale fusion type: "gate_residual" (Identity Highway) or "concat"
        scale_fusion_type: str = "gate_residual",
        # Scale selection: list of canonical scale indices (e.g., [0,2] for micro+macro)
        selected_scales: Optional[list] = None,
    ):
        super().__init__()

        self.substrate = substrate
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.fusion_order = fusion_order.lower()
        self.pooling_mode = pooling_mode.lower()
        self.seq_encoder_type = seq_encoder_type.lower()

        # Check if using spectral mode
        self._is_spectral_mode = substrate_type.lower() == "spectral"

        # Check if using graph-based encoder
        self._is_graph_encoder = self.seq_encoder_type in self.GRAPH_ENCODER_TYPES

        # Set num_levels based on mode
        # Spectral mode: hierarchy is encoded in kernel, only 1 level
        # Standard mode: use provided num_levels
        if self._is_spectral_mode:
            self.num_levels = 1
        else:
            self.num_levels = num_levels

        # Module 1: Substrate Encoder
        if self._is_spectral_mode:
            # SPECTRAL MODE: Use SpectralSubstrateEncoder
            _ensure_spectral_imports()
            self.substrate_encoder = SpectralSubstrateEncoder(
                substrate=substrate,
                hidden_dim=hidden_dim,
                learnable_adjacency=learnable_adjacency,
            )
        else:
            # STANDARD MODE: Use existing substrate encoder
            self.substrate_encoder = create_substrate_encoder(
                substrate=substrate,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_gnn_layers=num_gnn_layers,
                gnn_type=gnn_type,
                encoder_type=substrate_type,
                dropout=dropout,
                use_embedding=use_embedding,
                use_final_norm=substrate_final_norm,
            )

        # Store spectral_accumulation mode for seq_encoder
        self._spectral_accumulation = spectral_accumulation

        # Adaptive initialization for spectral mode
        if self._is_spectral_mode and adaptive_init and time_stats is not None:
            _ensure_spectral_imports()
            initializer = AdaptiveInitializer(
                substrate=substrate,
                time_stats=time_stats,
                target_tau_ratio=3.0,  # τ varies by 3x across time range
                verbose=True,
            )
            # Print detailed initialization report
            initializer.print_initialization_report()
            # Get adaptive hyperparameters
            adaptive_params = initializer.get_all_hyperparams()
            # Override config values with adaptive values
            mean_latency = adaptive_params["mean_latency"]
            latency_max = adaptive_params["latency_max"]
            time_gamma = adaptive_params["time_gamma"]
            log_tau_init = adaptive_params["log_tau_init"]
        elif log_tau_init is None:
            # Use default log_tau initialization if not provided
            log_tau_init = None

        # Module 2: Trajectory Lifter
        if self._is_spectral_mode and lifter_type.lower() == "diffusion":
            # SPECTRAL DIFFUSION MODE: Use DiffusionLifter or variants
            _ensure_spectral_imports()
            self.lifter = create_diffusion_lifter(
                substrate=substrate,
                substrate_encoder=self.substrate_encoder,
                hidden_dim=hidden_dim,
                num_scales=num_diffusion_scales,
                time_modulated=diffusion_time_modulated,
                dropout=dropout,
                latency_max=latency_max,
                use_log_time=use_log_time,
                spec_fusion_type=spec_fusion_type,
                spectral_accumulation=spectral_accumulation,
                mean_latency=mean_latency,
                time_gamma=time_gamma,
                log_tau_init=log_tau_init,
                time_residual=time_residual,
                normalize_separately=normalize_separately,
                scale_fusion_type=scale_fusion_type,
                selected_scales=selected_scales,
            )
        else:
            # STANDARD MODE: Use existing trajectory lifter
            # For graph-based encoders, we need to compute distances
            self.lifter = create_trajectory_lifter(
                substrate=substrate,
                hidden_dim=hidden_dim,
                time_dim=time_dim,
                lifting_mode=lifting_mode,
                compute_distances=self._is_graph_encoder,
                embed_dropout=embed_dropout,
                new_time=new_time,
                fused_projection=fused_projection,
            )

        # Module 3: Sequence Encoder
        seq_input_dim = self.lifter.output_dim  # hidden_dim + time_dim
        self.seq_encoder = create_seq_encoder(
            input_dim=seq_input_dim,
            hidden_dim=hidden_dim,
            encoder_type=seq_encoder_type,
            num_layers=seq_encoder_layers,
            num_heads=seq_encoder_heads,
            dropout=dropout,
            pooling_mode=pooling_mode,
            # Graph encoder params
            max_degree=max_degree,
            max_distance=max_distance,
            time_dim=time_dim,
            use_final_norm=seq_encoder_final_norm,
            set_pooling=set_pooling,
            transformer_pool=transformer_pool,
            # Spectral accumulation fusion
            spectral_accumulation=spectral_accumulation,
        )

        # Get actual output dim from seq_encoder (may be 3*hidden_dim if multi-pooling)
        seq_output_dim = self.seq_encoder.output_dim

        # Module 4: Fusion (depends on fusion_order)
        if self.fusion_order == "time_first":
            # Level fusion: fuse per-level embeddings after seq encoding
            self.fusion = create_fusion(
                fusion_type=fusion_type,
                hidden_dim=hidden_dim,
                num_levels=num_levels,
                dropout=dropout,
                input_dim=seq_output_dim,  # May be 3*hidden_dim if multi-pooling
            )
            self.position_fusion = None
        else:
            # Position fusion: fuse position embeddings before seq encoding
            self.fusion = None
            self.position_fusion = create_position_fusion(
                fusion_type=position_fusion_type,
                hidden_dim=seq_input_dim,  # Position embeddings dimension
                num_levels=num_levels,
                dropout=dropout,
            )

        # Classifier
        self.classifier = create_classifier(
            input_dim=hidden_dim,
            num_classes=num_classes,
            classifier_type=classifier_type,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        # Cache for substrate encoding
        self._cached_node_embeddings: Optional[Dict[int, torch.Tensor]] = None
        self._use_cache = False

        # For backward compatibility, also store trajectory_encoder
        # This wraps lifter + seq_encoder in time_first mode
        self._trajectory_encoder = None

    @property
    def trajectory_encoder(self):
        """Backward compatibility: return TrajectoryEncoder equivalent."""
        if self._trajectory_encoder is None:
            # Create a wrapper that mimics TrajectoryEncoder behavior
            self._trajectory_encoder = _TrajectoryEncoderCompat(
                self.lifter, self.seq_encoder
            )
        return self._trajectory_encoder

    def enable_substrate_cache(self):
        """Enable caching of substrate embeddings (useful for evaluation)."""
        self._use_cache = True
        self._cached_node_embeddings = None

    def disable_substrate_cache(self):
        """Disable caching of substrate embeddings."""
        self._use_cache = False
        self._cached_node_embeddings = None

    def forward(
        self, batch: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            batch: Dictionary containing:
                - 'node_ids': LongTensor [B, T] - padded node indices
                - 'deltas': FloatTensor [B, T-1] - padded time deltas
                - 'lengths': LongTensor [B] - actual sequence lengths
                - 'labels': LongTensor [B] - class labels (optional)

        Returns:
            logits: FloatTensor [B, num_classes]
        """
        logits, _ = self.forward_with_attention(batch)
        return logits

    def forward_with_attention(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass with attention weights.

        Args:
            batch: Same as forward()

        Returns:
            logits: FloatTensor [B, num_classes]
            attention_weights: FloatTensor [B, num_levels] or None
        """
        # Step 1: Encode substrate (can be cached for eval)
        if self._use_cache and self._cached_node_embeddings is not None:
            node_embeddings = self._cached_node_embeddings
        else:
            node_embeddings = self.substrate_encoder()  # {level: [N, D]}
            if self._use_cache:
                self._cached_node_embeddings = {
                    k: v.detach() for k, v in node_embeddings.items()
                }

        # Step 2: Lift trajectories and build TrajectoryGraph at each level
        graphs = self.lifter(node_embeddings, batch)
        # graphs: {level: TrajectoryGraph}

        # Step 3: Fusion order branching
        if self.fusion_order == "time_first":
            # SeqEnc per level, then LevelFusion
            level_embeddings = {}
            for level in range(self.num_levels):
                level_embeddings[level] = self.seq_encoder(graphs[level])
            fused, attn_weights = self.fusion(level_embeddings)
        else:
            # PositionFusion, then SeqEnc
            # Extract sequence views for position fusion
            position_emb = {level: graphs[level].position_emb for level in range(self.num_levels)}
            level_lengths = {level: graphs[level].lengths for level in range(self.num_levels)}

            fused_seq, fused_lengths = self.position_fusion(
                position_emb, level_lengths
            )
            fused = self.seq_encoder(fused_seq, fused_lengths)
            attn_weights = None

        # Step 4: Classify
        logits = self.classifier(fused)

        return logits, attn_weights

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get trajectory embeddings (before classification head).

        Args:
            batch: Same as forward()

        Returns:
            embeddings: FloatTensor [B, hidden_dim]
        """
        # Encode substrate
        node_embeddings = self.substrate_encoder()

        # Lift trajectories
        graphs = self.lifter(node_embeddings, batch)

        # Fusion
        if self.fusion_order == "time_first":
            level_embeddings = {}
            for level in range(self.num_levels):
                level_embeddings[level] = self.seq_encoder(graphs[level])
            fused, _ = self.fusion(level_embeddings)
        else:
            position_emb = {level: graphs[level].position_emb for level in range(self.num_levels)}
            level_lengths = {level: graphs[level].lengths for level in range(self.num_levels)}

            fused_seq, fused_lengths = self.position_fusion(
                position_emb, level_lengths
            )
            fused = self.seq_encoder(fused_seq, fused_lengths)

        return fused

    def get_level_embeddings(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[int, torch.Tensor]:
        """Get per-level trajectory embeddings (for visualization).

        Only available in time_first mode.

        Args:
            batch: Same as forward()

        Returns:
            Dict mapping level (0, 1, 2) to embeddings [B, hidden_dim]
        """
        node_embeddings = self.substrate_encoder()
        graphs = self.lifter(node_embeddings, batch)

        level_embeddings = {}
        for level in range(self.num_levels):
            level_embeddings[level] = self.seq_encoder(graphs[level])

        return level_embeddings

    def get_attention_weights(
        self, batch: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Get fusion attention weights (for interpretability).

        Only available in time_first mode with attention fusion.

        Args:
            batch: Same as forward()

        Returns:
            attention_weights: FloatTensor [B, num_levels] or None
        """
        _, attn_weights = self.forward_with_attention(batch)
        return attn_weights

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        substrate: HierarchicalGraph,
        time_stats: Optional[Dict[str, float]] = None,
    ) -> "ProposedModel":
        """Create model from configuration dictionary.

        Supports two config formats:
        1. New modular format (preferred):
           - substrate.embed_dim, substrate.hidden_dim
           - trajectory.time_dim, trajectory.seq_encoder.hidden_dim
           - fusion.hidden_dim
           - classifier.hidden_dim

        2. Legacy global format (backward compatible):
           - Global embed_dim, hidden_dim, time_dim

        Args:
            config: Dictionary with model hyperparameters
                - num_classes: Number of classes
                - num_levels: Number of hierarchy levels
                - dropout: Default dropout rate
                - substrate: Dict with substrate encoder config
                    - type: 'independent', 'sum_pool', 'mean_pool', 'rgcn',
                            'unified_gcn', 'unified_gat', 'unified_gin'
                    - gnn_type: 'gcn', 'gat', 'gin'
                    - num_layers: Number of GNN layers
                    - embed_dim: Initial embedding dimension (NEW)
                    - hidden_dim: Output dimension (NEW)
                    - use_embedding: If True, use nn.Embedding; if False, use one-hot + Linear
                - trajectory: Dict with trajectory encoder config
                    - lifting_mode: 'pointwise', 'coalesced'
                    - time_dim: Time2Vec dimension (NEW)
                    - adaptive_init: If True, compute hyperparams from data/graph
                    - seq_encoder: Dict with seq encoder config
                        - type: 'sum_pool', 'mean_pool', 'lstm', 'transformer', 'graphormer', 'gat'
                        - num_layers: Number of layers
                        - num_heads: Number of attention heads
                        - hidden_dim: Hidden dimension (NEW)
                        - max_degree: Max degree for graphormer
                        - max_distance: Max distance for graphormer
                        - dropout: Dropout rate
                        - set_pooling: 'none' (default), 'add', 'concat', 'gate'
                - fusion: Dict with fusion config
                    - order: 'time_first' or 'level_first'
                    - type: 'concat', 'sum', 'gated', 'attention'
                    - position_type: 'concat', 'sum', 'gated', 'attention'
                    - hidden_dim: Output dimension (NEW)
                - classifier: Dict with classifier config (NEW)
                    - hidden_dim: Input dimension
            substrate: HierarchicalGraph instance
            time_stats: Optional time statistics from data for adaptive initialization

        Returns:
            ProposedModel instance
        """
        # Extract nested configs
        substrate_config = config.get("substrate", {})
        trajectory_config = config.get("trajectory", {})
        seq_encoder_config = trajectory_config.get("seq_encoder", {})
        fusion_config = config.get("fusion", {})
        classifier_config = config.get("classifier", {})

        # Support both new modular format and legacy global format
        # Priority: module-specific > global > default

        # embed_dim: substrate.embed_dim > global embed_dim > 32
        embed_dim = substrate_config.get("embed_dim", config.get("embed_dim", 32))

        # hidden_dim: use global as fallback, modules can override
        global_hidden_dim = config.get("hidden_dim", 128)
        substrate_hidden_dim = substrate_config.get("hidden_dim", global_hidden_dim)
        seq_hidden_dim = seq_encoder_config.get("hidden_dim", global_hidden_dim)
        fusion_hidden_dim = fusion_config.get("hidden_dim", seq_hidden_dim)  # Default to seq output

        # time_dim: trajectory.time_dim > global time_dim > 16
        time_dim = trajectory_config.get("time_dim", config.get("time_dim", 16))

        # Validate dimension compatibility
        # For now, we assume all hidden_dim should be the same
        # If they differ, use seq_encoder output as the standard
        if substrate_hidden_dim != seq_hidden_dim:
            print(f"Warning: substrate.hidden_dim ({substrate_hidden_dim}) != "
                  f"seq_encoder.hidden_dim ({seq_hidden_dim}). "
                  f"This may cause dimension mismatch.")

        return cls(
            substrate=substrate,
            embed_dim=embed_dim,
            hidden_dim=seq_hidden_dim,  # Use seq_encoder's hidden_dim as main
            time_dim=time_dim,
            num_classes=config.get("num_classes", 4),
            substrate_type=substrate_config.get("type", "sum_pool"),
            gnn_type=substrate_config.get("gnn_type", "gcn"),
            num_gnn_layers=substrate_config.get("num_layers", 2),
            lifting_mode=trajectory_config.get("lifting_mode", "coalesced"),
            seq_encoder_type=seq_encoder_config.get("type", "lstm"),
            seq_encoder_layers=seq_encoder_config.get("num_layers", 2),
            seq_encoder_heads=seq_encoder_config.get("num_heads", 4),
            fusion_order=fusion_config.get("order", "time_first"),
            fusion_type=fusion_config.get("type", "attention"),
            position_fusion_type=fusion_config.get("position_type", "concat"),
            dropout=config.get("dropout", 0.1),
            num_levels=config.get("num_levels", 3),
            classifier_type=classifier_config.get("type", config.get("classifier_type", "mlp")),
            pooling_mode=seq_encoder_config.get("pooling_mode", config.get("pooling_mode", "single")),
            # Graph encoder params
            max_degree=seq_encoder_config.get("max_degree", 32),
            max_distance=seq_encoder_config.get("max_distance", 16),
            # Substrate encoder params
            use_embedding=substrate_config.get("use_embedding", True),
            # Optional normalization/dropout (default OFF for backward compatibility)
            substrate_final_norm=substrate_config.get("final_norm", False),
            embed_dropout=trajectory_config.get("embed_dropout", 0.0),
            seq_encoder_final_norm=seq_encoder_config.get("final_norm", False),
            # Set pooling for vocabulary diversity
            set_pooling=seq_encoder_config.get("set_pooling", "none"),
            # Transformer pooling strategy
            transformer_pool=seq_encoder_config.get("transformer_pool", "mean"),
            # New time mode: separate dwell/transition times (default OFF)
            new_time=trajectory_config.get("new_time", False),
            # Fused projection: concat(node_emb, dwell_emb, trans_emb) -> hidden_dim
            fused_projection=trajectory_config.get("fused_projection", False),
            # Spectral mode parameters (NEW - only used when substrate.type="spectral")
            lifter_type=trajectory_config.get("lifter_type", "standard"),
            learnable_adjacency=substrate_config.get("learnable_adjacency", False),
            num_diffusion_scales=trajectory_config.get("num_scales", 3),
            diffusion_time_modulated=trajectory_config.get("time_modulated", True),
            latency_max=trajectory_config.get("latency_max", 20.0),
            use_log_time=trajectory_config.get("use_log_time", True),
            spec_fusion_type=trajectory_config.get("spec_fusion_type", "concat"),
            spectral_accumulation=trajectory_config.get("spectral_accumulation", "none"),
            mean_latency=trajectory_config.get("mean_latency", 2.5),
            time_gamma=trajectory_config.get("time_gamma", 1.0),
            # Adaptive initialization parameters
            adaptive_init=trajectory_config.get("adaptive_init", False),
            time_stats=time_stats,
            # Time residual mode
            time_residual=trajectory_config.get("time_residual", False),
            # Normalize Z_mod and Z_time separately (default True for time_residual mode)
            normalize_separately=trajectory_config.get("normalize_separately", True),
            # Scale fusion type: "gate_residual" (Identity Highway) or "concat"
            scale_fusion_type=trajectory_config.get("scale_fusion_type", "gate_residual"),
            # Scale selection: list of canonical scale indices (e.g., [0,2] for micro+macro)
            selected_scales=trajectory_config.get("selected_scales", None),
        )


class _TrajectoryEncoderCompat(nn.Module):
    """Backward compatibility wrapper for TrajectoryEncoder interface.

    Wraps Lifter + SeqEncoder to provide the same interface as TrajectoryEncoder.
    """

    def __init__(self, lifter: TrajectoryLifter, seq_encoder: SeqEncoderWrapper):
        super().__init__()
        self.lifter = lifter
        self.seq_encoder = seq_encoder

    def forward(
        self,
        node_embeddings: Dict[int, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        """Encode trajectories at all hierarchy levels.

        Args:
            node_embeddings: Dict from SubstrateEncoder
            batch: Dictionary containing node_ids, deltas, lengths

        Returns:
            Dict mapping level (0, 1, 2) to trajectory embeddings [B, hidden_dim]
        """
        graphs = self.lifter(node_embeddings, batch)

        level_embeddings = {}
        for level, graph in graphs.items():
            level_embeddings[level] = self.seq_encoder(graph)

        return level_embeddings
