"""Structure-Time XOR Trap (High-Level) dataset generation.

This is a variant of the XOR Trap where Intra/Inter classification is based on
DOMAIN (level 2) instead of CATEGORY (level 1).

Key Difference:
- Original XOR Trap: Intra = same Category, Inter = different Category
- XOR Trap High: Intra = same Domain, Inter = different Domain

This tests GNN receptive field:
- To detect Category membership: 1-hop neighbor aggregation
- To detect Domain membership: 2-hop neighbor aggregation required

Expected Results:
- 1-layer GNNs should fail (can't see domain structure)
- 2+ layer GNNs or models with explicit hierarchy encoding should succeed
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import random

from ..structures import HierarchicalGraph, Trajectory
from ..substrate import build_test_substrate


@dataclass
class XORTrapHighConfig:
    """Configuration for the XOR Trap High dataset.

    Attributes:
        samples_per_class: Number of trajectories per class (default 1000 for 2000 total)
        sequence_length: Fixed sequence length (default 12)
        train_ratio: Fraction for training set (default 0.70)
        val_ratio: Fraction for validation set (default 0.15)
        fast_mean: Mean for fast time intervals (default 0.5)
        fast_std: Std for fast time intervals (default 0.1)
        slow_mean: Mean for slow time intervals (default 3.0)
        slow_std: Std for slow time intervals (default 0.5)
        seed: Random seed for reproducibility
    """
    samples_per_class: int = 1000
    sequence_length: int = 12
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    fast_mean: float = 0.5
    fast_std: float = 0.1
    slow_mean: float = 3.0
    slow_std: float = 0.5
    seed: int = 42


CLASS_NAMES = {
    0: "Coherent",
    1: "Chaotic",
}


class XORTrapHighGenerator:
    """Generator for the Structure-Time XOR Trap (High-Level) dataset.

    Uses DOMAIN membership instead of CATEGORY membership for Intra/Inter classification.
    """

    def __init__(
        self,
        graph: Optional[HierarchicalGraph] = None,
        seed: Optional[int] = None,
    ):
        """Initialize generator.

        Args:
            graph: Hierarchical graph to generate trajectories on.
                   If None, uses the standard 2-4-16 test graph.
            seed: Random seed for reproducibility.
        """
        self.graph = graph or build_test_substrate()
        self.rng = random.Random(seed)

        # Build domain -> items mapping
        self.domain_items: Dict[str, List[str]] = {}
        for item in self.graph.item_nodes:
            domain = self.graph.get_domain(item)
            if domain not in self.domain_items:
                self.domain_items[domain] = []
            self.domain_items[domain].append(item)

        self.domains = list(self.domain_items.keys())

        # Build item -> domain mapping for quick lookup
        self.item_to_domain: Dict[str, str] = {}
        for item in self.graph.item_nodes:
            self.item_to_domain[item] = self.graph.get_domain(item)

    def _sample_fast_time(self, config: XORTrapHighConfig) -> float:
        """Sample from the fast time distribution (Gaussian)."""
        t = max(0.01, self.rng.gauss(config.fast_mean, config.fast_std))
        return round(t, 3)

    def _sample_slow_time(self, config: XORTrapHighConfig) -> float:
        """Sample from the slow time distribution (Gaussian)."""
        t = max(0.1, self.rng.gauss(config.slow_mean, config.slow_std))
        return round(t, 3)

    def _get_intra_domain_items(self, item: str) -> List[str]:
        """Get items in the same domain (excluding self)."""
        domain = self.item_to_domain[item]
        return [i for i in self.domain_items[domain] if i != item]

    def _get_inter_domain_items(self, item: str) -> List[str]:
        """Get items in different domains."""
        domain = self.item_to_domain[item]
        result = []
        for other_domain, items in self.domain_items.items():
            if other_domain != domain:
                result.extend(items)
        return result

    def generate_trajectory(
        self,
        config: XORTrapHighConfig,
        label: int,
        traj_id: str,
        split: str = "train",
    ) -> Trajectory:
        """Generate a single XOR trap high trajectory.

        The key logic:
        1. Randomly start at any item
        2. For each step, flip a coin (50/50) to decide Intra vs Inter DOMAIN jump
        3. Assign time based on XOR of label and edge type:
           - Class 0: Intra-Domain=Fast, Inter-Domain=Slow
           - Class 1: Intra-Domain=Slow, Inter-Domain=Fast

        Args:
            config: Generation configuration
            label: Class label (0 or 1)
            traj_id: Trajectory ID
            split: Data split

        Returns:
            Generated trajectory
        """
        # Step 1: Randomly pick starting node
        current = self.rng.choice(self.graph.item_nodes)
        items = [current]
        deltas = []

        # Step 2: Generate path with forced 50/50 Intra/Inter ratio (at DOMAIN level)
        for _ in range(config.sequence_length - 1):
            # Flip a coin to decide Intra or Inter DOMAIN jump
            is_intra = self.rng.random() < 0.5

            if is_intra:
                # Intra-domain: pick from same domain (can be different category)
                candidates = self._get_intra_domain_items(current)
                if not candidates:
                    # Fallback if domain has only one item
                    candidates = self._get_inter_domain_items(current)
                    is_intra = False
            else:
                # Inter-domain: pick from different domain
                candidates = self._get_inter_domain_items(current)

            # Pick next item
            next_item = self.rng.choice(candidates)
            items.append(next_item)

            # Step 3: Assign delta based on XOR logic
            # Class 0 (Coherent): Intra-Domain=Fast, Inter-Domain=Slow
            # Class 1 (Chaotic): Intra-Domain=Slow, Inter-Domain=Fast
            if label == 0:
                if is_intra:
                    delta = self._sample_fast_time(config)
                else:
                    delta = self._sample_slow_time(config)
            else:  # label == 1
                if is_intra:
                    delta = self._sample_slow_time(config)
                else:
                    delta = self._sample_fast_time(config)

            deltas.append(delta)
            current = next_item

        return Trajectory(
            id=traj_id,
            items=items,
            deltas=deltas,
            label=label,
            split=split,
        )

    def generate_batch(
        self,
        config: XORTrapHighConfig,
        label: int,
        count: int,
        id_prefix: str = "traj",
        id_offset: int = 0,
    ) -> List[Trajectory]:
        """Generate a batch of trajectories for one class."""
        trajectories = []
        for i in range(count):
            traj_id = f"{id_prefix}_{id_offset + i:05d}"
            traj = self.generate_trajectory(
                config=config,
                label=label,
                traj_id=traj_id,
            )
            trajectories.append(traj)
        return trajectories


def _assign_splits(
    trajectories: List[Trajectory],
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> List[Trajectory]:
    """Assign train/val/test splits stratified by class."""
    rng = random.Random(seed)

    by_class: Dict[int, List[Trajectory]] = {}
    for traj in trajectories:
        if traj.label not in by_class:
            by_class[traj.label] = []
        by_class[traj.label].append(traj)

    for label, class_trajs in by_class.items():
        rng.shuffle(class_trajs)
        n = len(class_trajs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        for i, traj in enumerate(class_trajs):
            if i < n_train:
                traj.split = "train"
            elif i < n_train + n_val:
                traj.split = "val"
            else:
                traj.split = "test"

    return trajectories


def generate_xor_trap_high_dataset(
    config: Optional[XORTrapHighConfig] = None,
    graph: Optional[HierarchicalGraph] = None,
) -> Tuple[List[Trajectory], Dict]:
    """Generate the 2-class XOR Trap High dataset.

    Args:
        config: Dataset configuration (uses defaults if None)
        graph: Hierarchical graph (uses test graph if None)

    Returns:
        Tuple of (list of trajectories, metadata dict)
    """
    if config is None:
        config = XORTrapHighConfig()

    graph = graph or build_test_substrate()
    generator = XORTrapHighGenerator(graph=graph, seed=config.seed)

    all_trajectories = []
    id_offset = 0

    # Generate Class 0 (Coherent)
    class0_trajs = generator.generate_batch(
        config=config,
        label=0,
        count=config.samples_per_class,
        id_prefix="traj",
        id_offset=id_offset,
    )
    all_trajectories.extend(class0_trajs)
    id_offset += config.samples_per_class

    # Generate Class 1 (Chaotic)
    class1_trajs = generator.generate_batch(
        config=config,
        label=1,
        count=config.samples_per_class,
        id_prefix="traj",
        id_offset=id_offset,
    )
    all_trajectories.extend(class1_trajs)

    # Assign train/val/test splits
    all_trajectories = _assign_splits(
        all_trajectories,
        config.train_ratio,
        config.val_ratio,
        seed=config.seed,
    )

    # Build metadata
    metadata = {
        "name": "xor_trap_high_2class",
        "version": "v2-high",
        "num_classes": 2,
        "class_names": CLASS_NAMES,
        "total_samples": len(all_trajectories),
        "samples_per_class": config.samples_per_class,
        "sequence_length": config.sequence_length,
        "train_ratio": config.train_ratio,
        "val_ratio": config.val_ratio,
        "test_ratio": 1 - config.train_ratio - config.val_ratio,
        "fast_mean": config.fast_mean,
        "fast_std": config.fast_std,
        "slow_mean": config.slow_mean,
        "slow_std": config.slow_std,
        "seed": config.seed,
        "description": "Structure-Time XOR Trap (High-Level): Intra/Inter based on DOMAIN (level 2), not Category",
    }

    return all_trajectories, metadata


def validate_xor_trap_high_statistics(
    trajectories: List[Trajectory],
    graph: Optional[HierarchicalGraph] = None,
) -> Dict:
    """Validate that the dataset has the expected statistics.

    Checks:
    1. Intra/Inter DOMAIN ratio is approximately 50/50 for both classes
    2. Fast/Slow ratio is approximately 50/50 for both classes
    """
    graph = graph or build_test_substrate()

    stats = {0: {"intra": 0, "inter": 0, "fast": 0, "slow": 0},
             1: {"intra": 0, "inter": 0, "fast": 0, "slow": 0}}

    threshold = 1.5  # Time threshold to distinguish fast vs slow

    for traj in trajectories:
        label = traj.label
        for i in range(len(traj.items) - 1):
            item1, item2 = traj.items[i], traj.items[i + 1]
            delta = traj.deltas[i]

            # Check if intra or inter DOMAIN
            is_intra = graph.are_same_domain(item1, item2)
            if is_intra:
                stats[label]["intra"] += 1
            else:
                stats[label]["inter"] += 1

            # Check if fast or slow
            if delta < threshold:
                stats[label]["fast"] += 1
            else:
                stats[label]["slow"] += 1

    results = {}
    for label in [0, 1]:
        total_jumps = stats[label]["intra"] + stats[label]["inter"]
        total_times = stats[label]["fast"] + stats[label]["slow"]

        results[f"class_{label}"] = {
            "intra_ratio": stats[label]["intra"] / total_jumps if total_jumps > 0 else 0,
            "inter_ratio": stats[label]["inter"] / total_jumps if total_jumps > 0 else 0,
            "fast_ratio": stats[label]["fast"] / total_times if total_times > 0 else 0,
            "slow_ratio": stats[label]["slow"] / total_times if total_times > 0 else 0,
            "total_jumps": total_jumps,
        }

    return results


def print_xor_trap_high_summary(
    trajectories: List[Trajectory],
    metadata: Dict,
    graph: Optional[HierarchicalGraph] = None,
):
    """Print summary of generated XOR trap high dataset."""
    print(f"\n{'='*60}")
    print(f"Dataset: {metadata['name']} (v{metadata['version']})")
    print(f"{'='*60}")
    print(f"Description: {metadata['description']}")
    print(f"\nTotal samples: {metadata['total_samples']}")
    print(f"Sequence length: {metadata['sequence_length']}")
    print(f"Number of classes: {metadata['num_classes']}")
    print()

    print("Class distribution:")
    for label, name in metadata['class_names'].items():
        print(f"  Class {label} ({name}): {metadata['samples_per_class']}")
    print()

    print("Timing parameters:")
    print(f"  Fast: N({metadata['fast_mean']}, {metadata['fast_std']})")
    print(f"  Slow: N({metadata['slow_mean']}, {metadata['slow_std']})")
    print()

    # Validate statistics
    stats = validate_xor_trap_high_statistics(trajectories, graph)
    print("XOR Trap High Validation (DOMAIN level, should be ~50/50):")
    for label in [0, 1]:
        class_stats = stats[f"class_{label}"]
        name = CLASS_NAMES[label]
        print(f"  Class {label} ({name}):")
        print(f"    Intra-Domain/Inter-Domain ratio: {class_stats['intra_ratio']:.1%} / {class_stats['inter_ratio']:.1%}")
        print(f"    Fast/Slow ratio: {class_stats['fast_ratio']:.1%} / {class_stats['slow_ratio']:.1%}")
    print()

    # Split distribution
    from .archetypes import get_split_counts
    counts = get_split_counts(trajectories)
    print("Split distribution:")
    for split in ["train", "val", "test"]:
        total = sum(counts[split].values())
        print(f"  {split}: {total} samples")
        for label in sorted(counts[split].keys()):
            print(f"    Class {label}: {counts[split][label]}")
    print()


if __name__ == "__main__":
    # Quick test
    config = XORTrapHighConfig(samples_per_class=100)
    trajectories, metadata = generate_xor_trap_high_dataset(config)
    print_xor_trap_high_summary(trajectories, metadata)

    # Show a few examples
    print("\nExample trajectories:")
    for label in range(2):
        example = next(t for t in trajectories if t.label == label)
        print(f"\nClass {label} ({CLASS_NAMES[label]}):")
        print(f"  Items: {example.items[:6]}...")
        print(f"  Deltas: {[f'{d:.2f}' for d in example.deltas[:5]]}...")
