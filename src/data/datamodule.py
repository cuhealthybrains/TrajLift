"""Data loading utilities for trajectory classification."""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Callable
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from .structures import Trajectory, HierarchicalGraph, load_trajectories


class TrajectoryDataset(Dataset):
    """PyTorch Dataset for trajectory data.

    Loads trajectories from JSONL file and provides tensor batches.

    Args:
        trajectories: List of Trajectory objects
        substrate: HierarchicalGraph for node encoding
        split: Optional filter for train/val/test split
        min_length: Minimum trajectory length (filters out shorter ones)
    """

    def __init__(
        self,
        trajectories: List[Trajectory],
        substrate: HierarchicalGraph,
        split: Optional[str] = None,
        min_length: int = 1,
    ):
        self.substrate = substrate

        # Filter by split if specified
        if split is not None:
            self.trajectories = [t for t in trajectories if t.split == split]
        else:
            self.trajectories = trajectories

        # Filter by minimum length (required for GNN models that need edges)
        if min_length > 1:
            before_count = len(self.trajectories)
            self.trajectories = [t for t in self.trajectories if len(t.items) >= min_length]
            filtered_count = before_count - len(self.trajectories)
            if filtered_count > 0:
                print(f"  Filtered {filtered_count} trajectories with length < {min_length}")

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single trajectory as tensors.

        Returns:
            Dictionary containing:
                - 'node_ids': LongTensor [T] - node indices
                - 'deltas': FloatTensor [T-1] - time deltas
                - 'label': LongTensor [] - class label
                - 'length': LongTensor [] - sequence length
        """
        traj = self.trajectories[idx]

        # Convert node IDs to indices (only item-level nodes)
        node_ids = torch.tensor(
            [self.substrate.encode_node(n) for n in traj.items],
            dtype=torch.long,
        )

        # Convert deltas to tensor
        deltas = torch.tensor(traj.deltas, dtype=torch.float32)

        # Label
        label = torch.tensor(traj.label, dtype=torch.long)

        # Sequence length
        length = torch.tensor(len(traj.items), dtype=torch.long)

        return {
            "node_ids": node_ids,
            "deltas": deltas,
            "label": label,
            "length": length,
        }

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str,
        substrate: HierarchicalGraph,
        split: Optional[str] = None,
    ) -> "TrajectoryDataset":
        """Create dataset from JSONL file.

        Args:
            jsonl_path: Path to trajectories JSONL file
            substrate: HierarchicalGraph for node encoding
            split: Optional filter for train/val/test

        Returns:
            TrajectoryDataset instance
        """
        trajectories = load_trajectories(jsonl_path)
        return cls(trajectories, substrate, split)


def collate_trajectories(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Collate function for batching trajectories.

    Pads sequences to the maximum length in the batch.

    Args:
        batch: List of dictionaries from TrajectoryDataset.__getitem__

    Returns:
        Batched dictionary:
            - 'node_ids': LongTensor [B, T_max] - padded node indices
            - 'deltas': FloatTensor [B, T_max-1] - padded time deltas
            - 'labels': LongTensor [B] - class labels
            - 'lengths': LongTensor [B] - actual sequence lengths
    """
    # Get batch size and max sequence length
    batch_size = len(batch)
    max_len = max(item["length"].item() for item in batch)

    # Initialize padded tensors
    node_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    deltas = torch.zeros(batch_size, max_len - 1, dtype=torch.float32)
    labels = torch.zeros(batch_size, dtype=torch.long)
    lengths = torch.zeros(batch_size, dtype=torch.long)

    # Fill in values
    for i, item in enumerate(batch):
        seq_len = item["length"].item()
        node_ids[i, :seq_len] = item["node_ids"]
        deltas[i, : seq_len - 1] = item["deltas"]
        labels[i] = item["label"]
        lengths[i] = seq_len

    return {
        "node_ids": node_ids,
        "deltas": deltas,
        "labels": labels,
        "lengths": lengths,
    }


def create_dataloaders(
    jsonl_path: str,
    substrate: HierarchicalGraph,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    min_length: int = 2,
) -> Dict[str, DataLoader]:
    """Create train/val/test DataLoaders from a single JSONL file.

    Assumes the JSONL file contains trajectories with 'split' field.

    Args:
        jsonl_path: Path to trajectories JSONL file
        substrate: HierarchicalGraph for node encoding
        batch_size: Batch size for all splits
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for GPU transfer
        min_length: Minimum trajectory length (filters out shorter ones)

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    # Load all trajectories once
    all_trajectories = load_trajectories(jsonl_path)

    loaders = {}
    for split in ["train", "val", "test"]:
        dataset = TrajectoryDataset(all_trajectories, substrate, split=split, min_length=min_length)

        if len(dataset) == 0:
            continue

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_trajectories,
            drop_last=False,
        )

    return loaders


class TrajectoryDataModule:
    """Data module for trajectory classification.

    Encapsulates data loading logic for training.

    Supports three modes:
    - **Default (test-set mode)**: Uses the 'split' field in JSONL to create
      train/val/test dataloaders. This is the original behavior.
    - **Cross-validation mode**: Enabled by setting n_cv_folds > 0. Ignores
      the 'split' field, pools all trajectories, and uses StratifiedKFold to
      create train/val splits. Call setup_fold(fold_id) before each fold.
    - **External-split mode**: Enabled by passing split_assignment, a mapping
      from trajectory id to 'train'/'val'/'test'. Overrides the 'split' field
      so that pre-registered participant-level splits can be shared verbatim
      across models and runs.

    Args:
        data_dir: Directory containing trajectories.jsonl and substrate.json
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for GPU transfer
        min_length: Minimum trajectory length (filters out shorter ones)
        n_cv_folds: Number of CV folds (0 = disabled, uses original splits)
        cv_seed: Random seed for CV fold generation (for reproducibility)
        split_assignment: Optional {trajectory_id: split_name} override
    """

    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        min_length: int = 1,
        n_cv_folds: int = 0,
        cv_seed: int = 42,
        split_assignment: Optional[Dict[str, str]] = None,
    ):
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.min_length = min_length
        self.n_cv_folds = n_cv_folds
        self.cv_seed = cv_seed
        self.split_assignment = split_assignment

        if split_assignment is not None and n_cv_folds > 0:
            raise ValueError("split_assignment and n_cv_folds are mutually exclusive")

        self._substrate = None
        self._loaders = None
        self._all_trajectories = None  # cached for CV mode
        self._cv_splits = None  # list of (train_indices, val_indices)
        self._current_fold = None

    @property
    def substrate(self) -> HierarchicalGraph:
        """Get the substrate graph."""
        if self._substrate is None:
            substrate_path = self.data_dir / "substrate.json"
            self._substrate = HierarchicalGraph.load(str(substrate_path))
        return self._substrate

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the substrate graph."""
        return self.substrate.num_items

    @property
    def num_classes(self) -> int:
        """Number of classes (inferred from data)."""
        # Load metadata if available
        metadata_path = self.data_dir / "metadata.json"
        if metadata_path.exists():
            import json
            with open(metadata_path) as f:
                metadata = json.load(f)
            return metadata.get("num_classes", 4)
        return 4  # Default

    def _load_all_trajectories(self) -> List[Trajectory]:
        """Load and cache all trajectories from JSONL."""
        if self._all_trajectories is None:
            jsonl_path = self.data_dir / "trajectories.jsonl"
            self._all_trajectories = load_trajectories(str(jsonl_path))
        return self._all_trajectories

    def _build_cv_splits(self):
        """Pre-compute stratified CV fold indices."""
        if self._cv_splits is not None:
            return
        trajectories = self._load_all_trajectories()
        labels = [t.label for t in trajectories]
        skf = StratifiedKFold(
            n_splits=self.n_cv_folds, shuffle=True, random_state=self.cv_seed
        )
        self._cv_splits = list(skf.split(trajectories, labels))

    def _make_loader(self, trajectories: List[Trajectory], shuffle: bool) -> Optional[DataLoader]:
        """Create a DataLoader from a list of trajectories."""
        dataset = TrajectoryDataset(
            trajectories, self.substrate, split=None, min_length=self.min_length
        )
        if len(dataset) == 0:
            return None
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_trajectories,
            drop_last=False,
        )

    def setup_fold(self, fold_id: int):
        """Set up dataloaders for a specific CV fold.

        Args:
            fold_id: Fold index (0-based)
        """
        assert self.n_cv_folds > 0, "setup_fold() requires n_cv_folds > 0"
        self._build_cv_splits()
        trajectories = self._load_all_trajectories()
        train_idx, val_idx = self._cv_splits[fold_id]
        train_trajs = [trajectories[i] for i in train_idx]
        val_trajs = [trajectories[i] for i in val_idx]

        self._loaders = {}
        train_loader = self._make_loader(train_trajs, shuffle=True)
        if train_loader is not None:
            self._loaders["train"] = train_loader
        val_loader = self._make_loader(val_trajs, shuffle=False)
        if val_loader is not None:
            self._loaders["val"] = val_loader
        # No test loader in CV mode
        self._current_fold = fold_id

    def _setup_external_split(self):
        """Build dataloaders from an externally supplied split assignment."""
        trajectories = self._load_all_trajectories()
        missing = [t.id for t in trajectories if t.id not in self.split_assignment]
        if missing:
            raise ValueError(
                f"{len(missing)} trajectories are absent from the split assignment "
                f"(first few: {missing[:5]})"
            )

        # 'exclude' means the participant is deliberately withheld from this
        # run (used by the nested cross-fitting, where an inner fold must not
        # see the outer test set). Every participant must still be named, so a
        # forgotten id is an error rather than a silent omission.
        grouped = {"train": [], "val": [], "test": [], "exclude": []}
        for traj in trajectories:
            name = self.split_assignment[traj.id]
            if name not in grouped:
                raise ValueError(
                    f"Unknown split name '{name}' for trajectory {traj.id}; "
                    f"expected one of {sorted(grouped)}"
                )
            grouped[name].append(traj)
        grouped.pop("exclude")

        self._loaders = {}
        for name, members in grouped.items():
            loader = self._make_loader(members, shuffle=(name == "train"))
            if loader is not None:
                self._loaders[name] = loader

    def setup(self):
        """Load data and create dataloaders (original split mode)."""
        if self._loaders is not None:
            return

        if self.split_assignment is not None:
            self._setup_external_split()
            return

        jsonl_path = self.data_dir / "trajectories.jsonl"
        self._loaders = create_dataloaders(
            str(jsonl_path),
            self.substrate,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            min_length=self.min_length,
        )

    def _get_train_trajectories(self) -> List[Trajectory]:
        """Get training trajectories for the current mode.

        In CV mode (after setup_fold), returns trajectories in the current
        training fold. In external-split mode, returns the trajectories the
        split assignment marks as 'train'. In default mode, returns
        trajectories with split='train'.

        Statistics derived from this (adaptive tau/gamma initialisation, class
        weights) must never see held-out data, so every mode resolves it here
        rather than reading the JSONL 'split' field directly.
        """
        trajectories = self._load_all_trajectories()
        if self.n_cv_folds > 0 and self._current_fold is not None:
            train_idx, _ = self._cv_splits[self._current_fold]
            return [trajectories[i] for i in train_idx]
        elif self.split_assignment is not None:
            return [t for t in trajectories if self.split_assignment.get(t.id) == "train"]
        else:
            return [t for t in trajectories if t.split == "train"]

    def get_time_stats(self) -> Dict[str, float]:
        """Compute time statistics from training trajectories.

        This is used for adaptive hyperparameter initialization in spectral
        diffusion models. Statistics are computed from the training data only
        to avoid data leakage (respects CV fold boundaries).

        Returns:
            Dict with:
                - mean: Mean time delta
                - std: Standard deviation
                - min: Minimum time delta
                - max: Maximum time delta
                - p50: Median (50th percentile)
                - p90: 90th percentile (used for adaptive gamma)
                - p99: 99th percentile (robust max estimate)
                - count: Total number of time deltas
        """
        train_trajs = self._get_train_trajectories()
        all_deltas = []
        for traj in train_trajs:
            all_deltas.extend(traj.deltas)

        if not all_deltas:
            # Fallback: use all data
            for traj in self._load_all_trajectories():
                all_deltas.extend(traj.deltas)

        if not all_deltas:
            return {
                "mean": 2.5, "std": 3.0, "min": 0.1, "max": 20.0,
                "p50": 1.0, "p90": 10.0, "p99": 15.0, "count": 0,
            }

        arr = np.array(all_deltas)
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

    def train_dataloader(self) -> DataLoader:
        """Get training DataLoader."""
        self.setup()
        return self._loaders.get("train")

    def val_dataloader(self) -> DataLoader:
        """Get validation DataLoader."""
        self.setup()
        return self._loaders.get("val")

    def test_dataloader(self) -> DataLoader:
        """Get test DataLoader."""
        self.setup()
        return self._loaders.get("test")

    def get_class_distribution(self) -> Dict[int, int]:
        """Get class distribution from training data.

        Respects CV fold boundaries when in CV mode.

        Returns:
            Dict mapping class label to count
        """
        train_trajs = self._get_train_trajectories()
        class_counts = {}
        for traj in train_trajs:
            label = traj.label
            class_counts[label] = class_counts.get(label, 0) + 1
        return class_counts

    def compute_class_weights(self, method: str = "inverse") -> list:
        """Compute class weights for handling class imbalance.

        Args:
            method: Weight computation method
                - "inverse": weight_i = n_majority / n_i (default)
                - "balanced": weight_i = n_total / (n_classes * n_i)

        Returns:
            List of weights, one per class (ordered by class index)
        """
        class_counts = self.get_class_distribution()

        if not class_counts:
            raise ValueError("No training data found to compute class weights")

        num_classes = self.num_classes
        n_total = sum(class_counts.values())
        n_max = max(class_counts.values())

        weights = []
        for class_idx in range(num_classes):
            n_i = class_counts.get(class_idx, 1)  # Avoid division by zero

            if method == "inverse":
                # Inverse frequency: weight_i = n_max / n_i
                weight = n_max / n_i
            elif method == "balanced":
                # Balanced (sklearn style): weight_i = n_total / (n_classes * n_i)
                weight = n_total / (num_classes * n_i)
            else:
                raise ValueError(f"Unknown method: {method}. Use 'inverse' or 'balanced'")

            weights.append(weight)

        return weights
