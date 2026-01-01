#!/usr/bin/env python3
"""CLI for training trajectory classification models.

Usage:
    # Train a single model
    python cli/train.py --model lstm --data-dir data/synthetic --exp-name lstm_run1

    # Train with custom experiment directory
    python cli/train.py --model lstm --data-dir data/synthetic --exp-dir exp/custom --exp-name lstm_run1

    # Train with multiple runs for averaging
    python cli/train.py --model lstm --data-dir data/synthetic --exp-name lstm_avg --num-runs 3

    # Grid search (comma-separated values)
    python cli/train.py --model lstm --data-dir data/synthetic --exp-name lstm_grid \
        --hidden-dim 64,128,256 --learning-rate 0.001,0.0001

    # Cross-validation
    python cli/train.py --model lstm --data-dir data/synthetic --exp-name lstm_cv --n-cv-folds 5
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Dict, Any, List, Optional

import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.datamodule import TrajectoryDataModule
from src.data.structures import HierarchicalGraph
from src.trainer import TrajectoryClassifier, create_model, get_callbacks
from src.utils.seed import seed_everything
from src.utils.metrics import MetricsTracker


def parse_grid_value(value: str) -> List[Any]:
    """Parse a potentially comma-separated string into a list of values.

    Examples:
        "64" -> [64]
        "64,128,256" -> [64, 128, 256]
        "0.001,0.0001" -> [0.001, 0.0001]
    """
    if isinstance(value, (int, float)):
        return [value]

    parts = str(value).split(",")
    result = []
    for p in parts:
        p = p.strip()
        # Try to convert to number
        try:
            if "." in p:
                result.append(float(p))
            else:
                result.append(int(p))
        except ValueError:
            result.append(p)
    return result


def expand_grid_params(params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand parameters with comma-separated values into grid.

    Args:
        params: Dictionary with potentially comma-separated values

    Returns:
        List of parameter dictionaries for each grid combination
    """
    # Find parameters with multiple values
    grid_params = {}
    fixed_params = {}

    for key, value in params.items():
        # Skip nested dicts and lists - keep them as-is
        if isinstance(value, (dict, list)):
            fixed_params[key] = value
            continue

        values = parse_grid_value(value)
        if len(values) > 1:
            grid_params[key] = values
        else:
            fixed_params[key] = values[0]

    if not grid_params:
        return [fixed_params]

    # Generate all combinations
    keys = list(grid_params.keys())
    value_lists = [grid_params[k] for k in keys]

    configs = []
    for combo in product(*value_lists):
        config = fixed_params.copy()
        for key, value in zip(keys, combo):
            config[key] = value
        configs.append(config)

    return configs


def load_model_config(model_name: str, config_dir: str = "configs/model") -> Dict[str, Any]:
    """Load model configuration from YAML file."""
    config_path = Path(config_dir) / f"{model_name}.yaml"
    if not config_path.exists():
        print(f"Warning: Config file {config_path} not found, using defaults")
        return {}

    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_experiment_dir(exp_name: str, base_dir: str = "exp", timestamp: bool = True) -> Path:
    """Create experiment directory, by default suffixed with a timestamp.

    Protocols that address a run by name (the pre-registered splits) pass
    timestamp=False so that the output path is a deterministic function of the
    experiment name, which lets re-runs be detected and skipped.
    """
    name = exp_name
    if timestamp:
        name = f"{exp_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = Path(base_dir) / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def save_experiment_config(
    exp_dir: Path,
    args: argparse.Namespace,
    model_config: Dict[str, Any],
):
    """Save experiment configuration to files."""
    # Save args
    args_dict = vars(args).copy()
    with open(exp_dir / "args.json", "w") as f:
        json.dump(args_dict, f, indent=2, default=str)

    # Save model config
    with open(exp_dir / "model_config.yaml", "w") as f:
        yaml.dump(model_config, f)

    # Copy run command
    with open(exp_dir / "run.sh", "w") as f:
        f.write("#!/bin/bash\n")
        f.write(f"# Experiment: {args.exp_name}\n")
        f.write(f"# Timestamp: {datetime.now().isoformat()}\n\n")
        f.write("python " + " ".join(sys.argv) + "\n")


def train_single_run(
    model_name: str,
    model_config: Dict[str, Any],
    data_module: TrajectoryDataModule,
    exp_dir: Path,
    run_id: int = 0,
    fold_id: Optional[int] = None,
    max_epochs: int = 100,
    patience: int = 10,
    gpus: int = 1,
    seed: int = 42,
) -> Dict[str, float]:
    """Train a single run.

    Returns:
        Dictionary with train/val/test metrics
    """
    # Set seed for this run
    seed_everything(seed + run_id, verbose=0)

    # Create run directory
    run_name = f"run_{run_id}" if fold_id is None else f"fold_{fold_id}_run_{run_id}"
    run_dir = exp_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Setup data module
    data_module.setup()

    # Check if validation data exists
    has_val_data = data_module.val_dataloader() is not None
    monitor_metric = "val/acc" if has_val_data else "train/acc"

    if not has_val_data:
        print(f"    Warning: No validation data found. Using '{monitor_metric}' for monitoring.")

    # Update model config with data-specific values
    config = model_config.copy()
    config["num_nodes"] = data_module.num_nodes
    config["num_classes"] = data_module.num_classes

    # Get time_stats for adaptive initialization (if enabled in config)
    time_stats = None
    trajectory_config = config.get("trajectory", {})
    if trajectory_config.get("adaptive_init", False):
        time_stats = data_module.get_time_stats()
        print(f"    Adaptive init enabled: loaded time statistics (mean={time_stats['mean']:.3f}, p99={time_stats['p99']:.3f})")

    # Process class_weights configuration
    class_weights_config = config.get("class_weights", None)
    class_weights = None

    if class_weights_config is not None:
        if isinstance(class_weights_config, str):
            # Auto-compute weights from data
            method = class_weights_config.lower()
            if method in ["auto", "inverse"]:
                method = "inverse"
            elif method not in ["balanced"]:
                raise ValueError(f"Unknown class_weights method: {class_weights_config}. Use 'auto', 'inverse', or 'balanced'")

            class_weights = data_module.compute_class_weights(method=method)
            class_dist = data_module.get_class_distribution()
            print(f"    Auto-computed class weights ({method}): {[f'{w:.3f}' for w in class_weights]}")
            print(f"    Class distribution: {dict(sorted(class_dist.items()))}")
        elif isinstance(class_weights_config, list):
            # Use manually specified weights
            class_weights = class_weights_config
            print(f"    Using manual class weights: {class_weights}")
        else:
            raise ValueError(f"class_weights must be null, a list, or a string ('auto'/'inverse'/'balanced'), got: {type(class_weights_config)}")

    # Create model
    model = create_model(model_name, config, substrate=data_module.substrate, time_stats=time_stats)

    # Wrap in Lightning module
    classifier = TrajectoryClassifier(
        model=model,
        num_classes=config["num_classes"],
        learning_rate=config.get("learning_rate", 1e-3),
        weight_decay=config.get("weight_decay", 1e-4),
        optimizer=config.get("optimizer", "adam"),
        scheduler=config.get("scheduler", "plateau"),
        scheduler_patience=config.get("scheduler_patience", 5),
        monitor_metric=monitor_metric,
        class_weights=class_weights,
    )

    # Logger
    logger = TensorBoardLogger(
        save_dir=str(exp_dir),
        name="logs",
        version=run_name,
    )

    # Callbacks
    callbacks = get_callbacks(str(run_dir), patience=patience, monitor=monitor_metric)

    # Trainer
    accelerator = "gpu" if gpus > 0 and torch.cuda.is_available() else "cpu"
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=1 if accelerator == "gpu" else "auto",
        callbacks=callbacks,
        logger=logger,
        enable_progress_bar=True,
        deterministic=True,
    )

    # Train
    trainer.fit(
        classifier,
        train_dataloaders=data_module.train_dataloader(),
        val_dataloaders=data_module.val_dataloader() if has_val_data else None,
    )

    # Capture training metrics before test (callback_metrics gets reset)
    # These should always be present after training
    train_loss = trainer.callback_metrics["train/loss"]
    train_acc = trainer.callback_metrics["train/acc"]

    # Get validation metrics if available
    if has_val_data:
        val_loss = trainer.callback_metrics["val/loss"]
        val_acc = trainer.callback_metrics["val/acc"]
    else:
        # Use train metrics as proxy when no validation data
        val_loss = train_loss
        val_acc = train_acc

    # Get best validation score from checkpoint callback
    best_val_acc = None
    best_epoch = None
    for callback in trainer.callbacks:
        if hasattr(callback, "best_model_score") and callback.best_model_score is not None:
            best_val_acc = float(callback.best_model_score)
        if hasattr(callback, "best_model_path") and callback.best_model_path:
            # Extract epoch from checkpoint name
            import re
            match = re.search(r"epoch=(\d+)", callback.best_model_path)
            if match:
                best_epoch = int(match.group(1))

    if best_val_acc is None:
        raise RuntimeError(f"Failed to get best {monitor_metric} from checkpoint callback")

    # Determine if we are in CV mode (no separate test set)
    cv_mode = data_module.n_cv_folds > 0
    test_loader = None if cv_mode else data_module.test_dataloader()

    if test_loader is not None:
        # Standard mode: evaluate on fixed test set
        test_results = trainer.test(
            classifier,
            dataloaders=test_loader,
            ckpt_path="best",
        )
        if not test_results:
            raise RuntimeError("Test returned no results")
        test_loss_val = test_results[0]["test/loss"]
        test_acc_val = test_results[0]["test/acc"]
    else:
        # CV mode: evaluate on val (held-out fold) using best checkpoint
        test_results = trainer.test(
            classifier,
            dataloaders=data_module.val_dataloader(),
            ckpt_path="best",
        )
        if not test_results:
            raise RuntimeError("Test returned no results")
        test_loss_val = test_results[0]["test/loss"]
        test_acc_val = test_results[0]["test/acc"]

    # Extract metrics - these should always be present
    metrics = {
        "train_loss": float(train_loss) if torch.is_tensor(train_loss) else train_loss,
        "train_acc": float(train_acc) if torch.is_tensor(train_acc) else train_acc,
        "val_loss": float(val_loss) if torch.is_tensor(val_loss) else val_loss,
        "val_acc": best_val_acc,  # Use best validation score from checkpoint
        "test_loss": test_loss_val,
        "test_acc": test_acc_val,
        "best_epoch": best_epoch,
        "total_epochs": trainer.current_epoch + 1,
    }

    # Convert tensors to floats
    metrics = {k: float(v) if torch.is_tensor(v) else v for k, v in metrics.items()}

    # Get detailed test metrics (precision, recall, f1, confusion matrix, etc.)
    detailed_metrics = classifier.get_detailed_test_metrics()
    metrics.update({
        "test_auroc": detailed_metrics["auroc"],
        "test_precision_macro": detailed_metrics["precision_macro"],
        "test_recall_macro": detailed_metrics["recall_macro"],
        "test_f1_macro": detailed_metrics["f1_macro"],
        "test_precision_weighted": detailed_metrics["precision_weighted"],
        "test_recall_weighted": detailed_metrics["recall_weighted"],
        "test_f1_weighted": detailed_metrics["f1_weighted"],
        "test_precision_per_class": detailed_metrics["precision_per_class"],
        "test_recall_per_class": detailed_metrics["recall_per_class"],
        "test_f1_per_class": detailed_metrics["f1_per_class"],
        "test_acc_per_class": detailed_metrics["acc_per_class"],
        "support_per_class": detailed_metrics["support_per_class"],
        "confusion_matrix": detailed_metrics["confusion_matrix"],
    })

    # Persist per-sample predictions so that downstream paired tests (McNemar)
    # and the incremental V/A/F analysis can join on trajectory id. The
    # evaluation loader is never shuffled, so its dataset order matches the
    # order of the stored predictions.
    eval_loader = test_loader if test_loader is not None else data_module.val_dataloader()
    per_sample = classifier.get_test_predictions()
    eval_ids = [t.id for t in eval_loader.dataset.trajectories]
    if len(eval_ids) != len(per_sample["labels"]):
        raise RuntimeError(
            f"prediction/id length mismatch: {len(per_sample['labels'])} vs {len(eval_ids)}"
        )
    with open(run_dir / "predictions.json", "w") as f:
        json.dump(
            {
                "ids": eval_ids,
                "labels": per_sample["labels"],
                "preds": per_sample["preds"],
                "probs": per_sample["probs"],
            },
            f,
        )

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train trajectory classification models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument("--model", type=str, default=None,
                        choices=["lstm", "transformer", "tgn", "tgat", "trajgat",
                                 "graphormer", "gat_seq", "rgcn", "proposed"],
                        help="Model type to train (required unless --config is specified)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config file (overrides --model for config loading)")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory containing trajectories.jsonl and substrate.json")
    parser.add_argument("--exp-name", type=str, required=True,
                        help="Experiment name (directory will be created under --exp-dir)")
    parser.add_argument("--exp-dir", type=str, default="exp",
                        help="Base directory for experiments (default: exp)")

    # Training configuration (defaults from config file, can be overridden)
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Maximum training epochs (default: from config)")
    parser.add_argument("--patience", type=int, default=None,
                        help="Early stopping patience (default: from config)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size (default: from config)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers")

    # Multi-run and CV
    parser.add_argument("--num-runs", type=int, default=1,
                        help="Number of runs for averaging")
    parser.add_argument("--n-cv-folds", type=int, default=0,
                        help="Number of cross-validation folds (0 = disabled)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--no-timestamp", action="store_true",
                        help="Do not suffix the experiment directory with a timestamp, "
                             "so re-runs land on the same path and can be skipped")

    # Hardware
    parser.add_argument("--gpus", type=int, default=1,
                        help="Number of GPUs to use (0 for CPU)")

    # Model hyperparameters (can be overridden, comma-separated for grid search)
    parser.add_argument("--hidden-dim", type=str, default=None,
                        help="Hidden dimension (grid search: 64,128,256)")
    parser.add_argument("--learning-rate", type=str, default=None,
                        help="Learning rate (grid search: 0.001,0.0001)")
    parser.add_argument("--dropout", type=str, default=None,
                        help="Dropout rate")
    parser.add_argument("--num-layers", type=str, default=None,
                        help="Number of layers")

    args = parser.parse_args()

    # Load base model config
    if args.config is not None:
        # Load config from specified file
        with open(args.config) as f:
            base_config = yaml.safe_load(f)
        # Get model name from config
        model_name = base_config.get("model_name")
        if model_name is None:
            print(f"Error: Config file {args.config} must have 'model_name' field")
            sys.exit(1)
    elif args.model is not None:
        # Load config from default location
        base_config = load_model_config(args.model)
        model_name = args.model
    else:
        print("Error: Either --model or --config must be specified")
        sys.exit(1)

    # Override with command line arguments
    override_params = {}
    if args.hidden_dim is not None:
        override_params["hidden_dim"] = args.hidden_dim
    if args.learning_rate is not None:
        override_params["learning_rate"] = args.learning_rate
    if args.dropout is not None:
        override_params["dropout"] = args.dropout
    if args.num_layers is not None:
        override_params["num_layers"] = args.num_layers

    # Merge configs
    merged_config = {**base_config, **override_params}

    # Expand grid search parameters
    grid_configs = expand_grid_params(merged_config)

    # Get training parameters (command line overrides config file)
    max_epochs = args.max_epochs if args.max_epochs is not None else base_config.get("max_epochs", 100)
    patience = args.patience if args.patience is not None else base_config.get("patience", 10)
    batch_size = args.batch_size if args.batch_size is not None else base_config.get("batch_size", 32)

    cv_mode = args.n_cv_folds > 0

    seed = args.seed

    print(f"\n{'='*60}")
    print(f"Training {model_name.upper()}")
    print(f"{'='*60}")
    print(f"Data directory: {args.data_dir}")
    print(f"Grid configurations: {len(grid_configs)}")
    if cv_mode:
        print(f"Mode: {args.n_cv_folds}-fold cross-validation")
    else:
        print(f"Mode: fixed test set (runs per config: {args.num_runs})")
    print(f"Max epochs: {max_epochs}")
    print(f"Patience: {patience}")
    print(f"Batch size: {batch_size}")
    print(f"{'='*60}\n")

    # Create data module
    # min_length filters short trajectories (needed for GNN models like TGAT)
    min_length = base_config.get("min_length", 1)
    data_module = TrajectoryDataModule(
        data_dir=args.data_dir,
        batch_size=batch_size,
        num_workers=args.num_workers,
        min_length=min_length,
        n_cv_folds=args.n_cv_folds if cv_mode else 0,
        cv_seed=args.seed,
    )

    # Setup experiment directory
    exp_dir = setup_experiment_dir(args.exp_name, base_dir=args.exp_dir,
                                   timestamp=not args.no_timestamp)
    print(f"Experiment directory: {exp_dir}\n")

    # Track all results
    all_trackers = []

    # Run grid search
    for config_idx, config in enumerate(grid_configs):
        config_name = f"config_{config_idx}"

        # Create config-specific directory
        config_dir = exp_dir / config_name
        config_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        save_experiment_config(config_dir, args, config)

        print(f"\n{'-'*40}")
        print(f"Config {config_idx + 1}/{len(grid_configs)}")
        for key, value in config.items():
            if key not in base_config or base_config[key] != value:
                print(f"  {key}: {value}")
        print(f"{'-'*40}")

        # Initialize metrics tracker
        tracker = MetricsTracker(
            config_name=config_name,
            config_params=config,
        )

        if cv_mode:
            # ---- Cross-validation mode ----
            for fold_id in range(args.n_cv_folds):
                print(f"\n  Fold {fold_id + 1}/{args.n_cv_folds}")

                # Reset loaders and set up this fold
                data_module._loaders = None
                data_module.setup_fold(fold_id)

                tracker.start_run(run_id=fold_id, fold_id=fold_id)

                metrics = train_single_run(
                    model_name=model_name,
                    model_config=config,
                    data_module=data_module,
                    exp_dir=config_dir,
                    run_id=0,
                    fold_id=fold_id,
                    max_epochs=max_epochs,
                    patience=patience,
                    gpus=args.gpus,
                    seed=seed,
                )

                tracker.update_run(**metrics)
                tracker.end_run()

                # In CV mode, val is the held-out fold (= "test")
                print(f"    Val Acc (held-out fold): {metrics['val_acc']:.4f}")
        else:
            # ---- Original fixed test-set mode ----
            for run_id in range(args.num_runs):
                print(f"\n  Run {run_id + 1}/{args.num_runs}")

                tracker.start_run(run_id)

                metrics = train_single_run(
                    model_name=model_name,
                    model_config=config,
                    data_module=data_module,
                    exp_dir=config_dir,
                    run_id=run_id,
                    max_epochs=max_epochs,
                    patience=patience,
                    gpus=args.gpus,
                    seed=seed,
                )

                tracker.update_run(**metrics)
                tracker.end_run()

                print(f"    Test Acc: {metrics['test_acc']:.4f}")
                print(f"    Val Acc:  {metrics['val_acc']:.4f}")

        # Save and print summary
        tracker.save(str(config_dir / "metrics.json"))
        tracker.print_summary()

        all_trackers.append(tracker)

    # Print overall summary
    print(f"\n{'='*60}")
    print("OVERALL RESULTS")
    print(f"{'='*60}")

    best_config_idx = 0
    best_acc = 0.0
    acc_key = "val_acc_mean" if cv_mode else "test_acc_mean"

    for idx, tracker in enumerate(all_trackers):
        summary = tracker.get_summary()
        acc = summary.get(acc_key, 0.0)
        if acc > best_acc:
            best_acc = acc
            best_config_idx = idx

        print(f"\nConfig {idx + 1}:")
        for key, value in tracker.config_params.items():
            if key not in base_config or base_config[key] != value:
                print(f"  {key}: {value}")
        if cv_mode:
            print(f"  Val Acc (CV): {summary.get('val_acc_mean', 0):.4f} +/- {summary.get('val_acc_std', 0):.4f}")
        else:
            print(f"  Test Acc: {summary.get('test_acc_mean', 0):.4f} +/- {summary.get('test_acc_std', 0):.4f}")

    label = "val accuracy (CV)" if cv_mode else "test accuracy"
    print(f"\nBest config: {best_config_idx + 1} with {label} {best_acc:.4f}")
    print(f"\nResults saved to: {exp_dir}")


if __name__ == "__main__":
    main()
