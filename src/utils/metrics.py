"""Metrics tracking and recording utilities."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np


@dataclass
class RunMetrics:
    """Metrics for a single run."""

    run_id: int
    fold_id: Optional[int] = None
    train_loss: float = 0.0
    train_acc: float = 0.0
    val_loss: float = 0.0
    val_acc: float = 0.0
    test_loss: float = 0.0
    test_acc: float = 0.0
    best_epoch: int = 0
    total_epochs: int = 0
    
    # Detailed test metrics
    test_auroc: Optional[float] = None
    test_precision_macro: float = 0.0
    test_recall_macro: float = 0.0
    test_f1_macro: float = 0.0
    test_precision_weighted: float = 0.0
    test_recall_weighted: float = 0.0
    test_f1_weighted: float = 0.0
    
    # Per-class metrics (stored as lists)
    test_precision_per_class: List[float] = field(default_factory=list)
    test_recall_per_class: List[float] = field(default_factory=list)
    test_f1_per_class: List[float] = field(default_factory=list)
    test_acc_per_class: List[float] = field(default_factory=list)
    support_per_class: List[int] = field(default_factory=list)
    
    # Confusion matrix (stored as 2D list)
    confusion_matrix: List[List[int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "run_id": self.run_id,
            "fold_id": self.fold_id,
            "train_loss": self.train_loss,
            "train_acc": self.train_acc,
            "val_loss": self.val_loss,
            "val_acc": self.val_acc,
            "test_loss": self.test_loss,
            "test_acc": self.test_acc,
            "best_epoch": self.best_epoch,
            "total_epochs": self.total_epochs,
            # Detailed metrics
            "test_auroc": self.test_auroc,
            "test_precision_macro": self.test_precision_macro,
            "test_recall_macro": self.test_recall_macro,
            "test_f1_macro": self.test_f1_macro,
            "test_precision_weighted": self.test_precision_weighted,
            "test_recall_weighted": self.test_recall_weighted,
            "test_f1_weighted": self.test_f1_weighted,
            "test_precision_per_class": self.test_precision_per_class,
            "test_recall_per_class": self.test_recall_per_class,
            "test_f1_per_class": self.test_f1_per_class,
            "test_acc_per_class": self.test_acc_per_class,
            "support_per_class": self.support_per_class,
            "confusion_matrix": self.confusion_matrix,
        }
        return result


@dataclass
class MetricsTracker:
    """Track metrics across multiple runs and folds.

    Supports:
    - Multiple runs (for averaging)
    - Cross-validation folds
    - Grid search configurations

    Usage:
        tracker = MetricsTracker()
        for run_id in range(num_runs):
            tracker.start_run(run_id)
            # ... training ...
            tracker.update_run(test_acc=0.95, val_acc=0.93, ...)
        tracker.save("exp/experiment/metrics.json")
    """

    config_name: str = ""
    config_params: Dict[str, Any] = field(default_factory=dict)
    runs: List[RunMetrics] = field(default_factory=list)
    _current_run: Optional[RunMetrics] = field(default=None, repr=False)

    def start_run(self, run_id: int, fold_id: Optional[int] = None):
        """Start tracking a new run."""
        self._current_run = RunMetrics(run_id=run_id, fold_id=fold_id)

    def update_run(self, **kwargs):
        """Update current run metrics."""
        if self._current_run is None:
            raise RuntimeError("No run started. Call start_run() first.")
        unknown = [k for k in kwargs if not hasattr(self._current_run, k)]
        if unknown:
            raise ValueError(
                f"RunMetrics has no field(s) {unknown}; add them to the dataclass "
                f"rather than letting the value be dropped silently"
            )
        for key, value in kwargs.items():
            setattr(self._current_run, key, value)

    def end_run(self):
        """End current run and record metrics."""
        if self._current_run is not None:
            self.runs.append(self._current_run)
            self._current_run = None

    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics across all runs."""
        if not self.runs:
            return {}

        test_accs = [r.test_acc for r in self.runs]
        val_accs = [r.val_acc for r in self.runs]
        
        # Basic summary
        summary = {
            "num_runs": len(self.runs),
            "test_acc_mean": float(np.mean(test_accs)),
            "test_acc_std": float(np.std(test_accs)),
            "val_acc_mean": float(np.mean(val_accs)),
            "val_acc_std": float(np.std(val_accs)),
            "test_acc_max": float(np.max(test_accs)),
            "test_acc_min": float(np.min(test_accs)),
        }

        aurocs = [r.test_auroc for r in self.runs if r.test_auroc is not None]
        if aurocs:
            summary["test_auroc_mean"] = float(np.mean(aurocs))
            summary["test_auroc_std"] = float(np.std(aurocs))
        
        # Add detailed metrics summary if available
        if self.runs and hasattr(self.runs[0], 'test_f1_macro') and self.runs[0].test_f1_macro > 0:
            test_f1s = [r.test_f1_macro for r in self.runs]
            test_precisions = [r.test_precision_macro for r in self.runs]
            test_recalls = [r.test_recall_macro for r in self.runs]
            
            summary.update({
                "test_f1_macro_mean": float(np.mean(test_f1s)),
                "test_f1_macro_std": float(np.std(test_f1s)),
                "test_precision_macro_mean": float(np.mean(test_precisions)),
                "test_precision_macro_std": float(np.std(test_precisions)),
                "test_recall_macro_mean": float(np.mean(test_recalls)),
                "test_recall_macro_std": float(np.std(test_recalls)),
            })
            
            # Per-class metrics summary (average across runs)
            if self.runs[0].test_f1_per_class:
                num_classes = len(self.runs[0].test_f1_per_class)
                
                # Average per-class metrics across runs
                avg_f1_per_class = []
                avg_precision_per_class = []
                avg_recall_per_class = []
                avg_acc_per_class = []
                
                for c in range(num_classes):
                    f1s = [r.test_f1_per_class[c] for r in self.runs if r.test_f1_per_class]
                    precs = [r.test_precision_per_class[c] for r in self.runs if r.test_precision_per_class]
                    recs = [r.test_recall_per_class[c] for r in self.runs if r.test_recall_per_class]
                    accs = [r.test_acc_per_class[c] for r in self.runs if r.test_acc_per_class]
                    
                    avg_f1_per_class.append(float(np.mean(f1s)) if f1s else 0.0)
                    avg_precision_per_class.append(float(np.mean(precs)) if precs else 0.0)
                    avg_recall_per_class.append(float(np.mean(recs)) if recs else 0.0)
                    avg_acc_per_class.append(float(np.mean(accs)) if accs else 0.0)
                
                summary.update({
                    "test_f1_per_class_mean": avg_f1_per_class,
                    "test_precision_per_class_mean": avg_precision_per_class,
                    "test_recall_per_class_mean": avg_recall_per_class,
                    "test_acc_per_class_mean": avg_acc_per_class,
                })
                
                # Aggregate confusion matrix across runs
                if self.runs[0].confusion_matrix:
                    agg_cm = np.zeros((num_classes, num_classes), dtype=int)
                    for r in self.runs:
                        if r.confusion_matrix:
                            agg_cm += np.array(r.confusion_matrix)
                    summary["confusion_matrix_aggregate"] = agg_cm.tolist()
        
        return summary

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "config_name": self.config_name,
            "config_params": self.config_params,
            "runs": [r.to_dict() for r in self.runs],
            "summary": self.get_summary(),
        }

    def save(self, path: str):
        """Save metrics to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "MetricsTracker":
        """Load metrics from JSON file."""
        with open(path) as f:
            data = json.load(f)

        tracker = cls(
            config_name=data.get("config_name", ""),
            config_params=data.get("config_params", {}),
        )
        for run_data in data.get("runs", []):
            tracker.runs.append(
                RunMetrics(
                    run_id=run_data["run_id"],
                    fold_id=run_data.get("fold_id"),
                    train_loss=run_data.get("train_loss", 0.0),
                    train_acc=run_data.get("train_acc", 0.0),
                    val_loss=run_data.get("val_loss", 0.0),
                    val_acc=run_data.get("val_acc", 0.0),
                    test_loss=run_data.get("test_loss", 0.0),
                    test_acc=run_data.get("test_acc", 0.0),
                    best_epoch=run_data.get("best_epoch", 0),
                    total_epochs=run_data.get("total_epochs", 0),
                    # Detailed metrics
                    test_precision_macro=run_data.get("test_precision_macro", 0.0),
                    test_recall_macro=run_data.get("test_recall_macro", 0.0),
                    test_f1_macro=run_data.get("test_f1_macro", 0.0),
                    test_precision_weighted=run_data.get("test_precision_weighted", 0.0),
                    test_recall_weighted=run_data.get("test_recall_weighted", 0.0),
                    test_f1_weighted=run_data.get("test_f1_weighted", 0.0),
                    test_precision_per_class=run_data.get("test_precision_per_class", []),
                    test_recall_per_class=run_data.get("test_recall_per_class", []),
                    test_f1_per_class=run_data.get("test_f1_per_class", []),
                    test_acc_per_class=run_data.get("test_acc_per_class", []),
                    support_per_class=run_data.get("support_per_class", []),
                    confusion_matrix=run_data.get("confusion_matrix", []),
                )
            )
        return tracker

    def print_summary(self):
        """Print summary to console."""
        summary = self.get_summary()
        if not summary:
            print("No runs recorded.")
            return

        print(f"\n{'='*50}")
        print(f"Results Summary ({summary['num_runs']} runs)")
        print(f"{'='*50}")
        print(f"Test Accuracy:  {summary['test_acc_mean']:.4f} +/- {summary['test_acc_std']:.4f}")
        print(f"Val Accuracy:   {summary['val_acc_mean']:.4f} +/- {summary['val_acc_std']:.4f}")
        print(f"Best Test Acc:  {summary['test_acc_max']:.4f}")
        print(f"Worst Test Acc: {summary['test_acc_min']:.4f}")
        
        # Print detailed metrics if available
        if "test_f1_macro_mean" in summary:
            print(f"\n{'-'*50}")
            print("Detailed Metrics (Macro Average):")
            print(f"  F1 Score:   {summary['test_f1_macro_mean']:.4f} +/- {summary['test_f1_macro_std']:.4f}")
            print(f"  Precision:  {summary['test_precision_macro_mean']:.4f} +/- {summary['test_precision_macro_std']:.4f}")
            print(f"  Recall:     {summary['test_recall_macro_mean']:.4f} +/- {summary['test_recall_macro_std']:.4f}")
        
        # Print per-class metrics if available
        if "test_f1_per_class_mean" in summary:
            print(f"\n{'-'*50}")
            print("Per-Class Metrics (Mean across runs):")
            num_classes = len(summary["test_f1_per_class_mean"])
            print(f"{'Class':<8} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Accuracy':<12}")
            print("-" * 56)
            for c in range(num_classes):
                print(f"{c:<8} {summary['test_precision_per_class_mean'][c]:<12.4f} "
                      f"{summary['test_recall_per_class_mean'][c]:<12.4f} "
                      f"{summary['test_f1_per_class_mean'][c]:<12.4f} "
                      f"{summary['test_acc_per_class_mean'][c]:<12.4f}")