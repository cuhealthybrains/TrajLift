"""Training utilities and LightningModule wrapper."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from torchmetrics import Accuracy, F1Score, Precision, Recall
from torchmetrics.classification import MulticlassConfusionMatrix
from typing import Dict, Any, Optional, Type

from .models.baselines import (
    LSTMBaseline,
    TransformerBaseline,
    RGCNBaseline,

    TrajGAT,
    TGAT,
    TGN,

    Graphormer,
    GATSeqBaseline,





)
from .models.proposed import ProposedModel
from .data.structures import HierarchicalGraph


# Model registry for easy lookup
MODEL_REGISTRY = {
    "lstm": LSTMBaseline,
    "transformer": TransformerBaseline,
    "rgcn": RGCNBaseline,
    "trajgat": TrajGAT,
    "tgat": TGAT,
    "tgn": TGN,
    "graphormer": Graphormer,
    "gat_seq": GATSeqBaseline,
    "proposed": ProposedModel,
}

# Models that read the fixed semantic hierarchy
MODELS_REQUIRING_SUBSTRATE = {"rgcn", "trajgat", "proposed", "gat_seq"}


def get_model_class(model_name: str) -> Type[nn.Module]:
    """Get model class by name."""
    model_name = model_name.lower()
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_name]


def create_model(
    model_name: str,
    config: Dict[str, Any],
    substrate: Optional[HierarchicalGraph] = None,
    time_stats: Optional[Dict[str, float]] = None,
) -> nn.Module:
    """Create model instance from name and config.

    Args:
        model_name: Name of the model (lstm, transformer, etc.)
        config: Model configuration dictionary
        substrate: HierarchicalGraph (required for rgcn, trajgat, proposed)
        time_stats: Time statistics from data (required for adaptive_init in proposed model)

    Returns:
        Model instance
    """
    model_name = model_name.lower()
    model_class = get_model_class(model_name)

    if model_name in MODELS_REQUIRING_SUBSTRATE:
        if substrate is None:
            raise ValueError(f"Model {model_name} requires substrate argument")
        # For proposed model, pass time_stats for adaptive initialization
        if model_name == "proposed":
            return model_class.from_config(config, substrate, time_stats=time_stats)
        else:
            return model_class.from_config(config, substrate)
    else:
        return model_class.from_config(config)


class TrajectoryClassifier(pl.LightningModule):
    """PyTorch Lightning module for trajectory classification.

    Wraps any baseline model with training/validation/test logic.

    Args:
        model: The underlying model (LSTMBaseline, TransformerBaseline, etc.)
        num_classes: Number of output classes
        learning_rate: Learning rate for optimizer
        weight_decay: Weight decay for optimizer
        optimizer: Optimizer type ('adam' or 'adamw')
        scheduler: LR scheduler type ('plateau', 'cosine', or None)
        scheduler_patience: Patience for ReduceLROnPlateau
    """

    def __init__(
        self,
        model: nn.Module,
        num_classes: int = 4,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer: str = "adam",
        scheduler: Optional[str] = "plateau",
        scheduler_patience: int = 5,
        monitor_metric: str = "val/acc",
        grad_log_freq: int = 10,
        class_weights: Optional[list] = None,
    ):
        super().__init__()

        self.model = model
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer_name = optimizer
        self.scheduler_name = scheduler
        self.scheduler_patience = scheduler_patience
        self.monitor_metric = monitor_metric
        self.grad_log_freq = grad_log_freq

        # Class weights for handling class imbalance
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
            print(f"Using class weights: {class_weights}")
        else:
            self.class_weights = None

        # Metrics
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)

        # Per-class accuracy for train/val
        self.train_acc_per_class = Accuracy(task="multiclass", num_classes=num_classes, average=None)
        self.val_acc_per_class = Accuracy(task="multiclass", num_classes=num_classes, average=None)
        self.test_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")
        
        # Additional detailed test metrics
        self.test_precision_macro = Precision(task="multiclass", num_classes=num_classes, average="macro")
        self.test_recall_macro = Recall(task="multiclass", num_classes=num_classes, average="macro")
        self.test_precision_per_class = Precision(task="multiclass", num_classes=num_classes, average=None)
        self.test_recall_per_class = Recall(task="multiclass", num_classes=num_classes, average=None)
        self.test_f1_per_class = F1Score(task="multiclass", num_classes=num_classes, average=None)
        self.test_acc_per_class = Accuracy(task="multiclass", num_classes=num_classes, average=None)
        self.confusion_matrix = MulticlassConfusionMatrix(num_classes=num_classes)
        
        # Store predictions and labels for detailed analysis
        self.test_preds_list = []
        self.test_labels_list = []
        self.test_probs_list = []

        # Save hyperparameters (excluding model to avoid issues)
        self.save_hyperparameters(ignore=["model"])

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass."""
        return self.model(batch)

    def _shared_step(
        self, batch: Dict[str, torch.Tensor], stage: str
    ) -> Dict[str, torch.Tensor]:
        """Shared step for train/val/test."""
        logits = self.forward(batch)
        labels = batch["labels"]

        # Apply class weights if provided
        if self.class_weights is not None:
            loss = F.cross_entropy(
                logits, labels, weight=self.class_weights.to(logits.device)
            )
        else:
            loss = F.cross_entropy(logits, labels)

        # Add auxiliary loss if model provides it (e.g., DiffPool)
        if hasattr(self.model, '_aux_loss') and self.model._aux_loss is not None:
            loss = loss + self.model._aux_loss
            self.model._aux_loss = None  # Reset after use

        preds = logits.argmax(dim=-1)

        return {"loss": loss, "preds": preds, "labels": labels, "logits": logits}

    def on_after_backward(self):
        """Log gradient norm after backward pass."""
        if self.global_step % self.grad_log_freq == 0:
            total_norm = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            self.log("grad/total_norm", total_norm, on_step=True, on_epoch=False)

    def on_train_epoch_end(self):
        """Log learning rate at end of epoch."""
        opt = self.optimizers()
        if opt is not None:
            current_lr = opt.param_groups[0]['lr']
            self.log("lr", current_lr, on_step=False, on_epoch=True)

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        outputs = self._shared_step(batch, "train")

        self.train_acc(outputs["preds"], outputs["labels"])
        self.train_acc_per_class(outputs["preds"], outputs["labels"])

        self.log("train/loss", outputs["loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)

        # Log per-class accuracy
        acc_per_class = self.train_acc_per_class.compute()
        for i, acc in enumerate(acc_per_class):
            self.log(f"train/acc_class_{i}", acc, on_step=False, on_epoch=True)

        return outputs["loss"]

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        """Validation step."""
        outputs = self._shared_step(batch, "val")

        self.val_acc(outputs["preds"], outputs["labels"])
        self.val_acc_per_class(outputs["preds"], outputs["labels"])

        self.log("val/loss", outputs["loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)

        # Log per-class accuracy
        acc_per_class = self.val_acc_per_class.compute()
        for i, acc in enumerate(acc_per_class):
            self.log(f"val/acc_class_{i}", acc, on_step=False, on_epoch=True)

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        """Test step."""
        outputs = self._shared_step(batch, "test")
        preds = outputs["preds"]
        labels = outputs["labels"]

        # Update all metrics
        self.test_acc(preds, labels)
        self.test_f1(preds, labels)
        self.test_precision_macro(preds, labels)
        self.test_recall_macro(preds, labels)
        self.test_precision_per_class(preds, labels)
        self.test_recall_per_class(preds, labels)
        self.test_f1_per_class(preds, labels)
        self.test_acc_per_class(preds, labels)
        self.confusion_matrix(preds, labels)
        
        # Store for detailed analysis
        self.test_preds_list.append(preds.detach().cpu())
        self.test_labels_list.append(labels.detach().cpu())
        self.test_probs_list.append(
            torch.softmax(outputs["logits"].detach().float(), dim=-1).cpu()
        )

        self.log("test/loss", outputs["loss"], on_step=False, on_epoch=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True)
        self.log("test/f1", self.test_f1, on_step=False, on_epoch=True)
        self.log("test/precision", self.test_precision_macro, on_step=False, on_epoch=True)
        self.log("test/recall", self.test_recall_macro, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        # Optimizer
        if self.optimizer_name.lower() == "adamw":
            optimizer = AdamW(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        else:
            optimizer = Adam(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

        # Scheduler
        if self.scheduler_name is None:
            return optimizer
        elif self.scheduler_name.lower() == "plateau":
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=self.scheduler_patience,
                verbose=True,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": self.monitor_metric,
                    "interval": "epoch",
                },
            }
        elif self.scheduler_name.lower() == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=50,  # Will be updated during training
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": scheduler,
            }
        else:
            return optimizer

    def on_test_epoch_start(self):
        """Reset prediction storage at start of test epoch."""
        self.test_preds_list = []
        self.test_labels_list = []
        self.test_probs_list = []

    def get_test_predictions(self) -> Dict[str, list]:
        """Per-sample test predictions, in dataloader order.

        The test loader is never shuffled, so the concatenated order matches
        the order of the underlying dataset and can be zipped back to
        trajectory ids. Needed for McNemar's test and for the cross-fitted
        model score used by the incremental (V/A/F) analysis.
        """
        if not self.test_labels_list:
            return {"labels": [], "preds": [], "probs": []}
        return {
            "labels": torch.cat(self.test_labels_list).tolist(),
            "preds": torch.cat(self.test_preds_list).tolist(),
            "probs": torch.cat(self.test_probs_list).tolist(),
        }

    def get_detailed_test_metrics(self) -> Dict[str, Any]:
        """Get detailed test metrics after test epoch.
        
        Returns:
            Dictionary containing:
            - precision_macro, recall_macro, f1_macro
            - precision_per_class, recall_per_class, f1_per_class, acc_per_class
            - confusion_matrix
            - support_per_class (number of samples per class)
        """
        # Compute per-class metrics
        precision_per_class = self.test_precision_per_class.compute().cpu().tolist()
        recall_per_class = self.test_recall_per_class.compute().cpu().tolist()
        f1_per_class = self.test_f1_per_class.compute().cpu().tolist()
        acc_per_class = self.test_acc_per_class.compute().cpu().tolist()
        
        # Get confusion matrix
        cm = self.confusion_matrix.compute().cpu().numpy().tolist()
        
        # Calculate support (samples per class from labels)
        all_labels = torch.cat(self.test_labels_list) if self.test_labels_list else torch.tensor([])
        support_per_class = []
        for i in range(self.num_classes):
            support_per_class.append(int((all_labels == i).sum().item()))
        
        # Calculate weighted metrics
        total_samples = sum(support_per_class)
        if total_samples > 0:
            precision_weighted = sum(p * s for p, s in zip(precision_per_class, support_per_class)) / total_samples
            recall_weighted = sum(r * s for r, s in zip(recall_per_class, support_per_class)) / total_samples
            f1_weighted = sum(f * s for f, s in zip(f1_per_class, support_per_class)) / total_samples
        else:
            precision_weighted = recall_weighted = f1_weighted = 0.0
        
        # AUROC is threshold-free and therefore the metric least sensitive to
        # the class imbalance of the held-out split; binary uses P(class 1),
        # multiclass falls back to macro one-vs-rest.
        auroc = None
        if self.test_probs_list:
            probs = torch.cat(self.test_probs_list).numpy()
            labels_np = all_labels.numpy()
            if len(set(labels_np.tolist())) > 1:
                from sklearn.metrics import roc_auc_score
                if self.num_classes == 2:
                    auroc = float(roc_auc_score(labels_np, probs[:, 1]))
                else:
                    auroc = float(
                        roc_auc_score(labels_np, probs, multi_class="ovr", average="macro")
                    )

        # test_precision_macro / test_recall_macro / test_f1 are handed to
        # self.log() as Metric objects, so Lightning computes and *resets* them
        # at epoch end; calling .compute() here would return empty state (0.0).
        # Recompute from the stored predictions instead.
        if self.test_preds_list:
            from sklearn.metrics import precision_recall_fscore_support
            preds_np = torch.cat(self.test_preds_list).numpy()
            p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
                all_labels.numpy(),
                preds_np,
                labels=list(range(self.num_classes)),
                average="macro",
                zero_division=0,
            )
        else:
            p_macro = r_macro = f_macro = 0.0

        return {
            "auroc": auroc,
            "precision_macro": float(p_macro),
            "recall_macro": float(r_macro),
            "f1_macro": float(f_macro),
            "precision_weighted": float(precision_weighted),
            "recall_weighted": float(recall_weighted),
            "f1_weighted": float(f1_weighted),
            "precision_per_class": precision_per_class,
            "recall_per_class": recall_per_class,
            "f1_per_class": f1_per_class,
            "acc_per_class": acc_per_class,
            "confusion_matrix": cm,
            "support_per_class": support_per_class,
        }

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Get trajectory embeddings from underlying model."""
        return self.model.get_embeddings(batch)


def get_callbacks(
    exp_dir: str,
    patience: int = 10,
    monitor: str = "val/acc",
) -> list:
    """Get standard training callbacks.

    Args:
        exp_dir: Experiment directory for checkpoints
        patience: Early stopping patience
        monitor: Metric to monitor

    Returns:
        List of callbacks
    """
    # Use metric name in checkpoint filename (replace / with _)
    metric_name = monitor.replace("/", "_")

    callbacks = [
        ModelCheckpoint(
            dirpath=exp_dir,
            filename=f"best-{{epoch:02d}}-{{{monitor}:.4f}}",
            monitor=monitor,
            mode="max",
            save_top_k=1,
            save_last=True,
        ),
        EarlyStopping(
            monitor=monitor,
            mode="max",
            patience=patience,
            verbose=True,
        ),
    ]
    return callbacks
