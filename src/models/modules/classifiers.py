"""Classifier heads for trajectory classification models.

This module provides factory functions for creating different types of
classification heads to be used as the final layer in models.

Available classifier types:
    - "linear": Single linear layer
    - "mlp": Two-layer MLP with ReLU and dropout (default)
    - "deep_mlp": Three-layer MLP with ReLU and dropout
"""

import torch.nn as nn
from typing import Optional


def create_classifier(
    input_dim: int,
    num_classes: int,
    classifier_type: str = "mlp",
    hidden_dim: Optional[int] = None,
    dropout: float = 0.1,
) -> nn.Module:
    """Create a classifier head.

    Args:
        input_dim: Input feature dimension
        num_classes: Number of output classes
        classifier_type: Type of classifier ("linear", "mlp", "deep_mlp")
        hidden_dim: Hidden dimension for MLP classifiers (defaults to input_dim)
        dropout: Dropout rate for MLP classifiers

    Returns:
        nn.Module: Classifier module

    Examples:
        >>> # Linear classifier
        >>> clf = create_classifier(128, 4, classifier_type="linear")

        >>> # MLP classifier
        >>> clf = create_classifier(128, 4, classifier_type="mlp", hidden_dim=64, dropout=0.1)

        >>> # Deep MLP classifier
        >>> clf = create_classifier(128, 4, classifier_type="deep_mlp", hidden_dim=64, dropout=0.1)
    """
    if hidden_dim is None:
        hidden_dim = input_dim

    classifier_type = classifier_type.lower()

    if classifier_type == "linear":
        # Single linear layer: input → num_classes
        return nn.Linear(input_dim, num_classes)

    elif classifier_type == "mlp":
        # Two-layer MLP: input → hidden → num_classes
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    elif classifier_type == "deep_mlp":
        # Three-layer MLP: input → hidden → hidden → num_classes
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    else:
        raise ValueError(
            f"Unknown classifier type: {classifier_type}. "
            f"Supported types: 'linear', 'mlp', 'deep_mlp'"
        )
