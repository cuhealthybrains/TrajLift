"""Reproducibility utilities."""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = None, workers: bool = True, verbose: int = 1) -> int:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed. If None, uses PL_GLOBAL_SEED env var or torch initial seed.
        workers: Whether to seed data loader workers.
        verbose: Verbosity level (0=silent, 1=print seed).

    Returns:
        The seed used.
    """
    if seed is None:
        seed = int(os.environ.get("PL_GLOBAL_SEED", str(torch.initial_seed())))

    # Ensure seed fits in 32 bits
    seed = seed % 2**32 if seed.bit_length() > 32 else seed

    if verbose:
        print(f"Seed set to {seed}")

    # Set environment variables
    os.environ["PYTHONHASHSEED"] = os.environ.get("PYTHONHASHSEED", str(seed))
    os.environ["PL_GLOBAL_SEED"] = os.environ.get("PL_GLOBAL_SEED", str(seed))
    os.environ["PL_SEED_WORKERS"] = os.environ.get("PL_SEED_WORKERS", f"{int(workers)}")

    # Set Python random
    random.seed(seed)

    # Set NumPy random
    np.random.seed(seed)

    # Set PyTorch random
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensure deterministic behavior
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    return seed
