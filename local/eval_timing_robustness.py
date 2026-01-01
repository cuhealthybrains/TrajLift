#!/usr/bin/env python3
"""Perturb latencies at test time and measure how accuracy degrades.

The class label of ST-XOR-wh is defined by the interaction between edge type
and dwell time, so the fast and slow latency distributions are what make the
label recoverable. Multiplying each latency by a lognormal factor widens both
distributions and pushes them together; the sweep therefore has a natural
x-axis in the discriminability of those two distributions rather than in sigma,
which is scale-dependent and hard to read.

    delta -> delta * eps,  log eps ~ N(0, sigma^2)
    d'(sigma) = SEP / sqrt(POOLED_SD^2 + sigma^2)
    overlap   = 2 * Phi(-d'/2)

with SEP the log-scale separation of the fast/slow distributions and POOLED_SD
their pooled log standard deviation.

The perturbation is applied to the test split only. The model is not retrained,
and the training split stays clean, so the adaptive tau/gamma initialisation
sees exactly what it saw during training. Corrupting the whole dataset instead
would let the model learn to tolerate the noise and measure something else.

Usage:
    python local/eval_timing_robustness.py \
        --data-dir data/st-xor-wh --ckpt-dir exp/st-xor-wh/proposed/config_0
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.datamodule import TrajectoryDataModule
from src.trainer import create_model

# Log-scale separation and pooled log-sd of the generator's fast/slow latency
# distributions. See src/data/synthetic/xor_trap_high.py.
SEP = 1.80
POOLED_SD = 0.184


def dprime(sigma: float) -> float:
    return SEP / math.sqrt(POOLED_SD ** 2 + sigma ** 2)


def overlap(d: float) -> float:
    """2 * Phi(-d/2), the overlapping area of two unit-variance Gaussians."""
    return math.erfc(d / (2 * math.sqrt(2)))


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        logits = model(batch)
        preds = logits.argmax(dim=-1)
        labels = batch["labels"]
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return 100.0 * correct / total


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/st-xor-wh")
    ap.add_argument("--ckpt-dir", default="exp/st-xor-wh/proposed/config_0",
                    help="Directory holding run_*/ subdirectories with checkpoints")
    ap.add_argument("--config", default="configs/proposed.yaml")
    ap.add_argument("--sigmas", default="0,0.25,0.5,0.75,1.0,1.5,2.0")
    ap.add_argument("--replicates", type=int, default=5,
                    help="Independent noise draws per sigma (sigma=0 always has 1)")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = yaml.safe_load(open(args.config))

    dm = TrajectoryDataModule(data_dir=args.data_dir,
                              batch_size=config.get("batch_size", 16),
                              num_workers=0,
                              min_length=config.get("min_length", 1))
    dm.setup()
    config["num_nodes"] = dm.num_nodes
    config["num_classes"] = dm.num_classes

    # Statistics come from the clean training split, exactly as during training.
    time_stats = dm.get_time_stats() if config.get("trajectory", {}).get("adaptive_init") else None

    ckpt_dirs = sorted(Path(args.ckpt_dir).glob("run_*"))
    ckpts = []
    for d in ckpt_dirs:
        best = sorted(d.glob("best-*.ckpt"))
        ckpts.append(best[0] if best else d / "last.ckpt")
    if not ckpts:
        raise SystemExit(f"No checkpoints under {args.ckpt_dir}")
    print(f"Found {len(ckpts)} checkpoints under {args.ckpt_dir}")

    # num_workers=0 above, so the loader shares this object rather than a fork,
    # which is what makes the in-place perturbation below take effect.
    test_ds = dm.test_dataloader().dataset
    clean = [list(t.deltas) for t in test_ds.trajectories]

    sigmas = [float(x) for x in args.sigmas.split(",")]
    results = {s: [] for s in sigmas}

    for ci, ckpt_path in enumerate(ckpts):
        model = create_model("proposed", config, substrate=dm.substrate, time_stats=time_stats)
        state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
        model.load_state_dict({k[len("model."):]: v for k, v in state.items()
                               if k.startswith("model.")})
        model.to(device)

        for sigma in sigmas:
            n_rep = 1 if sigma == 0 else args.replicates
            for rep in range(n_rep):
                rng = np.random.RandomState(args.seed + int(sigma * 1000) * 10 + rep)
                for traj, base in zip(test_ds.trajectories, clean):
                    if sigma == 0:
                        traj.deltas = list(base)
                    else:
                        mult = rng.lognormal(mean=-sigma ** 2 / 2, sigma=sigma, size=len(base))
                        traj.deltas = [float(d * m) for d, m in zip(base, mult)]
                results[sigma].append(accuracy(model, dm.test_dataloader(), device))
        print(f"  checkpoint {ci}: done")

    # Restore, so the object is left as found.
    for traj, base in zip(test_ds.trajectories, clean):
        traj.deltas = list(base)

    print(f"\nTest-time latency perturbation, {len(ckpts)} checkpoints x "
          f"{args.replicates} noise draws\n")
    hdr = f"{'sigma':>8}" + "".join(f"{s:>9g}" for s in sigmas)
    print(hdr)
    print(f"{chr(100)+chr(39):>8}" + "".join(f"{dprime(s):>9.2f}" for s in sigmas))
    print(f"{'overlap':>8}" + "".join(f"{100*overlap(dprime(s)):>8.1f}%" for s in sigmas))
    print("-" * len(hdr))
    print(f"{'Ours':>8}" + "".join(
        f"{np.mean(results[s]):>9.2f}" for s in sigmas))
    print(f"{'sd':>8}" + "".join(
        f"{np.std(results[s], ddof=1) if len(results[s]) > 1 else 0.0:>9.2f}" for s in sigmas))

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"sigmas": sigmas,
             "dprime": {str(s): dprime(s) for s in sigmas},
             "overlap": {str(s): overlap(dprime(s)) for s in sigmas},
             "accuracy": {str(s): results[s] for s in sigmas}}, indent=2))
        print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
