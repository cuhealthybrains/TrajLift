#!/usr/bin/env python3
"""Collect the per-run metrics into the main results table.

Prints mean +- SD over the training runs of each cell, and additionally the
individual runs, because several baselines are bimodal on these datasets:
depending on initialisation they either solve the task or stay at chance, with
nothing in between. A mean alone hides that, so the per-run column is part of
the result rather than a debugging aid.

Usage:
    python local/collect_results.py --exp-dir exp
"""

import argparse
import json
from pathlib import Path

import numpy as np

MODELS = [
    ("lstm", "LSTM+"),
    ("transformer", "Transformer+"),
    ("tgn", "TGN"),
    ("tgat", "TGAT"),
    ("trajgat_plus", "TrajGAT+"),
    ("graphormer", "Graphormer+"),
    ("gat_seq", "GAT+ w/ LSTM"),
    ("rgcn_seq", "R-GCN+ w/ LSTM"),
    ("proposed", "Ours"),
]
DATASETS = ["st-xor", "st-xor-w", "st-xor-wh"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-dir", default="exp")
    ap.add_argument("--out", default=None, help="Optional JSON dump")
    args = ap.parse_args()

    base = Path(args.exp_dir)
    table, missing = {}, []
    for key, _ in MODELS:
        for ds in DATASETS:
            f = base / ds / key / "config_0" / "metrics.json"
            if not f.exists():
                missing.append(f"{ds}/{key}")
                continue
            runs = [100 * r["test_acc"] for r in json.load(open(f))["runs"]]
            table[(key, ds)] = runs

    print("Classification accuracy (%), mean +- SD over training runs\n")
    print(f"{'Model':<17}" + "".join(f"{d:>20}" for d in DATASETS))
    print("-" * (17 + 20 * len(DATASETS)))
    for key, label in MODELS:
        row = f"{label:<17}"
        for ds in DATASETS:
            v = table.get((key, ds))
            row += (f"{np.mean(v):>13.2f}±{np.std(v, ddof=1) if len(v) > 1 else 0:<6.2f}"
                    if v else f"{'-':>20}")
        print(row)

    print("\nPer-run accuracies")
    print(f"{'Model':<17}" + "".join(f"{d:>26}" for d in DATASETS))
    print("-" * (17 + 26 * len(DATASETS)))
    for key, label in MODELS:
        row = f"{label:<17}"
        for ds in DATASETS:
            v = table.get((key, ds))
            row += f"{' / '.join(f'{x:.1f}' for x in v):>26}" if v else f"{'-':>26}"
        print(row)

    if missing:
        print(f"\nMissing cells ({len(missing)}): {', '.join(missing)}")
    if args.out:
        json.dump({f"{d}/{k}": table.get((k, d)) for k, _ in MODELS for d in DATASETS},
                  open(args.out, "w"), indent=2)
        print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
