#!/usr/bin/env python3
"""Print the three ablation tables.

  (a) unbalanced hierarchies — accuracy against cluster-size imbalance, with
      the spectral band separation of each hierarchy for reference
  (b) corrupted timestamps   — read back from the test-time perturbation sweep
  (c) scale count            — every non-empty subset of the diffusion scales

Usage:
    python local/collect_ablations.py
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

SCALE_ORDER = [
    "macro", "meso-macro", "micro-macro", "micro-meso-macro",
    "meso", "micro-meso", "micro",
]


def cell(metrics_path: Path):
    if not metrics_path.exists():
        return None
    runs = json.loads(metrics_path.read_text())["runs"]
    vals = [r["test_acc"] * 100 for r in runs]
    return vals


def fmt(vals) -> str:
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{np.mean(vals):.2f}±{np.std(vals, ddof=1):.2f}"


def unbalanced(data_root: Path, exp_root: Path):
    manifest_path = data_root / "manifest.json"
    if not manifest_path.exists():
        print("(a) unbalanced hierarchies: not built\n")
        return
    manifest = json.loads(manifest_path.read_text())
    manifest.sort(key=lambda r: r["cv"])

    print("(a) Unbalanced hierarchies — cluster sizes vary, domains and total size fixed\n")
    cvs = [f"{r['cv']:.3f}" for r in manifest]
    seps = ["inf" if np.isinf(r["band_separation"]) else f"{r['band_separation']:.2f}"
            for r in manifest]
    accs = [fmt(cell(exp_root / Path(r["dir"]).name / "config_0" / "metrics.json"))
            for r in manifest]

    print(f"{'CV of cluster size':<22}" + "".join(f"{c:>16}" for c in cvs))
    print(f"{'Band separation':<22}" + "".join(f"{s:>16}" for s in seps))
    print(f"{'Ours':<22}" + "".join(f"{a:>16}" for a in accs))
    print()


def timing(path: Path):
    if not path.exists():
        print("(b) corrupted timestamps: not run\n")
        return
    d = json.loads(path.read_text())
    sig = d["sigmas"]
    print("(b) Corrupted timestamps — latencies perturbed at test time, no retraining\n")
    print(f"{'sigma':<22}" + "".join(f"{s:>10g}" for s in sig))
    print(f"{'d-prime':<22}" + "".join(f"{d['dprime'][str(s)]:>10.2f}" for s in sig))
    print(f"{'overlap':<22}" + "".join(f"{100*d['overlap'][str(s)]:>9.1f}%" for s in sig))
    print(f"{'Ours':<22}" + "".join(f"{np.mean(d['accuracy'][str(s)]):>10.2f}" for s in sig))
    print(f"{'sd':<22}" + "".join(
        f"{np.std(d['accuracy'][str(s)], ddof=1) if len(d['accuracy'][str(s)]) > 1 else 0:>10.2f}"
        for s in sig))
    print()


def scales(exp_root: Path):
    rows = []
    for tag in SCALE_ORDER:
        vals = cell(exp_root / tag / "config_0" / "metrics.json")
        if vals is None:
            continue
        subset = "{" + ", ".join(tag.split("-")) + "}"
        rows.append((subset, len(tag.split("-")), vals))
    if not rows:
        print("(c) scale count: not run\n")
        return
    rows.sort(key=lambda r: -np.mean(r[2]))
    print("(c) Scale count — every non-empty subset of {micro, meso, macro}\n")
    print(f"{'Subset':<28}{'|S|':>5}{'Accuracy':>18}")
    print("-" * 51)
    for subset, size, vals in rows:
        print(f"{subset:<28}{size:>5}{fmt(vals):>18}")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--exp-dir", default="exp")
    args = ap.parse_args()

    data, exp = Path(args.data_dir), Path(args.exp_dir)
    print()
    unbalanced(data / "ablation-unbalanced", exp / "ablation-unbalanced")
    timing(exp / "ablation_timing_testtime.json")
    scales(exp / "ablation-scales")


if __name__ == "__main__":
    main()
