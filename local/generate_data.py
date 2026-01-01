#!/usr/bin/env python3
"""Generate the three ST-XOR variants.

Each variant places the class-defining structure at a different level of the
hierarchy, so together they probe how far up the hierarchy a model can see:

  ST-XOR     64 items / 16 clusters / 4 domains, classes at the cluster level
  ST-XOR-w   256 / 32 / 4,                       classes at the cluster level
  ST-XOR-wh  256 / 32 / 4,                       classes at the DOMAIN level

ST-XOR-w and ST-XOR-wh share the same graph; only the label definition moves
up one level, which is what isolates receptive field from graph size.

Both classes have identical marginal statistics by construction -- 50/50
intra/inter transitions and the same mean latency -- so the label lives only in
the interaction between edge type and dwell time.

Usage:
    python local/generate_data.py --out-dir data
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.substrate import build_dense_substrate, build_denser_substrate
from src.data.synthetic.xor_trap import XORTrapConfig, generate_xor_trap_dataset
from src.data.synthetic.xor_trap_high import (
    XORTrapHighConfig,
    generate_xor_trap_high_dataset,
)

# Fixed so that the data is a constant, not a knob: the reported numbers
# are tied to this draw of the trajectories.
SEED = 0

VARIANTS = {
    "st-xor": ("dense", "cluster"),
    "st-xor-w": ("denser", "cluster"),
    "st-xor-wh": ("denser", "domain"),
}


def write(out_dir: Path, graph, trajectories, metadata):
    out_dir.mkdir(parents=True, exist_ok=True)
    graph.save(str(out_dir / "substrate.json"))
    with open(out_dir / "trajectories.jsonl", "w") as f:
        for t in trajectories:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    for name, (substrate, level) in VARIANTS.items():
        graph = build_dense_substrate() if substrate == "dense" else build_denser_substrate()
        if level == "cluster":
            traj, meta = generate_xor_trap_dataset(XORTrapConfig(seed=SEED), graph)
        else:
            traj, meta = generate_xor_trap_high_dataset(XORTrapHighConfig(seed=SEED), graph)

        out = Path(args.out_dir) / name
        write(out, graph, traj, meta)
        n_items = len(graph.nodes["level_0"])
        print(f"  {name:<10} {len(traj):>5} trajectories, {n_items:>4} items, "
              f"classes at {level} level -> {out}")


if __name__ == "__main__":
    main()
