#!/usr/bin/env python3
"""Build ST-XOR-wh variants whose clusters have unequal sizes.

Proposition 1 assumes a balanced partition (N = C*n). This relaxes that
assumption and reports, without training, how far the spectral structure the
proposition relies on has degraded.

Design constraints, so that imbalance is the only variable:

  * Each domain keeps exactly 64 items, and there are always 4 domains x 8
    clusters. Only the split of a domain's 64 items across its 8 clusters
    changes, so item count, domain count and class balance are all constant.
  * The class label of ST-XOR-wh is defined at the DOMAIN level and the
    generator reads only domain membership. Domains are untouched, so the
    label semantics are identical across levels and accuracies stay comparable
    to the regular ST-XOR-wh cell.
  * Trajectories come from the same generator and the same seed as the regular
    data, not from a separate code path. The balanced level is therefore the
    published dataset up to item renaming, which makes it a built-in check.

Band separation is computed on the matrix the model actually consumes: the
substrate encoder ignores the stored edge list and rebuilds a weighted
adjacency from cluster and domain membership with the weights below (see
src/models/proposed/spectral_substrate_encoder.py). Computing it on the stored
unweighted graph instead would describe a matrix that never reaches the model,
and that graph is disconnected by domain, so its bands are degenerate anyway.

Definition: order the non-trivial eigenvalues of the normalised Laplacian and
split them into the domain (D-1), cluster (C-D) and item (N-C) bands. Band
separation is the smallest gap between adjacent bands divided by the largest
within-band standard deviation; a balanced hierarchy makes every band
degenerate, so the spread is zero and the ratio is infinite.

The spread is a standard deviation rather than a range because the item band
holds 224 eigenvalues and its range is set by whichever single one sits
furthest out, which makes the ratio track one outlier instead of the width of
the band.

Usage:
    python local/build_unbalanced.py --out-root data/ablation-unbalanced
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.structures import HierarchicalGraph
from src.data.substrate import _build_dense_item_edges, _build_dense_category_edges
from src.data.synthetic.xor_trap_high import (
    XORTrapHighConfig,
    generate_xor_trap_high_dataset,
)
from local.generate_data import SEED, write

# Cluster sizes inside every domain, each summing to 64: the closest match to
# the reported coefficient-of-variation grid among vectors with no singleton
# cluster. A cluster of size one has no intra-cluster edge at all, which is a
# degenerate hierarchy rather than an unbalanced one, and it collapses the
# spectrum for reasons that have nothing to do with imbalance.
SIZE_VECTORS = [
    [8, 8, 8, 8, 8, 8, 8, 8],
    [12, 9, 8, 8, 8, 7, 7, 5],
    [19, 7, 7, 7, 6, 6, 6, 6],
    [28, 7, 7, 7, 5, 5, 3, 2],
]

N_DOMAINS = 4
CLUSTERS_PER_DOMAIN = 8

# Defaults of SpectralSubstrateEncoder; with learnable_adjacency false these are
# the weights used at every step of training.
W_SIB, W_COUSIN, W_GLOBAL = 1.0, 0.1, 0.01


def cv(sizes) -> float:
    return float(np.std(sizes) / np.mean(sizes))


def band_separation(sizes) -> float:
    """Spectral band separation of the adjacency the encoder rebuilds."""
    cluster_of, domain_of = [], []
    c = 0
    for d in range(N_DOMAINS):
        for k in range(CLUSTERS_PER_DOMAIN):
            cluster_of.extend([c] * sizes[k])
            domain_of.extend([d] * sizes[k])
            c += 1
    cluster_of, domain_of = np.array(cluster_of), np.array(domain_of)
    n = len(cluster_of)

    adj = np.full((n, n), W_GLOBAL)
    adj[domain_of[:, None] == domain_of[None, :]] = W_COUSIN
    adj[cluster_of[:, None] == cluster_of[None, :]] = W_SIB
    np.fill_diagonal(adj, 0.0)

    deg = adj.sum(1)
    lap = np.eye(n) - adj / np.sqrt(np.outer(deg, deg))
    ev = np.sort(np.linalg.eigvalsh(lap))[1:]  # drop the trivial zero

    n_clusters = N_DOMAINS * CLUSTERS_PER_DOMAIN
    bands = [ev[:N_DOMAINS - 1],
             ev[N_DOMAINS - 1:n_clusters - 1],
             ev[n_clusters - 1:]]
    spread = max(b.std() for b in bands if len(b))
    gap = min(bands[i + 1].min() - bands[i].max() for i in range(2))
    return float("inf") if spread <= 1e-12 else float(gap / spread)


def build_substrate(sizes) -> HierarchicalGraph:
    """4 domains x 8 clusters, with `sizes` items in each cluster of a domain."""
    assert len(sizes) == CLUSTERS_PER_DOMAIN
    assert sum(sizes) == 64, f"each domain must keep 64 items, got {sum(sizes)}"

    items_by_category = {}
    all_items = []
    cat_idx = 0
    for _ in range(N_DOMAINS):
        for c in range(CLUSTERS_PER_DOMAIN):
            cat_idx += 1
            cat_name = f"C{cat_idx}"
            items = [f"c{cat_idx}i{k + 1}" for k in range(sizes[c])]
            items_by_category[cat_name] = items
            all_items.extend(items)

    nodes = {
        "level_0": all_items,
        "level_1": [f"C{i}" for i in range(1, N_DOMAINS * CLUSTERS_PER_DOMAIN + 1)],
        "level_2": [f"D{i}" for i in range(1, N_DOMAINS + 1)],
    }

    hierarchy = {}
    for cat_name, items in items_by_category.items():
        for item in items:
            hierarchy[item] = cat_name

    domain_categories = {
        f"D{d + 1}": [f"C{d * CLUSTERS_PER_DOMAIN + c + 1}" for c in range(CLUSTERS_PER_DOMAIN)]
        for d in range(N_DOMAINS)
    }
    for domain, cats in domain_categories.items():
        for cat in cats:
            hierarchy[cat] = domain

    edges = {
        "level_0": _build_dense_item_edges(items_by_category, domain_categories),
        "level_1": _build_dense_category_edges(domain_categories),
        "level_2": [[f"D{i}", f"D{i + 1}"] for i in range(1, N_DOMAINS)],
    }
    return HierarchicalGraph(nodes=nodes, hierarchy=hierarchy, edges=edges)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default="data/ablation-unbalanced")
    args = ap.parse_args()

    manifest = []
    for sizes in SIZE_VECTORS:
        graph = build_substrate(sizes)
        traj, meta = generate_xor_trap_high_dataset(XORTrapHighConfig(seed=SEED), graph)

        c = cv(sizes)
        out = Path(args.out_root) / f"st-xor-wh_cv{int(round(c * 1000)):03d}"
        write(out, graph, traj, meta)

        sep = band_separation(sizes)
        manifest.append({"dir": str(out), "sizes": sizes, "cv": c,
                         "band_separation": sep,
                         "n_items": len(graph.nodes["level_0"]),
                         "n_trajectories": len(traj)})
        sep_s = "inf" if np.isinf(sep) else f"{sep:.2f}"
        print(f"  {out.name}: sizes={sizes} CV={c:.3f} band_sep={sep_s}")

    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out_root) / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {len(manifest)} datasets under {args.out_root}")


if __name__ == "__main__":
    main()
