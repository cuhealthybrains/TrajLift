# Synthetic experiments

Code accompanying the synthetic experiments in the paper.

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
./run.sh              # generate data, train, print the tables
./run.sh --stage 1    # skip data generation
./run.sh --stage 3    # ablations only
./run.sh --nj 4       # four concurrent training jobs
```

Stages 0–2 produce the main table; stages 3–5 build the ablation data, train
the ablations and print their tables. On one GPU the full sweep takes several
hours; `--nj` scales it down close to linearly.

## Layout

```
run.sh                          five stages, from data generation to tables
local/
  generate_data.py              builds the three ST-XOR variants
  train.py                      training entry point
  collect_results.py            assembles the main table
  build_unbalanced.py           unbalanced hierarchies, with band separation
  eval_timing_robustness.py     test-time latency perturbation
  collect_ablations.py          assembles the ablation tables
configs/
  proposed.yaml                 the proposed model
  baselines/                    one YAML per baseline
  scales/                       one YAML per subset of the diffusion scales
src/
  data/                         graph construction, generators, loaders
  models/proposed/              the proposed model
  models/baselines/             the eight baselines
  trainer.py                    LightningModule wrapper and model registry
```
