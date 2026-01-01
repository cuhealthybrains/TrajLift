#!/usr/bin/env bash
# Reproduce the main synthetic results: nine models on three ST-XOR variants.
#
#   ./run.sh                 run everything
#   ./run.sh --stage 1       skip data generation, start from training
#   ./run.sh --stage 3       ablations only
#   ./run.sh --nj 4          run four training jobs at a time

set -euo pipefail

stage=0
nj=1                 # concurrent training jobs
data_dir=data
exp_dir=exp
max_epochs=100
patience=20

. ./utils/parse_options.sh

# Spread concurrent jobs over the visible GPUs. Without this every job binds to
# device 0 and --nj only oversubscribes one card. Restrict the pool by exporting
# CUDA_VISIBLE_DEVICES before calling this script.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -ra GPU_POOL <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPU_POOL < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || echo 0)
fi
[ ${#GPU_POOL[@]} -gt 0 ] || GPU_POOL=(0)
job_i=0

# model key -> config file
declare -A CONFIG=(
  [lstm]=configs/baselines/lstm_time.yaml
  [transformer]=configs/baselines/transformer_time.yaml
  [tgn]=configs/baselines/tgn.yaml
  [tgat]=configs/baselines/tgat.yaml
  [trajgat_plus]=configs/baselines/trajgat_plus.yaml
  [graphormer]=configs/baselines/graphormer.yaml
  [gat_seq]=configs/baselines/gat_seq.yaml
  [rgcn_seq]=configs/baselines/rgcn_seq.yaml
  [proposed]=configs/proposed.yaml
)
MODELS="lstm transformer tgn tgat trajgat_plus graphormer gat_seq rgcn_seq proposed"
DATASETS="st-xor st-xor-w st-xor-wh"

if [ $stage -le 0 ]; then
  echo "$(date '+%F %T') stage 0: generating the ST-XOR datasets"
  python local/generate_data.py --out-dir "$data_dir"
fi

if [ $stage -le 1 ]; then
  echo "$(date '+%F %T') stage 1: training ($(echo $MODELS | wc -w) models x $(echo $DATASETS | wc -w) datasets x 3 runs)"
  for ds in $DATASETS; do
    for m in $MODELS; do
      mkdir -p "$exp_dir/$ds"
      out="$exp_dir/$ds/$m"
      if [ -f "$out/config_0/metrics.json" ]; then
        echo "  skip (done): $ds/$m"
        continue
      fi
      echo "  train: $ds/$m"
      gpu=${GPU_POOL[$((job_i % ${#GPU_POOL[@]}))]}; job_i=$((job_i + 1))
      CUDA_VISIBLE_DEVICES=$gpu python local/train.py \
        --config "${CONFIG[$m]}" \
        --data-dir "$data_dir/$ds" \
        --exp-dir "$exp_dir/$ds" \
        --exp-name "$m" \
        --seed 0 \
        --num-runs 3 \
        --max-epochs $max_epochs \
        --patience $patience \
        --gpus 1 \
        --no-timestamp > "$exp_dir/$ds/$m.log" 2>&1 &
      # Cap concurrency; each job holds one GPU context.
      while [ "$(jobs -rp | wc -l)" -ge "$nj" ]; do wait -n; done
    done
  done
  wait
fi

if [ $stage -le 2 ]; then
  echo "$(date '+%F %T') stage 2: collecting results"
  python local/collect_results.py --exp-dir "$exp_dir" --out "$exp_dir/results.json"
fi

# ---------------------------------------------------------------------------
# Ablations, all on ST-XOR-wh:
#   (a) unbalanced hierarchies — cluster sizes vary, domains and total fixed
#   (b) corrupted timestamps   — latencies perturbed at test time only
#   (c) scale count            — every non-empty subset of the diffusion scales
# Only the proposed model takes part: (a) and (c) concern its hierarchy and its
# diffusion scales, neither of which a baseline has.
# ---------------------------------------------------------------------------
ABL_SEEDS=5

if [ $stage -le 3 ]; then
  echo "$(date '+%F %T') stage 3: building the unbalanced hierarchies"
  python local/build_unbalanced.py --out-root "$data_dir/ablation-unbalanced"
fi

if [ $stage -le 4 ]; then
  echo "$(date '+%F %T') stage 4: training the ablations"
  mkdir -p "$exp_dir/ablation-unbalanced" "$exp_dir/ablation-scales"

  # (a) one run per imbalance level
  for ds_path in "$data_dir/ablation-unbalanced"/*/; do
    ds=$(basename "$ds_path")
    [ -f "$ds_path/substrate.json" ] || continue
    if [ -f "$exp_dir/ablation-unbalanced/$ds/config_0/metrics.json" ]; then
      echo "  skip (done): unbalanced/$ds"; continue
    fi
    echo "  train: unbalanced/$ds"
    gpu=${GPU_POOL[$((job_i % ${#GPU_POOL[@]}))]}; job_i=$((job_i + 1))
    CUDA_VISIBLE_DEVICES=$gpu python local/train.py \
      --config configs/proposed.yaml --data-dir "$ds_path" \
      --exp-dir "$exp_dir/ablation-unbalanced" --exp-name "$ds" \
      --seed 0 --num-runs $ABL_SEEDS --max-epochs $max_epochs --patience $patience \
      --gpus 1 --no-timestamp > "$exp_dir/ablation-unbalanced/$ds.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$nj" ]; do wait -n; done
  done

  # (c) one run per scale subset
  for cfg in configs/scales/*.yaml; do
    tag=$(basename "$cfg" .yaml)
    if [ -f "$exp_dir/ablation-scales/$tag/config_0/metrics.json" ]; then
      echo "  skip (done): scales/$tag"; continue
    fi
    echo "  train: scales/$tag"
    gpu=${GPU_POOL[$((job_i % ${#GPU_POOL[@]}))]}; job_i=$((job_i + 1))
    CUDA_VISIBLE_DEVICES=$gpu python local/train.py \
      --config "$cfg" --data-dir "$data_dir/st-xor-wh" \
      --exp-dir "$exp_dir/ablation-scales" --exp-name "$tag" \
      --seed 0 --num-runs $ABL_SEEDS --max-epochs $max_epochs --patience $patience \
      --gpus 1 --no-timestamp > "$exp_dir/ablation-scales/$tag.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$nj" ]; do wait -n; done
  done
  wait
fi

if [ $stage -le 5 ]; then
  echo "$(date '+%F %T') stage 5: collecting the ablations"
  # (b) reuses the checkpoints trained in stage 1; nothing is retrained here.
  python local/eval_timing_robustness.py \
    --data-dir "$data_dir/st-xor-wh" \
    --ckpt-dir "$exp_dir/st-xor-wh/proposed/config_0" \
    --out "$exp_dir/ablation_timing_testtime.json" > /dev/null
  python local/collect_ablations.py --data-dir "$data_dir" --exp-dir "$exp_dir"
fi
