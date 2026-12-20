#!/bin/bash
# ---------------------------------------------------------------------------
# Accuracy vs latency across Euler step counts {1,2,4,8,16,20}, SWI_DiT 4_256 and GRU3, batch 32.
# One GPU job (GTX 2080 Ti), from the repo root:
#   sbatch latency_evals/savio/tradeoff.sh
# Steps (each resumes / skips what's already done, so resubmitting after a time-out is safe):
#   1. test-set accuracy WITH std for the 10 progressive e20 checkpoints (1,2,4,8,16 steps × 2 models)
#      → results/eval/stage_5_stepwise/stage5_std_e20.json        (eval/evaluate.py, K = 20)
#   2. latency, batch 32, 10,000 calls per point, 12 points
#      → latency_evals/results/tradeoff/latency/
#   3. table + plot → latency_evals/results/tradeoff/steps.md, steps.json, steps_tradeoff.png
# SKIP_STD=1 skips step 1 (the 1–16-step points then have means only, no x error bars).
# ---------------------------------------------------------------------------
#SBATCH --job-name=lt_tradeoff
#SBATCH --account=fc_mixedav
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -e
PY=$HOME/.conda/envs/adsb/bin/python
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"
NC_PATH=${NC_PATH:-/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc}
nvidia-smi --query-gpu=name,driver_version --format=csv || true

if [ -z "$SKIP_STD" ]; then
  echo "=== 1/3 accuracy with std (progressive e20, all rounds)"
  $PY -u eval/evaluate.py \
      finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model \
      finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20/model \
      --n_samples 20 --nc_path "$NC_PATH" --num_workers ${SLURM_CPUS_PER_TASK:-2} \
      --out results/eval/stage_5_stepwise/stage5_std_e20.json
fi

echo "=== 2/3 latency, batch 32"
$PY -u latency_evals/eval/tradeoff.py time --device cuda --nc_path "$NC_PATH"

echo "=== 3/3 table + plot"
$PY -u latency_evals/eval/tradeoff.py plot
