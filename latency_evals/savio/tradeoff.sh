#!/bin/bash
# ---------------------------------------------------------------------------
# Accuracy vs latency across Euler step counts {1,2,4,8,16,20}, SWI_DiT 4_256 and GRU3. Default = the
# deployment setting: batch 1 × K = 20 futures per call (the K the accuracy is scored at), torch.compile
# reduce-overhead (CUDA graphs), fp16, 10,000 calls → files *_b1_k20_ro_fp16.*, steps_b1_k20_ro_fp16.md / .png.
# PREC=fp32 times fp32 instead (→ *_b1_k20_ro.*).
# Throughput point instead: B=32 MODE=eager N_CALLS=3000 (→ *_b32_k20_fp16.*). One A40 job, from the repo root:
#   sbatch latency_evals/savio/tradeoff.sh
# Steps (each resumes / skips what's already done, so resubmitting after a time-out is safe):
#   1. test-set accuracy WITH std for the 10 progressive e20 checkpoints (1,2,4,8,16 steps × 2 models)
#      → results/eval/stage_5_stepwise/stage5_std_e20.json        (eval/evaluate.py, K = 20)
#   2. latency, batch $B × K $K, $N_CALLS calls per point, 12 points
#      → latency_evals/results/tradeoff/latency/
#   3. table + plot → latency_evals/results/tradeoff/steps_<settings>.md / .json, steps_tradeoff_<settings>.png
# SKIP_STD=1 skips step 1 (the 1–16-step points then have means only, no x error bars).
# ---------------------------------------------------------------------------
#SBATCH --job-name=lt_tradeoff
#SBATCH --account=fc_mixedav
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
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

# defaults = the deployment setting shared with quant_tradeoff.sh: 1 aircraft × K = 20 futures, CUDA graphs
B=${B:-1}; K=${K:-20}; MODE=${MODE:-reduce-overhead}; PREC=${PREC:-fp16}; N_CALLS=${N_CALLS:-10000}
SET="--batch_size $B --n_samples $K --compile_mode $MODE --precision $PREC"
echo "=== 2/3 latency, batch $B × K $K, $MODE, $PREC, $N_CALLS calls per point"
$PY -u latency_evals/eval/tradeoff.py time --device cuda --nc_path "$NC_PATH" $SET --n_calls $N_CALLS

echo "=== 3/3 table + plot"
$PY -u latency_evals/eval/tradeoff.py plot $SET
$PY -u latency_evals/eval/tradeoff.py plot $SET --x minFDE
