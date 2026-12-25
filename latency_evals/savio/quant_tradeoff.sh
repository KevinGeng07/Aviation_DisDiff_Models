#!/bin/bash
# ---------------------------------------------------------------------------
# Accuracy vs latency at fp32 / fp16 / bf16 / fp8 / int8 / int4 (PTQ only) for the 4-step SWI_DiT
# 4_256 and GRU3 students (e20 progressive runs), on one A40. From the repo root:
#   sbatch latency_evals/savio/quant_tradeoff.sh
# Steps (each skips what's already done, so resubmitting after a time-out resumes):
#   0. PTQ accuracy of the 4_256 e20 4-step model, if savio/rerun_4_256_e20.sh hasn't written it yet
#      → results/eval/stage_6_precision/wa/runs/progressive_4_256_a0.5_e20_4step.json   (GRU3's exists)
#   1. check       rewritten model (attention / GRU as nn.Linear) == original
#   2. time        real kernels, batch $B × K = 20 futures (default B=1, reduce-overhead), $N_CALLS calls (default 10,000;
#                  + the original fp32 model) → quant/latency/<model>_<prec>_b32_k20.json
#   3. crosscheck  real quantized vs simulated PTQ accuracy on the same 2,048 test windows
#   4. plot        → latency_evals/results/quant/precision_b1_k20_ro[_ptq].md / .json / precision_tradeoff_b1_k20_ro[_ptq].png
# PTQ only (no QAT rows; → precision_ptq.md/.json/_tradeoff_ptq.png): PTQ_ONLY=1 sbatch latency_evals/savio/quant_tradeoff.sh
# Only some precisions: PRECS="fp32 fp16 w8a16 int4" sbatch latency_evals/savio/quant_tradeoff.sh
# Other settings get their own files (e.g. *_b1_ro.json, precision_b1_ro.md), nothing is overwritten:
#   B=32 MODE=default N_CALLS=3000 sbatch latency_evals/savio/quant_tradeoff.sh   # throughput point → precision.md
#   K=1 sbatch latency_evals/savio/quant_tradeoff.sh                              # best case for weight-only kernels
# Needs torchao in the env, matched to its torch version (see the check below).
# ---------------------------------------------------------------------------
#SBATCH --job-name=lt_quant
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
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv || { echo "no GPU visible on $(hostname); not timing on CPU"; exit 1; }
$PY -c "import torch, torchao; print('torch', torch.__version__, '| torchao', torchao.__version__, '| CUDA', torch.version.cuda)" || {
  echo "torchao missing or broken. Install the release that matches your torch (torch 2.9 → torchao 0.14.x,"
  echo "2.8 → 0.13.x, 2.7 → 0.11/0.12, 2.6 → 0.10), e.g.:  $HOME/.conda/envs/adsb/bin/pip install 'torchao==0.14.1'"; exit 1; }

ACC=results/eval/stage_6_precision/wa/runs/progressive_4_256_a0.5_e20_4step.json
if [ ! -f "$ACC" ]; then
  echo "=== 0/4 PTQ accuracy of the 4_256 e20 4-step model"
  $PY -u eval/precision_eval.py finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_04 \
      --no_latency --out_dir results/eval/stage_6_precision/wa/runs --nc_path "$NC_PATH" --num_workers 4
fi

S=latency_evals/eval/quant_tradeoff.py
echo "=== 1/4 rewrite check";  $PY -u $S check --nc_path "$NC_PATH"
# defaults = the deployment setting shared with tradeoff.sh: 1 aircraft × K = 20 futures, CUDA graphs
K=${K:-20}; B=${B:-1}; N_CALLS=${N_CALLS:-10000}
MODE=${MODE:-reduce-overhead}          # default: plain torch.compile (with B=32: the precision.md files)
P=${PRECS:+--precisions $PRECS}        # e.g. PRECS="fp32 fp16 w8a16 w8a16_mixed int4 w8a8 w8a8_mixed"
PO=${PTQ_ONLY:+--ptq_only}             # PTQ_ONLY=1: no QAT rows; files precision_ptq.*
echo "=== 2/4 latency, batch $B, K $K, compile $MODE"
$PY -u $S time --nc_path "$NC_PATH" --batch_size $B --n_samples $K --n_calls $N_CALLS --compile_mode $MODE $P
echo "=== 3/4 cross-check";    $PY -u $S crosscheck --nc_path "$NC_PATH" $P $PO
echo "=== 4/4 plot";           $PY -u $S plot --batch_size $B --n_samples $K --compile_mode $MODE $PO
