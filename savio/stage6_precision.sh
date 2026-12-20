#!/bin/bash
# ---------------------------------------------------------------------------
# SLURM job script: stage 6 — post-training quantization (PTQ) of finished models, 1 GPU
# Evaluates each model at fp32 (reference), fp16, bf16, fp8, int8 and int4 with eval/precision_eval.py:
#   accuracy (minADE/minFDE/avgADE/avgFDE + turning) on the full test set for every precision,
#   latency for fp32/fp16/bf16 (fp8/int8/int4 are simulated: accuracy + model size only).
# Output: results/eval/stage_6_precision/<model name>.json (one per model; resumable).
#
# Usage (on Savio, from the repo root — the job runs in the folder you submit from):
#   sbatch savio/stage6_precision.sh finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_04
#   sbatch savio/stage6_precision.sh <folder> <folder> ...              # several models, one JSON each
#   EVAL_ARGS="--scope both --act_quant" sbatch savio/stage6_precision.sh <folder>
#                       # + <prec>_mixed (conditioning/input/output layers kept fp32) and _wa (activations too)
#   EVAL_ARGS="--precisions fp32 int4 --group_size 32" sbatch savio/stage6_precision.sh <folder>
# A progressive run folder holds one model per round: pass the round (…/model/steps_04), or the
# run folder for every round. Other models run at --n_steps (default 20; e.g. EVAL_ARGS="--n_steps 4").
# The same command again resumes a job cut off by its time limit.
# ---------------------------------------------------------------------------
#SBATCH --job-name=stage6_precision
#SBATCH --account=ac_mixedav
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out      # %x = job name, %j = job id
#SBATCH --error=logs/%x_%j.err

mkdir -p logs

module load anaconda3
source activate adsb
PYTHON=$HOME/.conda/envs/adsb/bin/python

[ $# -ge 1 ] || { echo "Usage: sbatch savio/stage6_precision.sh <model folder> [<model folder> ...]"; exit 1; }

NC_PATH=/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"

$PYTHON -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', '| fp8 dtype', hasattr(torch, 'float8_e4m3fn'))" \
    || { echo "Environment check failed (see .err log)"; exit 1; }

echo "Stage 6 precision | models: $* | extra args: ${EVAL_ARGS:-none}"
$PYTHON -u eval/precision_eval.py "$@" --nc_path $NC_PATH --num_workers ${SLURM_CPUS_PER_TASK:-2} $EVAL_ARGS
STATUS=$?
echo "Job finished at $(date) with exit code $STATUS"
exit $STATUS
