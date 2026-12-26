#!/bin/bash
# ---------------------------------------------------------------------------
# CKA to the fp32 student, PTQ vs QAT, at W8A16 / W8A8 / W4A16 / W4A8 (eval/cka_precision.py), 1 GPU.
#   → results/eval/cka/cka_precision.json      (both architectures, one job)
# From the repo root:   sbatch savio/cka_precision.sh
# Quick check:          sbatch --time=00:20:00 --export=ALL,EXTRA="--max_batches 4 --groups 2 --out logs/cka_precision_test.json" savio/cka_precision.sh
# ---------------------------------------------------------------------------
#SBATCH --job-name=cka_precision
#SBATCH --account=fc_mixedav
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
mkdir -p logs
PY=$HOME/.conda/envs/adsb/bin/python
cd "${REPO:-$SLURM_SUBMIT_DIR}"
NC_PATH=/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc
$PY -u eval/cka_precision.py --nc_path $NC_PATH --num_workers ${SLURM_CPUS_PER_TASK:-2} $EXTRA
