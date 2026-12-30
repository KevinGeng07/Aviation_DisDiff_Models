#!/bin/bash
# ---------------------------------------------------------------------------
# Latency of the stage 1-3 architectures (2 teachers, 7 stage 2 students, 3 GRU students) at the standard
# setting: A40, fp32, 1 aircraft x 20 futures, 20 Euler steps, 10,000 calls; each model compiled
# (reduce-overhead) and uncompiled. One job, from the repo root:
#   sbatch latency_evals/savio/arch_latency.sh
# -> latency_evals/results/arch/arch_b1_k20.md / .json. Resubmitting after a time-out resumes.
# ---------------------------------------------------------------------------
#SBATCH --job-name=lt_arch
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
cd "${REPO:-$SLURM_SUBMIT_DIR}"
NC_PATH=${NC_PATH:-/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc}
nvidia-smi --query-gpu=name,driver_version --format=csv || { echo "no GPU visible on $(hostname)"; exit 1; }
$PY -u latency_evals/eval/arch_latency.py time --nc_path "$NC_PATH"
$PY -u latency_evals/eval/arch_latency.py table
