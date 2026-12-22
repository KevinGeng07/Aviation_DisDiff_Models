#!/bin/bash
# ---------------------------------------------------------------------------
# CKA + accuracy data for the 2 × 4 compression figure (eval/cka_compression.py), 1 GPU.
#   → results/eval/cka/cka_compression.json
# From the repo root:   sbatch savio/cka_compression.sh
# Other adapter base:   sbatch --export=ALL,EXTRA="--adapter_method qat --adapter_quant int8" savio/cka_compression.sh
# Needs the 4_256 e20 reruns (savio/rerun_4_256_e20.sh) to have finished; missing models are skipped.
# ---------------------------------------------------------------------------
#SBATCH --job-name=cka_compression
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
$PY -u eval/cka_compression.py --nc_path $NC_PATH --num_workers ${SLURM_CPUS_PER_TASK:-2} $EXTRA
