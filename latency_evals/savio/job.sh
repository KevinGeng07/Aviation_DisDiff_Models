#!/bin/bash
# One latency link: times MODEL on DEVICE (cpu | gpu) at every batch size in BATCHES.
# Resumes from saved partial timings, so the next chained link continues where this one stopped.
# Submitted by latency_evals/savio/submit.sh; env: DEVICE, MODEL, BATCHES, N_CALLS, THREADS,
# NC_PATH, REPO, EXTRA_ARGS.
set -e
PY=$HOME/.conda/envs/adsb/bin/python
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"
NC_PATH=${NC_PATH:-/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc}
: "${DEVICE:?}" "${MODEL:?}"
BATCHES=${BATCHES:-"1 2 4 8 16 32 64"}
N_CALLS=${N_CALLS:-10000}

if [ "$DEVICE" = cpu ]; then
  THREADS=${THREADS:-${SLURM_CPUS_ON_NODE:-$(nproc)}}
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
  ARGS="--device cpu --threads $THREADS"
  lscpu | grep -E "Model name|^CPU\(s\)|Socket|NUMA node\(s\)" || true
else
  ARGS="--device cuda"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv || true
fi
echo "host $(hostname) | job $SLURM_JOB_ID | $MODEL on $DEVICE | batches $BATCHES | $N_CALLS calls"
$PY -u latency_evals/eval/latency_sweep.py run $ARGS --models "$MODEL" --batch_sizes $BATCHES \
    --n_calls "$N_CALLS" --nc_path "$NC_PATH" ${EXTRA_ARGS}
