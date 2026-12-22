#!/bin/bash
# ---------------------------------------------------------------------------
# Latency sweep on Savio: {dit_cfm_20M, dit_cfm_7M, swi_dit_4_256, gru3_1L_256}
#   × batch {1,2,4,8,16,32,64} × {GPU (GTX 2080 Ti), CPU (one whole savio3 node)},
#   10,000 timed calls each, 95% CIs.
#
# Per (device, model): CHAIN_* jobs chained `afterany`. Each link resumes from the saved partial
# timings, and once every batch size is done the remaining links exit in seconds. Then a
# collector writes latency_evals/results/summary.md and latency.png.
#
# Run from the repo root on a login node:
#   bash latency_evals/savio/submit.sh
#   DEVICES=gpu bash latency_evals/savio/submit.sh                  # GPU only
#   MODELS="dit_cfm_20M" DEVICES=cpu bash latency_evals/savio/submit.sh
#   CPU_CONSTRAINT=<feature> bash latency_evals/savio/submit.sh     # pin one savio3 node type
#   GPU=A40 DEVICES=gpu bash latency_evals/savio/submit.sh          # GPU half on an A40 instead of a 2080 Ti
# Rerunning is safe: (device, model) pairs with jobs queued or running, and finished pairs, are skipped.
# ---------------------------------------------------------------------------
set -e
[ -f latency_evals/eval/latency_sweep.py ] || { echo "Run from the repo root"; exit 1; }

DEVICES=${DEVICES:-"gpu cpu"}
MODELS=${MODELS:-"dit_cfm_20M dit_cfm_7M swi_dit_4_256 gru3_1L_256"}
BATCHES=${BATCHES:-"1 2 4 8 16 32 64"}
N_CALLS=${N_CALLS:-10000}
ACCOUNT=${ACCOUNT:-fc_mixedav}
CHAIN_GPU=${CHAIN_GPU:-2}; TIME_GPU=${TIME_GPU:-24:00:00}
CHAIN_CPU=${CHAIN_CPU:-3}; TIME_CPU=${TIME_CPU:-72:00:00}
THREADS=${THREADS:-32}                       # CPU intra-op threads (savio3 nodes have >= 32 cores)
CPU_CONSTRAINT=${CPU_CONSTRAINT:-}
NC_PATH=${NC_PATH:-/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc}
PY=$HOME/.conda/envs/adsb/bin/python
GPU=${GPU:-GTX2080TI}                         # GTX2080TI or A40 (all GPU results in one figure must share it)
case $GPU in
  A40) GPU_REQ="--qos=a40_gpu3_normal --gres=gpu:A40:1 --cpus-per-task=8" ;;
  *)   GPU_REQ="--qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --cpus-per-task=2" ;;
esac
GPU_SB="--account=$ACCOUNT --partition=savio3_gpu $GPU_REQ --nodes=1 --ntasks=1"
CPU_SB="--account=$ACCOUNT --partition=savio3 --qos=savio_normal --nodes=1 --ntasks=1 --exclusive ${CPU_CONSTRAINT:+--constraint=$CPU_CONSTRAINT}"
LOGS=latency_evals/results/logs; mkdir -p "$LOGS"

export BATCHES N_CALLS THREADS NC_PATH REPO=$PWD   # passed to the jobs through --export=ALL

running() { squeue -h -u "$USER" -o "%j" | grep -qx "$1"; }
finished() { for B in $BATCHES; do [ -f "latency_evals/results/$1/$2_b$B.json" ] || return 1; done; }

IDS=
for DEV in $DEVICES; do
  if [ "$DEV" = gpu ]; then SB=$GPU_SB; CHAIN=$CHAIN_GPU; TIME=$TIME_GPU; else SB=$CPU_SB; CHAIN=$CHAIN_CPU; TIME=$TIME_CPU; fi
  for M in $MODELS; do
    J=lt_${DEV}_$M
    if running "$J"; then echo "skip $J: queued/running"; continue; fi
    if finished "$DEV" "$M"; then echo "skip $J: all batch sizes done"; continue; fi
    PREV=
    for c in $(seq 1 "$CHAIN"); do
      PREV=$(sbatch --parsable $SB ${PREV:+--dependency=afterany:$PREV} --time="$TIME" --job-name="$J" \
        --output="$LOGS/%x_%j.out" --error="$LOGS/%x_%j.err" \
        --export=ALL,DEVICE=$DEV,MODEL=$M \
        latency_evals/savio/job.sh)
      PREV=${PREV%%;*}
    done
    IDS=$IDS:$PREV
    echo "submitted $J: $CHAIN links (last $PREV)"
  done
done

if [ -n "$IDS" ]; then
  C=$(sbatch --parsable --account=$ACCOUNT --partition=savio3_htc --qos=savio_normal --ntasks=1 --cpus-per-task=1 \
    --time=00:20:00 --dependency=afterany$IDS --job-name=lt_collect \
    --output="$LOGS/%x_%j.out" --error="$LOGS/%x_%j.err" \
    --wrap="$PY -u latency_evals/eval/latency_sweep.py collect")
  echo "collector ${C%%;*} → latency_evals/results/summary.md, latency.png"
fi
squeue -u "$USER" -o "%.10i %.26j %.8T %.10M %.20E" | grep -E "JOBID|lt_" || true
