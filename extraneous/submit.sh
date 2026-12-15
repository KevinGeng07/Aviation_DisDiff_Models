#!/bin/bash
# ---------------------------------------------------------------------------
# Extraneous sweep on Savio: 3 FFN inits × 3 optimizers = 9 runs of the 4_256 SWI_DiT base
# (alpha 0.5, 100 epochs, batch 256, seed 42, 20-step sampling), distilled from the 20M teacher,
# with validation metrics (2,048 fixed windows) logged every epoch.
#
# Per run, CHAIN training jobs are queued up front, each `afterany` the previous one: a link
# resumes from last.pt, and once the run has finished the remaining links exit in seconds. So a
# run that hits the 24 h limit (expected: ~25 h) continues automatically. Then one test-eval
# job per run (afterany its last link), one for the reference run, and a collector.
#
# Run from the repo root on a login node:
#   bash extraneous/submit.sh
#   INITS="xavier" OPTIMS="muon mars" bash extraneous/submit.sh     # a subset
#   CHAIN=4 bash extraneous/submit.sh                               # more resume links
# Rerunning is safe: runs with jobs still queued/running are skipped; finished runs only
# get their (skipped-if-done) eval.
# Outputs: extraneous/runs/<init>_<optim>/{model,logs}, extraneous/results/
# ---------------------------------------------------------------------------
set -e
[ -f extraneous/train.py ] || { echo "Run from the repo root"; exit 1; }

INITS=${INITS:-"xavier kaiming orthogonal"}
OPTIMS=${OPTIMS:-"adamw muon mars"}
ACCOUNT=${ACCOUNT:-fc_mixedav}
CHAIN=${CHAIN:-3}                   # training links per run (24 h each)
TIME=${TIME:-24:00:00}
REF=${REF:-finished_ckpt/alpha/distill_4_256_a0.5/model}
NC_PATH=${NC_PATH:-/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc}
PY=$HOME/.conda/envs/adsb/bin/python
SB="--account=$ACCOUNT --partition=savio3_gpu --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --nodes=1 --ntasks=1 --cpus-per-task=2"
mkdir -p extraneous/results/logs
case " $OPTIMS " in *" muon "*|*" mars "*)
  $PY -c "import pytorch_optimizer" 2>/dev/null || {
    echo "Muon / MARS need pytorch_optimizer in the job env. Install it once:"
    echo "  $HOME/.conda/envs/adsb/bin/pip install pytorch_optimizer==4.1.1"; exit 1; } ;;
esac

running() { squeue -h -u "$USER" -o "%j" | grep -qx "$1"; }

EVAL_IDS=
for I in $INITS; do
  for O in $OPTIMS; do
    N=${I}_${O}; D=extraneous/runs/$N; mkdir -p "$D/logs"
    if running "xt_$N" || running "xt_eval_$N"; then echo "skip $N: jobs still queued/running"; continue; fi
    PREV=
    if [ -f "$D/model/done" ]; then CHAIN_N=0; else CHAIN_N=$CHAIN; fi
    for c in $(seq 1 "$CHAIN_N"); do
      DEP=${PREV:+--dependency=afterany:$PREV}
      PREV=$(sbatch --parsable $SB $DEP --time="$TIME" --job-name="xt_$N" \
        --output="$D/logs/%x_%j.out" --error="$D/logs/%x_%j.err" \
        --export=ALL,INIT=$I,OPTIM=$O,OUT=$D/model,NC_PATH=$NC_PATH,REPO=$PWD extraneous/job_train.sh)
      PREV=${PREV%%;*}
    done
    E=$(sbatch --parsable $SB ${PREV:+--dependency=afterany:$PREV} --time=03:00:00 --job-name="xt_eval_$N" \
      --output="$D/logs/%x_%j.out" --error="$D/logs/%x_%j.err" \
      --wrap="$PY -u extraneous/eval_test.py $D/model --name $N --nc_path $NC_PATH")
    E=${E%%;*}; EVAL_IDS=$EVAL_IDS:$E
    echo "submitted $N: $CHAIN_N training links${PREV:+ (last $PREV)}, eval $E"
  done
done

if ! running xt_eval_reference; then
  E=$(sbatch --parsable $SB --time=03:00:00 --job-name=xt_eval_reference \
    --output=extraneous/results/logs/%x_%j.out --error=extraneous/results/logs/%x_%j.err \
    --wrap="$PY -u extraneous/eval_test.py $REF --name reference --nc_path $NC_PATH")
  E=${E%%;*}; EVAL_IDS=$EVAL_IDS:$E
  echo "submitted reference eval $E ($REF)"
fi

if [ -n "$EVAL_IDS" ]; then
  C=$(sbatch --parsable --account=$ACCOUNT --partition=savio3_gpu --qos=gtx2080_gpu3_normal \
    --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:30:00 --dependency=afterany$EVAL_IDS \
    --job-name=xt_collect --output=extraneous/results/logs/%x_%j.out --error=extraneous/results/logs/%x_%j.err \
    --wrap="$PY -u extraneous/collect.py && $PY extraneous/plot.py")
  echo "collector ${C%%;*} → extraneous/results/summary.md, val_curves.png"
fi
squeue -u "$USER" -o "%.10i %.24j %.8T %.10M %.20E" | grep -E "JOBID|xt_" || true
