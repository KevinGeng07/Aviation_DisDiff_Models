#!/bin/bash
# ---------------------------------------------------------------------------
# Re-evaluate every finished MoE-LoRA run of one sweep (1 GPU job, all runs in sequence), then
# collect them into one file once it ends:  results/eval/stage_7_moelora/$TAG/$ARCH.json
#
# Run from the repo root on a login node (it only submits jobs):
#   bash savio/eval_moelora_sweep.sh                    # TAG=smoke_e3, ARCH=4_256
#   TAG=smoke_int8_e3 bash savio/eval_moelora_sweep.sh  # another sweep
# Existing evals in $EVAL_DIR are overwritten (--redo fp32). REDO= keeps them and only scores
# runs without one (use that to resume a job cut off by its time limit).
# ---------------------------------------------------------------------------
set -e

TAG=${TAG:-smoke_e3}
ARCH=${ARCH:-4_256}
TIME=${TIME:-06:00:00}
REDO=${REDO---redo fp32}
CKPT_DIR=finished_ckpt/7_moelora/$TAG
OUT_DIR=results/eval/stage_7_moelora/$TAG
EVAL_DIR=${EVAL_DIR:-$OUT_DIR/runs}

[ -f savio/stage6_precision.sh ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs

RUNS=$(ls -d $CKPT_DIR/$ARCH/ptq/*/model 2>/dev/null || true)
N=$(echo "$RUNS" | grep -c . || true)
[ "$N" -gt 0 ] || { echo "No runs in $CKPT_DIR/$ARCH/ptq/"; exit 1; }
echo "$N runs in $CKPT_DIR/$ARCH/ptq/"

J=$(EVAL_ARGS="--precisions fp32 --no_latency $REDO --out_dir $EVAL_DIR" \
  sbatch --parsable --job-name=eval_moe_$TAG --time=$TIME savio/stage6_precision.sh $RUNS)
J=${J%%;*}
echo "eval job $J → $EVAL_DIR"

C=$(sbatch --parsable --dependency=afterany:$J --job-name=collect_moe_$TAG \
  --account=fc_mixedav --partition=savio3_gpu --qos=gtx2080_gpu3_normal \
  --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:10:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$HOME/.conda/envs/adsb/bin/python eval/collect_moelora.py --ckpt_dir $CKPT_DIR --eval_dir $EVAL_DIR --out_dir $OUT_DIR")
C=${C%%;*}
echo "collector $C waits for $J → $OUT_DIR/$ARCH.json (table in logs/collect_moe_${TAG}_$C.out)"
