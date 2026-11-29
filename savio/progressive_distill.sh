#!/bin/bash
# ---------------------------------------------------------------------------
# Progressive distillation with ONE shared recipe for any number of base models, so runs on
# different architectures (DiT student, GRU, dit_cfm_7M, ...) are directly comparable.
# Submits one progressive job per base model, then one full_eval job (accuracy + latency, every
# round at its own step count) that waits for all of them.
#
# Standard recipe (override any of these as env vars):
#   START_STEPS=32        rounds 32→16, 16→8, 8→4, 4→2, 2→1 (teacher steps → student steps)
#   EPOCHS_PER_ROUND=30   cosine LR schedule restarts each round, LR → LR·MIN_LR_FRAC
#   LR=5e-5  MIN_LR_FRAC=0.5  MIN_STEPS=1  SEED=42
# Other job_stepwise.sh settings (TURN_WEIGHT, Z_WEIGHT, BATCH_SIZE, ...) pass through too.
#
# Usage (on Savio, from anywhere):
#   bash savio/progressive_distill.sh finished_ckpt/alpha/distill_4_256_a0.5 finished_ckpt/3_gru/gru3_1L_256_a0.5
#   bash savio/progressive_distill.sh finished_ckpt/1_teacher/dit_cfm_7M      # config found in configs/
#   EPOCHS_PER_ROUND=40 bash savio/progressive_distill.sh <base> ...          # another recipe
#   SEED=43 bash savio/progressive_distill.sh <base> ...                      # another training seed
#   EVAL=0 bash savio/progressive_distill.sh <base> ...                       # training only
#
# Naming: progressive_<label>_s<START_STEPS>e<EPOCHS_PER_ROUND>[_seed<SEED>], label = folder
# name without the distill_ prefix, e.g. progressive_4_256_a0.5_s32e30.
# Output: finished_ckpt/5_stepwise_distillation/<name>/model/steps_NN/
# Eval:   results/eval/full_progressive_s<START>e<EPOCHS>[_seed<SEED>].json (resumable: re-running
#         skips models already in it). Runs that already finished are not resubmitted, but are
#         still included in the eval.
# ---------------------------------------------------------------------------
set -e

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
mkdir -p logs results/eval

[ $# -ge 1 ] || { sed -n 2,30p "$0"; exit 1; }

export START_STEPS=${START_STEPS:-32}
export EPOCHS_PER_ROUND=${EPOCHS_PER_ROUND:-30}
export MIN_LR_FRAC=${MIN_LR_FRAC:-0.5}
export LR=${LR:-5e-5}
export MIN_STEPS=${MIN_STEPS:-1}
SEED=${SEED:-42}
EVAL=${EVAL:-1}
TIME_LIMIT=${TIME_LIMIT:-24:00:00}
TAG=s${START_STEPS}e${EPOCHS_PER_ROUND}$([ "$SEED" = 42 ] || echo "_seed$SEED")
OUT=finished_ckpt/5_stepwise_distillation
LAST_ROUND=$(printf "steps_%02d" "$MIN_STEPS")

echo "Recipe $TAG: steps $START_STEPS → $MIN_STEPS | $EPOCHS_PER_ROUND epochs/round (cosine) | lr $LR → ×$MIN_LR_FRAC | seed $SEED"

JOBS=()
RUN_DIRS=()
for BASE_DIR in "$@"; do
    BASE_DIR=${BASE_DIR%/}
    [ -d "$BASE_DIR" ] || { echo "ERROR: base model folder $BASE_DIR not found"; exit 1; }
    LABEL=$(basename "$BASE_DIR"); LABEL=${LABEL#distill_}
    NAME=progressive_${LABEL}_$TAG
    RUN_DIRS+=("$OUT/$NAME")

    # Architecture: student_config.json beside the checkpoint, else configs/teacher_<label>.json
    CFG=""
    if [ ! -f "$BASE_DIR/student_config.json" ] && [ ! -f "$BASE_DIR/model/student_config.json" ]; then
        CFG=${BASE_CONFIG:-configs/teacher_$LABEL.json}
        [ -f "$CFG" ] || { echo "ERROR: no student_config.json in $BASE_DIR and no $CFG; set BASE_CONFIG=<json>"; exit 1; }
    fi

    if [ -f "$OUT/$NAME/model/$LAST_ROUND/done" ]; then
        echo "$NAME  already finished, skipping training"
        continue
    fi
    if squeue -h -u "$USER" -n "$NAME" 2>/dev/null | grep -q .; then
        JOB=$(squeue -h -u "$USER" -n "$NAME" -o %i | head -1)
        echo "$NAME  already queued/running as job $JOB"
        JOBS+=("$JOB")
        continue
    fi
    mkdir -p "$OUT/$NAME/logs"
    JOB=$(sbatch --parsable --job-name="$NAME" --time="$TIME_LIMIT" \
                 --output="$OUT/$NAME/logs/%x_%j.out" --error="$OUT/$NAME/logs/%x_%j.err" \
                 --export=ALL,METHOD=progressive,BASE="$BASE_DIR",BASE_CONFIG="$CFG",RUN_NAME="$NAME",SEED="$SEED",OUTPUT_DIR="$REPO/$OUT/$NAME/model" \
                 savio/job_stepwise.sh)
    echo "$NAME  → job $JOB  ($OUT/$NAME/)"
    JOBS+=("$JOB")
done

if [ "$EVAL" = 1 ]; then
    EVAL_OUT=results/eval/full_progressive_$TAG.json
    DEP=()
    [ ${#JOBS[@]} -gt 0 ] && DEP=(--dependency=afterok:$(IFS=:; echo "${JOBS[*]}"))
    EJOB=$(SCRIPT=full_eval EVAL_ARGS="--out $EVAL_OUT" \
           sbatch --parsable --job-name="eval_progressive_$TAG" --time=12:00:00 "${DEP[@]}" \
                  --output="logs/eval_progressive_${TAG}_%j.out" --error="logs/eval_progressive_${TAG}_%j.err" \
                  savio/job_eval.sh "${RUN_DIRS[@]}")
    echo "eval_progressive_$TAG  → job $EJOB  ($([ ${#JOBS[@]} -gt 0 ] && echo "waits for ${JOBS[*]}; ")$EVAL_OUT)"
fi

squeue -u "$USER" -o "%.10i %.36j %.3t %.10M %.12a %R"
