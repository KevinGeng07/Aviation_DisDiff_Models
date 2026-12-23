#!/bin/bash
# ---------------------------------------------------------------------------
# Multi-seed runs for the headline pipeline: trains what is missing for seeds 42/43/44, evaluates
# every seed with identical settings, and collects mean ± std over seeds. Run on a LOGIN node; it
# only submits jobs (each one waits for the jobs it needs):
#
#   per seed, per chain:  base student (100 epochs, distill_run)  →  progressive e20 (32→1 steps)
#     4_256  α 0.5   finished_ckpt/alpha/distill_4_256_a0.5[_s<seed>]
#                    finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20[_s<seed>]
#     GRU3   α 0.5   finished_ckpt/3_gru/gru3_1L_256_a0.5[_s<seed>]
#                    finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20[_s<seed>]
#     scratch        finished_ckpt/baseline/scratch_4_256[_s<seed>]        (α 1.0, no progressive)
#   ABLATIONS=1 adds: distill_4_256 (α 0.7), distill_4_256_a0.1 / _a0.3, gru1_2L_256 / gru2_2L_256 /
#                     gru3_1L_256 (α 0.7)
#   eval   one eval/evaluate.py job per chain and seed (K = 20; bases at 20 Euler steps, progressive
#          rounds at their own count) → results/eval/seeds/<chain>_s<seed>.json
#   collect eval/collect_seeds.py → results/eval/seeds/summary.{json,md}
#
# Seed 42 runs already exist, so they are only re-evaluated (same eval settings for every seed).
# Finished runs are skipped, runs still queued are waited for, stopped ones are resumed: when jobs
# hit their time limit, just run this script again.
#
# Usage (from the repo root on Savio):
#   DRY=1 bash savio/multiseed.sh            # print what would be submitted, submit nothing
#   bash savio/multiseed.sh                  # headline chains, seeds 42 43 44
#   ABLATIONS=1 bash savio/multiseed.sh      # + the ablation runs
#   SEEDS="43 44" bash savio/multiseed.sh    # other seeds
# Account: SBATCH_ACCOUNT (default fc_mixedav) overrides the #SBATCH --account in the job scripts.
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
[ -f savio/submit_distill_run.sh ] || { echo "Run from the repo root"; exit 1; }

export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-fc_mixedav}
SEEDS=${SEEDS:-"42 43 44"}
ABLATIONS=${ABLATIONS:-0}
DRY=${DRY:-0}
EPOCHS=100              # base students (submit_distill_run default)
EPOCHS_PER_ROUND=20     # progressive e20, as in the seed-42 runs
PY=$HOME/.conda/envs/adsb/bin/python
OUTD=results/eval/seeds
STEP=finished_ckpt/5_stepwise_distillation
S4=configs/students/swi_dit_4L_256.json
mkdir -p logs "$OUTD"

# every base student needs the teacher; without it each job dies in seconds and all jobs waiting
# on it end up DependencyNeverSatisfied
TEACHER=${TEACHER_CKPT:-finished_ckpt/1_teacher/dit_cfm_20M/best.pt}
if [ ! -f "$TEACHER" ]; then
  echo "ERROR: teacher checkpoint $TEACHER not found. Restore it first:"
  echo "  $PY finished_ckpt/decompress_ckpts.py 1_teacher"
  exit 1
fi

log() { echo "$*" >&2; }
# id of the queued/running job of this name; a job stuck on DependencyNeverSatisfied (the job it
# waited for failed or hit its time limit) is cancelled instead, so the caller resubmits it
jid() {
  local id reason
  read -r id reason < <(squeue -h -u "$USER" -n "$1" -o "%i %r" 2>/dev/null | head -1)
  if [ "${reason:-}" = DependencyNeverSatisfied ]; then
    log "  cancel  $1 ($id: what it waited for failed or timed out; resubmitting)"
    [ "$DRY" = 1 ] || scancel "$id"
    return
  fi
  echo "${id:-}"
}
last_epoch() { local e; e=$(tail -1 "$1" 2>/dev/null | cut -d, -f1); [[ $e =~ ^[0-9]+$ ]] && echo "$e" || echo 0; }

# base student → prints the job id to wait for ("" if already finished)
base() {   # name student alpha seed dir
  local name=$1 student=$2 alpha=$3 seed=$4 dir=$5 id resume=""
  if [ "$(last_epoch "$dir/model/metrics.csv")" -ge $EPOCHS ]; then log "  done    $name"; return; fi
  id=$(jid "$name"); if [ -n "$id" ]; then log "  queued  $name ($id)"; echo "$id"; return; fi
  [ -e "$dir/model" ] && resume=--resume
  log "  submit  $name ${resume:+(resume)}"
  if [ "$DRY" = 1 ]; then echo "DRY"; return; fi
  bash savio/submit_distill_run.sh --name "$name" --student "$student" --alpha "$alpha" --seed "$seed" \
       --save_dir "$dir" $resume >&2 || { log "  FAILED to submit $name"; return; }
  jid "$name"
}

# progressive distillation of a base → prints the job id to wait for ("" if already finished)
prog() {   # name base_dir seed dep
  local name=$1 bdir=$2 seed=$3 dep=$4 id
  if [ -f "$STEP/$name/model/steps_01/done" ] || \
     [ "$(last_epoch "$STEP/$name/model/steps_01/metrics.csv")" -ge $EPOCHS_PER_ROUND ]; then
    log "  done    $name"; return; fi
  id=$(jid "$name"); if [ -n "$id" ]; then log "  queued  $name ($id)"; echo "$id"; return; fi
  log "  submit  $name ${dep:+(after $dep)}"
  if [ "$DRY" = 1 ]; then echo "DRY"; return; fi
  mkdir -p "$STEP/$name/logs"
  id=$(sbatch --parsable --job-name="$name" --time=24:00:00 ${dep:+--dependency=afterok:$dep} \
         --output="$STEP/$name/logs/%x_%j.out" --error="$STEP/$name/logs/%x_%j.err" \
         --export=ALL,METHOD=progressive,BASE="$bdir",RUN_NAME="$name",SEED="$seed",EPOCHS_PER_ROUND=$EPOCHS_PER_ROUND,OUTPUT_DIR="$REPO/$STEP/$name/model" \
         savio/job_stepwise.sh) || { log "  FAILED to submit $name"; return; }
  echo "${id%%;*}"
}

# evaluation of some folders → prints its job id; skipped when nothing new is trained and the
# JSON exists (evaluate.py itself skips models already in the JSON, so resubmitting is safe)
EVAL_IDS=""
evaljob() {   # name deps folders...
  local name=$1 deps=$2; shift 2
  local out=$OUTD/$name.json id
  if [ -z "$deps" ] && [ -f "$out" ] && [ "$($PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['folders']))" "$out" 2>/dev/null)" -ge "$#" ] 2>/dev/null; then
    log "  done    eval $name"; return; fi
  id=$(jid "ms_eval_$name"); if [ -n "$id" ]; then log "  queued  eval $name ($id)"; EVAL_IDS+=":$id"; return; fi
  log "  submit  eval $name ${deps:+(after${deps//:/ })}"
  [ "$DRY" = 1 ] && return
  id=$(SCRIPT=evaluate EVAL_ARGS="--out $out" sbatch --parsable --job-name="ms_eval_$name" --time=08:00:00 \
         ${deps:+--dependency=afterok$deps} savio/job_eval.sh "$@") || { log "  FAILED to submit eval $name"; return; }
  EVAL_IDS+=":${id%%;*}"
}

dep() { local d=""; for x in "$@"; do [ -n "$x" ] && [ "$x" != DRY ] && d+=":$x"; done; echo "$d"; }

for s in $SEEDS; do
  SUF=$([ "$s" = 42 ] || echo "_s$s")
  log "=== seed $s ==="

  b=$(base distill_4_256_a0.5$SUF $S4 0.5 $s finished_ckpt/alpha/distill_4_256_a0.5$SUF)
  p=$(prog progressive_4_256_a0.5_e20$SUF finished_ckpt/alpha/distill_4_256_a0.5$SUF $s "$(dep $b)")
  evaljob 4_256_s$s "$(dep $b $p)" finished_ckpt/alpha/distill_4_256_a0.5$SUF $STEP/progressive_4_256_a0.5_e20$SUF

  b=$(base gru3_1L_256_a0.5$SUF configs/students/gru3_1L_256.json 0.5 $s finished_ckpt/3_gru/gru3_1L_256_a0.5$SUF)
  p=$(prog progressive_gru3_1L_256_a0.5_e20$SUF finished_ckpt/3_gru/gru3_1L_256_a0.5$SUF $s "$(dep $b)")
  evaljob gru3_s$s "$(dep $b $p)" finished_ckpt/3_gru/gru3_1L_256_a0.5$SUF $STEP/progressive_gru3_1L_256_a0.5_e20$SUF

  b=$(base scratch_4_256$SUF $S4 1.0 $s finished_ckpt/baseline/scratch_4_256$SUF)
  evaljob scratch_s$s "$(dep $b)" finished_ckpt/baseline/scratch_4_256$SUF

  if [ "$ABLATIONS" = 1 ]; then
    ids=(); dirs=()
    ids+=("$(base distill_4_256$SUF $S4 0.7 $s finished_ckpt/2_architecture/distill_4_256$SUF)")
    dirs+=(finished_ckpt/2_architecture/distill_4_256$SUF)
    for a in 0.1 0.3; do
      ids+=("$(base distill_4_256_a$a$SUF $S4 $a $s finished_ckpt/alpha/distill_4_256_a$a$SUF)")
      dirs+=(finished_ckpt/alpha/distill_4_256_a$a$SUF)
    done
    for g in gru1_2L_256 gru2_2L_256 gru3_1L_256; do
      ids+=("$(base $g$SUF configs/students/$g.json 0.7 $s finished_ckpt/3_gru/$g$SUF)")
      dirs+=(finished_ckpt/3_gru/$g$SUF)
    done
    evaljob ablations_s$s "$(dep "${ids[@]}")" "${dirs[@]}"
  fi
done

log "=== collect ==="
if [ "$DRY" = 1 ]; then log "  (dry run: nothing submitted)"; exit 0; fi
if [ -n "$EVAL_IDS" ]; then
  C=$(sbatch --parsable --job-name=ms_collect --dependency=afterany$EVAL_IDS --partition=savio3_gpu \
        --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:10:00 \
        --output=logs/%x_%j.out --error=logs/%x_%j.err --wrap="$PY eval/collect_seeds.py")
  log "  collector ${C%%;*} after the eval jobs → $OUTD/summary.md"
else
  $PY eval/collect_seeds.py
fi
squeue -u "$USER" -o "%.10i %.40j %.3t %.10M %R"
