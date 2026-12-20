#!/bin/bash
# ---------------------------------------------------------------------------
# Rerun every 4_256 stage-6/7 result on the e20 progressive run
# (finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20, 20 epochs per round), the same
# chain GRU3 already uses. Same settings as the original runs; only the 4_256 base changes.
# Run savio/cleanup_4_256_old.sh --yes first (on Savio too, after git pull).
#
#   1. stage 6 PTQ   precision_eval on steps_04 (fp32/fp16/bf16/fp8/int8/int4)        1 job
#   2. stage 6 QAT   int8 + int4, 20 epochs (as collect_precision.py expects)         2 jobs
#   3. stage 7 seed 42, PTQ base: LoRA/MoE-LoRA × split/shared × int8/int4 × fp32/fp16   16 jobs
#   4. stage 7 seed 42, QAT base: same 16, each waits for its QAT job (afterok)        16 jobs
#   5. stage 7 seed 43, PTQ base                                                        16 jobs
#   6. k-curve for 4_256_int8ptq_lora and 4_256_int4qat_shmoe, after their models        2 jobs
#   7. one collector after everything: collect_precision, collect_lora, collect_moelora_full
#      (ptq + qat), collect_stage7_seed --seed 43, k_curve --collect
# (stage7_seed.sh also queues its own collector per group; harmless duplicates.)
#
# Optional (EXPLORATORY=1): the 3-epoch MoE-LoRA search sweeps on the e20 base, same grids as before
# (int4 PTQ base, fp16 adapters): smoke_e3 (27), moe_budget_e3 (23 + 3 plain), moe_nkr_e3 (12 + 3 plain),
# moe_e10 (plain LoRA r144, 10 epochs); each with its own collector (eval/collect_moelora.py).
#
# From the repo root on a login node:   bash savio/rerun_4_256_e20.sh      (EXPLORATORY=1 bash ... for the sweeps too)
# Resubmitting resumes: training continues from last.pt, finished evals are skipped.
# ---------------------------------------------------------------------------
set -e
[ -f savio/stage7_seed.sh ] || { echo "Run from the repo root"; exit 1; }
ACCOUNT=${ACCOUNT:-fc_mixedav}
PY=$HOME/.conda/envs/adsb/bin/python
NC_PATH=/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc
G=finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model
B=$G/steps_04
SB="--account=$ACCOUNT --partition=savio3_gpu --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --nodes=1 --ntasks=1 --cpus-per-task=2"
mkdir -p logs

[ -d "$B" ] && [ -d "$G/steps_08" ] || { echo "missing $B or $G/steps_08"; exit 1; }
LEFT=$(ls -d finished_ckpt/7_lora/*/4_256 finished_ckpt/7_moelora/{split,shared}/4_256 \
             finished_ckpt/7_seed43/*/*/4_256 finished_ckpt/6_qat/qat_*_progressive_4_256_a0.5 2>/dev/null || true)
[ -z "$LEFT" ] || { echo "Old 4_256 outputs still here (jobs would resume from them):"; echo "$LEFT";
                    echo "Run: bash savio/cleanup_4_256_old.sh --yes"; exit 1; }
ALL=

# 1. PTQ eval
export EVAL_ARGS="--out_dir results/eval/stage_6_precision/runs"
P=$(sbatch --parsable --account=$ACCOUNT --job-name=ptq_4_256_e20 --export=ALL savio/stage6_precision.sh $B); P=${P%%;*}
unset EVAL_ARGS
echo "1. PTQ eval $P"; ALL=$ALL:$P

# 2. QAT int8, int4
QIDS=
for Q in int8 int4; do
  J=$(sbatch --parsable --account=$ACCOUNT --job-name=qat_${Q}_4_256_e20 --export=ALL,PREC=$Q,EPOCHS=20 \
      savio/stage6_qat.sh $B); J=${J%%;*}
  QIDS=$QIDS:$J; ALL=$ALL:$J; echo "2. QAT $Q $J"
done
QIDS=${QIDS#:}

# 3-5. stage 7
run7() {   # args: env assignments; prints stage7_seed.sh output, collects job ids
  local out; out=$(env "$@" ARCHS=4_256 ACCOUNT=$ACCOUNT bash savio/stage7_seed.sh)
  echo "$out" | sed 's/^/   /'
  ALL=$ALL:$(echo "$out" | awk '/^submitted/{print $2}' | paste -sd: -)
  S7="$S7"$'\n'"$out"
}
S7=
echo "3. stage 7 seed 42 PTQ"; run7 SEED=42 METHOD=ptq
echo "4. stage 7 seed 42 QAT (after QAT $QIDS)"; run7 SEED=42 METHOD=qat DEPEND=$QIDS
echo "5. stage 7 seed 43 PTQ"; run7 SEED=43 METHOD=ptq

# 6. k-curve entries, each after the model it scores
id_of() { echo "$S7" | awk -v r="$1" '/^submitted/ && index($3, r) {print $2; exit}'; }
for M in 4_256_int8ptq_lora:7_lora/split/4_256/ptq/lora_fp16_ptq_int8_4_256_steps04_a0.5 \
         4_256_int4qat_shmoe:7_moelora/shared/4_256/qat/sharedmoelora_n12_k6_r16_fp16_qat_int4_4_256_steps04_a0.5; do
  L=${M%%:*}; DEP=$(id_of "${M#*:}")
  [ -n "$DEP" ] || { echo "could not find the job for ${M#*:}"; exit 1; }
  K=$(sbatch --parsable $SB --dependency=afterok:$DEP --time=03:00:00 --job-name=kcurve_$L \
      --output=logs/%x_%j.out --error=logs/%x_%j.err \
      --wrap="$PY -u eval/k_curve.py --models $L --ks 1 5 10 20 50 --nc_path $NC_PATH --num_workers 2 --out_dir results/eval/k_curve --no_latency")
  K=${K%%;*}; ALL=$ALL:$K; echo "6. k-curve $L $K (after $DEP)"
done

# 7. collector
C=$(sbatch --parsable $SB --dependency=afterany$ALL --time=00:30:00 --job-name=collect_4_256_e20 \
    --output=logs/%x_%j.out --error=logs/%x_%j.err \
    --wrap="$PY eval/collect_precision.py; $PY eval/collect_lora.py; $PY eval/collect_moelora_full.py --method ptq; $PY eval/collect_moelora_full.py --method qat; $PY eval/collect_stage7_seed.py --seed 43 --method ptq; $PY eval/k_curve.py --collect")
echo "7. collector ${C%%;*} after $(echo ${ALL#:} | tr ':' '\n' | wc -l | tr -d ' ') jobs → logs/collect_4_256_e20_${C%%;*}.out"
if [ "${EXPLORATORY:-0}" = 1 ]; then
  echo "8. exploratory MoE-LoRA sweeps"
  export ACCOUNT ARCH=4_256
  TAG=smoke_e3 bash savio/sweep_moelora_smoke.sh | tail -2
  TAG=moe_budget_e3 PLAIN_RANKS="16 32 64" CONFIGS="4:1:4 4:1:8 4:2:4 4:2:8 4:2:16 4:4:8 8:1:4 8:2:4 8:2:8 8:2:16 8:2:24 \
    8:4:4 8:4:8 8:4:16 8:4:24 8:6:8 8:6:16 8:6:24 12:2:8 12:2:16 12:2:24 12:4:8 12:4:16" bash savio/sweep_moelora_smoke.sh | tail -2
  TAG=moe_nkr_e3 PLAIN_RANKS="32 64 128" CONFIGS="4:2:8 4:2:16 4:4:8 4:4:16 6:2:8 6:2:16 6:4:8 6:4:16 \
    8:2:8 8:2:16 8:4:8 8:4:16" bash savio/sweep_moelora_smoke.sh | tail -2
  TAG=moe_e10 EPOCHS=10 TIME=04:00:00 CONFIGS=" " PLAIN_RANKS=144 bash savio/sweep_moelora_smoke.sh | tail -2
fi
squeue -u "$USER" -o "%.10i %.40j %.8T %.10M %.25E" | head -70
