#!/bin/bash
# ---------------------------------------------------------------------------
# Stage 7 adapter runs for one training seed, on a PTQ or QAT base. Up to 32 jobs =
#   COMBOS x {4_256, gru3} x QUANTS x {fp32, fp16 adapter}
#     lora:split      plain LoRA r16 per FFN
#     lora:shared     ONE LoRA r16 for all FFNs
#     moelora:split   MoE-LoRA n:k:r = $SPLIT per FFN
#     moelora:shared  ONE MoE-LoRA n:k:r = $SHARED for all FFNs
# Same settings as every stage 7 run (10 epochs, lr 1e-4, r16/a32 (MoE: alpha = 2·rank), two_step target
# = progressive steps_08); only the seed and the base change. METHOD=ptq rounds the fp32 progressive
# model to $QUANT; METHOD=qat starts from the stage 6 QAT model (finished_ckpt/6_qat/qat_<quant>_…),
# re-rounded to $QUANT (idempotent). The train/val/test split stays the base's (split_seed 42).
# Each job trains, then evals; one collector job (afterany on all) writes the result files.
#
# Layout (seed 42 goes next to the existing runs; other seeds get their own tree):
#   SEED=42  finished_ckpt/7_<lora|moelora>/<split|shared>/<arch>/<method>/<run>/model
#            results/eval/stage_7_<lora|moelora>/runs/<split|shared>/<run>_4step.json
#            → stage_7_lora/{split,shared}_<method>.json, stage_7_moelora/{split,shared}[_qat].json
#   else     finished_ckpt/7_seed<SEED>/<lora|moelora>/<split|shared>/<arch>/<method>/<run>/model
#            results/eval/stage_7_seed<SEED>/runs/<lora|moelora>/<split|shared>/<run>_4step.json
#            → stage_7_seed<SEED>/{split,shared}_{lora,moelora}[_qat].json  (with seed 42 + mean per config)
#   run = [shared]lora_<dtype>_<method>_<quant>_<arch>_steps04_a0.5
#         [shared]moelora_n<n>_k<k>_r<r>_<dtype>_<method>_<quant>_<arch>_steps04_a0.5
#
# Run from the repo root on a login node (it only submits jobs):
#   bash savio/stage7_seed.sh                                   # seed 43, PTQ, all 32
#   METHOD=qat QUANTS=int4 SEED=42 COMBOS="lora:shared moelora:split moelora:shared" bash savio/stage7_seed.sh
#   METHOD=qat QUANTS=int4 SEED=43 bash savio/stage7_seed.sh
#   DEPEND=123:124 METHOD=qat SEED=42 bash savio/stage7_seed.sh  # start after jobs 123, 124 succeed (e.g. the QAT bases)
# Resubmitting the same command resumes (training from last.pt; finished evals are skipped).
# ---------------------------------------------------------------------------
set -e

SEED=${SEED:-43}
METHOD=${METHOD:-ptq}            # ptq | qat
COMBOS=${COMBOS:-"lora:split lora:shared moelora:split moelora:shared"}
ARCHS=${ARCHS:-"4_256 gru3"}
QUANTS=${QUANTS:-"int8 int4"}
DTYPES=${DTYPES:-"fp32 fp16"}
SPLIT=${SPLIT:-8:4:16}           # MoE experts:top_k:rank
SHARED=${SHARED:-12:6:16}
EPOCHS=${EPOCHS:-10}
TIME=${TIME:-04:00:00}           # ~10 min/epoch on a 2080 Ti → ~1.7 h for 10 epochs + eval
ACCOUNT=${ACCOUNT:-fc_mixedav}
PY=$HOME/.conda/envs/adsb/bin/python

[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
case $METHOD in ptq|qat) ;; *) echo "METHOD must be ptq or qat"; exit 1;; esac
mkdir -p logs

IDS=
for A in $ARCHS; do
  if [ "$A" = gru3 ]; then
    PROG=progressive_gru3_1L_256_a0.5_e20
    CFG_SPLIT=configs/LoRAs/gru3_1L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/gru3_1L_256_shared_lora.json
  else
    PROG=progressive_4_256_a0.5_e20
    CFG_SPLIT=configs/LoRAs/swi_dit_4L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/swi_dit_4L_256_shared_lora.json
  fi
  G=finished_ckpt/5_stepwise_distillation/$PROG/model
  for C in $COMBOS; do
    IFS=: read T K <<< "$C"
    case "$T:$K" in lora:split|lora:shared|moelora:split|moelora:shared) ;; *) echo "bad combo $C"; exit 1;; esac
    if [ "$K" = shared ]; then CFG=$CFG_SHARED; NKR=$SHARED; P=shared; else CFG=$CFG_SPLIT; NKR=$SPLIT; P=; fi
    if [ "$T" = moelora ]; then
      IFS=: read N TK R <<< "$NKR"
      PRE=${P}moelora_n${N}_k${TK}_r${R}; EXTRA=,EXPERTS=$N,TOP_K=$TK,RANK=$R
    else
      PRE=${P}lora; EXTRA=
    fi
    if [ "$SEED" = 42 ]; then
      CK=finished_ckpt/7_$T/$K; EV=results/eval/stage_7_$T/runs/$K
    else
      CK=finished_ckpt/7_seed$SEED/$T/$K; EV=results/eval/stage_7_seed$SEED/runs/$T/$K
    fi
    for Q in $QUANTS; do
      if [ "$METHOD" = qat ]; then BASE=finished_ckpt/6_qat/qat_${Q}_$PROG/model; else BASE=$G/steps_04; fi
      [ -d "$BASE" ] || [ -n "$DEPEND" ] || { echo "missing base $BASE (or set DEPEND=<job ids> that create it)"; exit 1; }
      for D in $DTYPES; do
        RUN=${PRE}_${D}_${METHOD}_${Q}_${A}_steps04_a0.5
        J=$(sbatch --parsable ${DEPEND:+--dependency=afterok:$DEPEND} --time=$TIME --account=$ACCOUNT --job-name=s${SEED}_${P}${T}_${METHOD}_${D}_${Q}_${A} \
          --export=ALL,CONFIG=$CFG,QUANT=$Q,LORA_DTYPE=$D,EPOCHS=$EPOCHS,SEED=$SEED,TEACHER=$G/steps_08,OUTPUT_DIR=$CK/$A/$METHOD/$RUN/model,EVAL_DIR=$EV$EXTRA \
          savio/stage7_lora.sh $BASE)
        J=${J%%;*}
        IDS=$IDS:$J
        echo "submitted $J  $CK/$A/$METHOD/$RUN"
      done
    done
  done
done

if [ "$SEED" = 42 ]; then
  COLLECT="$PY eval/collect_lora.py; $PY eval/collect_moelora_full.py --method $METHOD"
  WHERE="results/eval/stage_7_lora/{split,shared}_$METHOD.json and results/eval/stage_7_moelora/{split,shared}$([ $METHOD = qat ] && echo _qat || true).json"
else
  COLLECT="$PY eval/collect_stage7_seed.py --seed $SEED --method $METHOD"
  WHERE="results/eval/stage_7_seed$SEED/{split,shared}_{lora,moelora}$([ $METHOD = qat ] && echo _qat || true).json"
fi
C=$(sbatch --parsable --dependency=afterany$IDS --job-name=collect_seed${SEED}_$METHOD --account=$ACCOUNT \
  --partition=savio3_gpu --qos=gtx2080_gpu3_normal \
  --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:10:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$COLLECT")
echo "collector ${C%%;*} waits for $(echo ${IDS#:} | tr ':' '\n' | wc -l | tr -d ' ') jobs"
echo "→ $WHERE  (tables in logs/collect_seed${SEED}_${METHOD}_${C%%;*}.out)"
