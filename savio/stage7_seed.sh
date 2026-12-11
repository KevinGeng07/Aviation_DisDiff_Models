#!/bin/bash
# ---------------------------------------------------------------------------
# Repeat the stage 7 adapter runs (PTQ base) with another training seed: 32 jobs =
#   {lora, moelora} x {split, shared} x {4_256, gru3} x {int8, int4 base} x {fp32, fp16 adapter}
#     lora    split  plain LoRA r16 per FFN                  (seed 42: finished_ckpt/7_lora/split)
#     lora    shared ONE LoRA r16 for all FFNs               (seed 42: finished_ckpt/7_lora/shared)
#     moelora split  MoE-LoRA n:k:r = $SPLIT per FFN         (seed 42: finished_ckpt/7_moelora/split)
#     moelora shared ONE MoE-LoRA n:k:r = $SHARED for all    (seed 42: finished_ckpt/7_moelora/shared)
# Same settings as seed 42 (10 epochs, lr 1e-4, two_step target); only --seed changes (adapter init,
# noise, batch order). The train/val/test split stays the base model's (split_seed 42), so test
# numbers compare directly. Each job trains, then evals; one collector job (afterany on all) writes
#   results/eval/stage_7_seed$SEED/{split,shared}_{lora,moelora}.json   (with seed 42 + mean per config)
#
# Layout:
#   finished_ckpt/7_seed$SEED/<lora|moelora>/<split|shared>/<arch>/ptq/<run>/model
#   results/eval/stage_7_seed$SEED/runs/<lora|moelora>/<split|shared>/<run>_4step.json
#
# Run from the repo root on a login node (it only submits jobs):
#   bash savio/stage7_seed.sh                 # seed 43, all 32
#   SEED=44 bash savio/stage7_seed.sh
#   TYPES=moelora KINDS=shared bash savio/stage7_seed.sh
# Resubmitting the same command resumes (training from last.pt; finished evals are skipped).
# Re-collect any time (no GPU):  python eval/collect_stage7_seed.py --seed $SEED
# ---------------------------------------------------------------------------
set -e

SEED=${SEED:-43}
TYPES=${TYPES:-"lora moelora"}
KINDS=${KINDS:-"split shared"}
ARCHS=${ARCHS:-"4_256 gru3"}
QUANTS=${QUANTS:-"int8 int4"}
DTYPES=${DTYPES:-"fp32 fp16"}
SPLIT=${SPLIT:-8:4:16}           # MoE experts:top_k:rank
SHARED=${SHARED:-12:6:16}
EPOCHS=${EPOCHS:-10}
TIME=${TIME:-04:00:00}           # ~10 min/epoch on a 2080 Ti → ~1.7 h for 10 epochs + eval
ACCOUNT=${ACCOUNT:-fc_mixedav}
CKPT_ROOT=finished_ckpt/7_seed$SEED
OUT_DIR=results/eval/stage_7_seed$SEED

[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs

IDS=
for A in $ARCHS; do
  if [ "$A" = gru3 ]; then
    G=finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20/model
    CFG_SPLIT=configs/LoRAs/gru3_1L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/gru3_1L_256_shared_lora.json
  else
    G=finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5/model
    CFG_SPLIT=configs/LoRAs/swi_dit_4L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/swi_dit_4L_256_shared_lora.json
  fi
  for T in $TYPES; do for K in $KINDS; do
    if [ "$K" = shared ]; then CFG=$CFG_SHARED; NKR=$SHARED; P=shared; else CFG=$CFG_SPLIT; NKR=$SPLIT; P=; fi
    if [ "$T" = moelora ]; then
      IFS=: read N TK R <<< "$NKR"
      PRE=${P}moelora_n${N}_k${TK}_r${R}; EXTRA=,EXPERTS=$N,TOP_K=$TK,RANK=$R
    else
      PRE=${P}lora; EXTRA=
    fi
    for Q in $QUANTS; do for D in $DTYPES; do
      RUN=${PRE}_${D}_ptq_${Q}_${A}_steps04_a0.5
      J=$(sbatch --parsable --time=$TIME --account=$ACCOUNT --job-name=s${SEED}_${P}${T}_${D}_${Q}_${A} \
        --export=ALL,CONFIG=$CFG,QUANT=$Q,LORA_DTYPE=$D,EPOCHS=$EPOCHS,SEED=$SEED,TEACHER=$G/steps_08,OUTPUT_DIR=$CKPT_ROOT/$T/$K/$A/ptq/$RUN/model,EVAL_DIR=$OUT_DIR/runs/$T/$K$EXTRA \
        savio/stage7_lora.sh $G/steps_04)
      J=${J%%;*}
      IDS=$IDS:$J
      echo "submitted $J  $T/$K/$A/ptq/$RUN"
    done; done
  done; done
done

C=$(sbatch --parsable --dependency=afterany$IDS --job-name=collect_seed$SEED --account=$ACCOUNT \
  --partition=savio3_gpu --qos=gtx2080_gpu3_normal \
  --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:10:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$HOME/.conda/envs/adsb/bin/python eval/collect_stage7_seed.py --seed $SEED")
echo "collector ${C%%;*} waits for $(echo ${IDS#:} | tr ':' '\n' | wc -l | tr -d ' ') jobs"
echo "→ $OUT_DIR/{split,shared}_{lora,moelora}.json  (tables in logs/collect_seed${SEED}_${C%%;*}.out)"
