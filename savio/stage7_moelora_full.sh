#!/bin/bash
# ---------------------------------------------------------------------------
# Full MoE-LoRA runs (PTQ base) on Savio: 16 training jobs, each followed by its own eval, then one
# collector job (afterany on all 16) that writes
#     results/eval/stage_7_moelora/split.json    split MoE-LoRA:  one MoE per FFN,       n:k:r = $SPLIT
#     results/eval/stage_7_moelora/shared.json   shared MoE-LoRA: ONE MoE for all FFNs,  n:k:r = $SHARED
# Grid: {4_256, gru3} x {int8, int4 PTQ base} x {fp32, fp16 adapter} x {split, shared}.
# The adapted FFNs are the same 4 SwiGLUs in both kinds (4_256: blocks.0-3.ff; gru3: ff, ff_1-3).
#
# Layout:
#   finished_ckpt/7_moelora/<kind>/<arch>/ptq/<run>/model
#       split   moelora_n8_k4_r16_<dtype>_ptq_<int8|int4>_<arch>_steps04_a0.5
#       shared  sharedmoelora_n12_k6_r16_<dtype>_ptq_<int8|int4>_<arch>_steps04_a0.5
#   results/eval/stage_7_moelora/runs/<kind>/<run>_4step.json
#
# Run from the repo root on a login node (it only submits jobs):
#   bash savio/stage7_moelora_full.sh
# Overrides, e.g.:  KINDS=shared ARCHS=gru3 EPOCHS=50 bash savio/stage7_moelora_full.sh
# Resubmitting the same command resumes every run (training from last.pt; finished evals are skipped).
# Re-collect any time (no GPU):  python eval/collect_moelora_full.py
# ---------------------------------------------------------------------------
set -e

ARCHS=${ARCHS:-"4_256 gru3"}
QUANTS=${QUANTS:-"int8 int4"}
DTYPES=${DTYPES:-"fp32 fp16"}
KINDS=${KINDS:-"split shared"}
SPLIT=${SPLIT:-8:4:16}           # experts:top_k:rank
SHARED=${SHARED:-12:6:16}
EPOCHS=${EPOCHS:-100}
TIME=${TIME:-36:00:00}           # ~10 min/epoch on a 2080 Ti → ~18 h for 100 epochs
ACCOUNT=${ACCOUNT:-ac_mixedav}
CKPT_ROOT=finished_ckpt/7_moelora
OUT_DIR=results/eval/stage_7_moelora

[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs

IDS=
for A in $ARCHS; do
  if [ "$A" = gru3 ]; then
    G=finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20/model
    CFG_SPLIT=configs/LoRAs/gru3_1L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/gru3_1L_256_shared_lora.json
  else
    G=finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model
    CFG_SPLIT=configs/LoRAs/swi_dit_4L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/swi_dit_4L_256_shared_lora.json
  fi
  for K in $KINDS; do
    if [ "$K" = shared ]; then CFG=$CFG_SHARED; NKR=$SHARED; PRE=sharedmoelora
    else CFG=$CFG_SPLIT; NKR=$SPLIT; PRE=moelora; fi
    IFS=: read N TK R <<< "$NKR"
    for Q in $QUANTS; do for D in $DTYPES; do
      RUN=${PRE}_n${N}_k${TK}_r${R}_${D}_ptq_${Q}_${A}_steps04_a0.5
      J=$(sbatch --parsable --time=$TIME --account=$ACCOUNT --job-name=${PRE}_${D}_${Q}_${A} \
        --export=ALL,CONFIG=$CFG,QUANT=$Q,LORA_DTYPE=$D,EPOCHS=$EPOCHS,TEACHER=$G/steps_08,EXPERTS=$N,TOP_K=$TK,RANK=$R,OUTPUT_DIR=$CKPT_ROOT/$K/$A/ptq/$RUN/model,EVAL_DIR=$OUT_DIR/runs/$K \
        savio/stage7_lora.sh $G/steps_04)
      J=${J%%;*}
      IDS=$IDS:$J
      echo "submitted $J  $K/$A/ptq/$RUN"
    done; done
  done
done

C=$(sbatch --parsable --dependency=afterany$IDS --job-name=collect_moelora_full --account=$ACCOUNT \
  --partition=savio3_gpu --qos=gtx2080_gpu3_normal \
  --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:10:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$HOME/.conda/envs/adsb/bin/python eval/collect_moelora_full.py")
echo "collector ${C%%;*} waits for jobs ${IDS#:}"
echo "→ $OUT_DIR/{split,shared}.json  (tables in logs/collect_moelora_full_${C%%;*}.out)"
