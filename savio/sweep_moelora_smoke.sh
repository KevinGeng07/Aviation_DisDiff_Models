#!/bin/bash
# ---------------------------------------------------------------------------
# MoE-LoRA smoke sweep on Savio: 27 configs (experts 8/12/16 x top-k 2/4/6 x rank 8/16/24),
# 4_256 model, int4 PTQ base, fp16 MoE-LoRA, 3 epochs each; then one collector job that waits
# for all 27 (afterany) and writes results/eval/stage_7_moelora/smoke_e3/4_256.json.
#
# Run from the repo root on a login node (it only submits jobs):
#   bash savio/sweep_moelora_smoke.sh
# Override any setting on the command line, e.g.:
#   QUANT=int8 LORA_DTYPE=fp32 EPOCHS=5 TAG=smoke_int8_e5 bash savio/sweep_moelora_smoke.sh
# ---------------------------------------------------------------------------
set -e

ARCH=${ARCH:-4_256}
QUANT=${QUANT:-int4}
LORA_DTYPE=${LORA_DTYPE:-fp16}
EPOCHS=${EPOCHS:-3}
TAG=${TAG:-smoke_e3}
TIME=${TIME:-01:30:00}
EXPERTS_LIST=${EXPERTS_LIST:-"8 12 16"}
TOP_K_LIST=${TOP_K_LIST:-"2 4 6"}
RANK_LIST=${RANK_LIST:-"8 16 24"}

if [ "$ARCH" = gru3 ]; then
  G=finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20/model
  CONFIG=configs/LoRAs/gru3_1L_256_lora_r16.json
else
  G=finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5/model
  CONFIG=configs/LoRAs/swi_dit_4L_256_lora_r16.json
fi
CKPT_DIR=finished_ckpt/7_moelora/$TAG
EVAL_DIR=results/eval/stage_7_moelora/$TAG/runs
OUT_DIR=results/eval/stage_7_moelora/$TAG

[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs

IDS=
for N in $EXPERTS_LIST; do
  for K in $TOP_K_LIST; do
    for R in $RANK_LIST; do
      RUN=moelora_n${N}_k${K}_r${R}_${LORA_DTYPE}_ptq_${QUANT}_${ARCH}_steps04_a0.5
      J=$(sbatch --parsable --time=$TIME --job-name=moe_${TAG}_n${N}k${K}r${R} \
        --export=ALL,CONFIG=$CONFIG,QUANT=$QUANT,LORA_DTYPE=$LORA_DTYPE,EXPERTS=$N,TOP_K=$K,RANK=$R,EPOCHS=$EPOCHS,TEACHER=$G/steps_08,OUTPUT_DIR=$CKPT_DIR/$ARCH/ptq/$RUN/model,EVAL_DIR=$EVAL_DIR \
        savio/stage7_lora.sh $G/steps_04)
      J=${J%%;*}
      IDS=$IDS:$J
      echo "submitted $J  $RUN"
    done
  done
done

C=$(sbatch --parsable --dependency=afterany$IDS --job-name=collect_moe_$TAG \
  --account=ac_mixedav --partition=savio3_gpu --qos=gtx2080_gpu3_normal \
  --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:10:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$HOME/.conda/envs/adsb/bin/python eval/collect_moelora.py --ckpt_dir $CKPT_DIR --eval_dir $EVAL_DIR --out_dir $OUT_DIR")
echo "collector ${C%%;*} waits for jobs ${IDS#:}"
echo "→ $OUT_DIR/$ARCH.json  (table in logs/collect_moe_${TAG}_${C%%;*}.out)"
