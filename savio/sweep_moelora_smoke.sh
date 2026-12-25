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
# CONFIGS="n:k:r ..." runs exactly those MoE configs instead of the EXPERTS x TOP_K x RANK grid;
# PLAIN_RANKS="16 32 ..." also trains plain (split) LoRA controls at those ranks, same settings:
#   TAG=moe_budget_e3 CONFIGS="4:1:8 4:2:8 8:2:4" PLAIN_RANKS="16 32 64" bash savio/sweep_moelora_smoke.sh
# Another base: BASE_KIND=qat_w4a16 uses finished_ckpt/6_qat/w4a16/qat_w4a16_<prog>/model (int4 weights, trained
# and scored with everything else in fp16: HALF=1, eval rows fp32 + fp16); DEPEND=afterok:<qat job> waits for it.
#   BASE_KIND=qat_w4a16 TAG=sweep_w4a16_e3 CONFIGS="..." PLAIN_RANKS="16 32 64 128" bash savio/sweep_moelora_smoke.sh
# ---------------------------------------------------------------------------
set -e

ARCH=${ARCH:-4_256}
QUANT=${QUANT:-int4}
LORA_DTYPE=${LORA_DTYPE:-fp16}
EPOCHS=${EPOCHS:-3}
TAG=${TAG:-smoke_e3}
TIME=${TIME:-01:30:00}
ACCOUNT=${ACCOUNT:-fc_mixedav}
BASE_KIND=${BASE_KIND:-ptq}        # ptq: stage 5 student rounded to $QUANT | qat_w4a16 / qat_w8a16: the W·A16 QAT model
DEPEND=${DEPEND:-}
EXPERTS_LIST=${EXPERTS_LIST:-"8 12 16"}
TOP_K_LIST=${TOP_K_LIST:-"2 4 6"}
RANK_LIST=${RANK_LIST:-"8 16 24"}
PLAIN_RANKS=${PLAIN_RANKS:-}
if [ -z "$CONFIGS" ]; then
  for N in $EXPERTS_LIST; do for K in $TOP_K_LIST; do for R in $RANK_LIST; do
    CONFIGS="$CONFIGS $N:$K:$R"
  done; done; done
fi

if [ "$ARCH" = gru3 ]; then
  G=finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20/model
  CONFIG=configs/LoRAs/gru3_1L_256_lora_r16.json
else
  G=finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model
  CONFIG=configs/LoRAs/swi_dit_4L_256_lora_r16.json
fi
case $BASE_KIND in
  ptq) BASE=$G/steps_04; METHOD=ptq; QTAG=$QUANT; HALF=${HALF:-0};;
  qat_w4a16|qat_w8a16)
    W=${BASE_KIND#qat_}; QUANT=$([ "$W" = w4a16 ] && echo int4 || echo int8); METHOD=qat; QTAG=$W; HALF=1
    BASE=finished_ckpt/6_qat/$W/qat_${W}_$(basename "$(dirname "$G")")/model;;
  *) echo "BASE_KIND: ptq | qat_w4a16 | qat_w8a16"; exit 1;;
esac
[ "$HALF" = 1 ] && export EVAL_ARGS="--precisions fp32 fp16"     # fp16 row = as deployed
[ -f "$BASE/best.pt" ] || [ -n "$DEPEND" ] || { echo "missing base $BASE/best.pt (or set DEPEND)"; exit 1; }
CKPT_DIR=finished_ckpt/7_moelora/$TAG
EVAL_DIR=results/eval/stage_7_moelora/$TAG/runs
OUT_DIR=results/eval/stage_7_moelora/$TAG

[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs

IDS=
submit() {   # submit <job name> <run folder name> <extra exports>
  local J
  J=$(sbatch --parsable --account=$ACCOUNT --time=$TIME --job-name=$1 ${DEPEND:+--dependency=$DEPEND} \
    --export=ALL,CONFIG=$CONFIG,QUANT=$QUANT,HALF=$HALF,LORA_DTYPE=$LORA_DTYPE,EPOCHS=$EPOCHS,TEACHER=$G/steps_08,OUTPUT_DIR=$CKPT_DIR/$ARCH/$METHOD/$2/model,EVAL_DIR=$EVAL_DIR,$3 \
    savio/stage7_lora.sh $BASE)
  J=${J%%;*}
  IDS=$IDS:$J
  echo "submitted $J  $2"
}
for C in $CONFIGS; do   # CONFIGS=" " (a blank) runs only the PLAIN_RANKS controls
  IFS=: read N K R <<< "$C"
  [ -n "$R" ] && [ "$K" -le "$N" ] || { echo "bad config $C (want n:k:r with k <= n)"; exit 1; }
  submit moe_${TAG}_n${N}k${K}r${R} moelora_n${N}_k${K}_r${R}_${LORA_DTYPE}_${METHOD}_${QTAG}_${ARCH}_steps04_a0.5 \
    EXPERTS=$N,TOP_K=$K,RANK=$R
done
for R in $PLAIN_RANKS; do
  submit lora_${TAG}_r${R} lora_r${R}_${LORA_DTYPE}_${METHOD}_${QTAG}_${ARCH}_steps04_a0.5 RANK=$R
done

C=$(sbatch --parsable --account=$ACCOUNT --dependency=afterany$IDS --job-name=collect_moe_$TAG \
  --partition=savio3_gpu --qos=gtx2080_gpu3_normal \
  --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:10:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$HOME/.conda/envs/adsb/bin/python eval/collect_moelora.py --ckpt_dir $CKPT_DIR --eval_dir $EVAL_DIR --out_dir $OUT_DIR")
echo "collector ${C%%;*} waits for jobs ${IDS#:}"
echo "→ $OUT_DIR/$ARCH.json  (table in logs/collect_moe_${TAG}_${C%%;*}.out)"
