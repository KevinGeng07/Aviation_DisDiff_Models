#!/bin/bash
# ---------------------------------------------------------------------------
# SLURM job script: stage 7 — LoRA fine-tuning on a frozen, rounded base (QLoRA-style), then its eval
#   1. training/train_lora.py   rounds the base to $QUANT once, freezes it, trains LoRA in $LORA_DTYPE
#                               → finished_ckpt/7_lora/lora_<dtype>_<base>/model/best.pt
#   2. eval/precision_eval.py   scores the deployed model (its "fp32" row = rounded base + LoRA)
#                               → $EVAL_DIR/<run name>_<N>step.json (default results/eval/stage_7_lora_ptq/runs)
#
# Usage (on Savio, from the repo root):
#   B=finished_ckpt/6_qat/qat_int8_progressive_4_256_a0.5_e20/model
#   T=finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_08
#   for D in fp32 fp16; do
#     sbatch --job-name=lora_${D} --export=ALL,QUANT=int8,LORA_DTYPE=$D,TEACHER=$T savio/stage7_lora.sh $B
#   done
#   GRU3: add CONFIG=configs/LoRAs/gru3_1L_256_lora_r16.json
#   One LoRA shared by every FFN: CONFIG=configs/LoRAs/swi_dit_4L_256_shared_lora.json (rank/alpha in it)
#   fp32 / fp16 base: BASE = the progressive round (…/steps_04) with QUANT=none / QUANT=fp16
#   MoE-LoRA: EXPERTS=8,TOP_K=2,RANK=16 (alpha = 2·rank) and EVAL_DIR=results/eval/stage_7_moelora/runs
#   W8A16 / W4A16 base: HALF=1 (forward in fp16 while training) + EVAL_ARGS="--precisions fp32 fp16"
#   W8A8 / W4A4 base (activations quantized too): BASE_ACT_QUANT=1 (W4A8: QUANT=int4,BASE_ACT_PREC=int8); 16-bit sensitive layers: BASE_SCOPE=mixed
#   (match how the QAT base was trained); EVAL_ARGS="--precisions fp32 fp16" adds the all-16-bit row
# Resubmitting the same command resumes (training from last.pt; eval skips finished variants).
# ---------------------------------------------------------------------------
#SBATCH --job-name=stage7_lora
#SBATCH --account=ac_mixedav
#SBATCH --partition=savio3_gpu
#SBATCH --qos=gtx2080_gpu3_normal
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out      # %x = job name, %j = job id
#SBATCH --error=logs/%x_%j.err

mkdir -p logs

module load anaconda3
source activate adsb
PYTHON=$HOME/.conda/envs/adsb/bin/python

[ $# -eq 1 ] || { echo "Usage: sbatch --export=ALL,QUANT=int8,LORA_DTYPE=fp16,TEACHER=<…/steps_08> savio/stage7_lora.sh <base folder>"; exit 1; }
BASE=$1
[ -n "$TEACHER" ] || { echo "Set TEACHER (the 2N-step progressive round, e.g. …/model/steps_08)"; exit 1; }

NC_PATH=/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"

CONFIG=${CONFIG:-configs/LoRAs/swi_dit_4L_256_lora_r16.json}   # base arch + LoRA shape
QUANT=${QUANT:-int8}               # none (fp32) | fp16 | int8 | int4 | fp8 (match the QAT precision of BASE)
LORA_DTYPE=${LORA_DTYPE:-fp32}     # fp32 | fp16
GROUP_SIZE=${GROUP_SIZE:-64}       # int4 inputs per scale (match QAT)
TARGET=${TARGET:-two_step}         # two_step (TEACHER = 2N-step round) | match (TEACHER = fp32 N-step model)
EPOCHS=${EPOCHS:-10}
LR=${LR:-1e-4}
BATCH_SIZE=${BATCH_SIZE:-256}
SEED=${SEED:-42}
EVAL_DIR=${EVAL_DIR:-results/eval/stage_7_lora_ptq/runs}


$PYTHON -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" \
    || { echo "Environment check failed (see .err log)"; exit 1; }
ARGS=(--nc_path $NC_PATH --config "$CONFIG" --base "$BASE" --base_quant $QUANT --group_size $GROUP_SIZE
      --lora_dtype $LORA_DTYPE --target $TARGET --teacher "$TEACHER")
[ -n "$EXPERTS" ] && ARGS+=(--lora_experts $EXPERTS --lora_top_k ${TOP_K:-2})   # MoE-LoRA
[ -n "$RANK" ] && ARGS+=(--lora_rank $RANK)
[ -n "$BASE_SCOPE" ] && ARGS+=(--base_scope $BASE_SCOPE)
[ "${BASE_ACT_QUANT:-0}" = 1 ] && ARGS+=(--base_act_quant ${BASE_ACT_PREC:+--base_act_prec $BASE_ACT_PREC})
[ "${HALF:-0}" = 1 ] && ARGS+=(--half)     # W8A16 / W4A16: train with the forward in fp16 (score the fp16 row)
# output folder: lora[_shared][_r<rank>a<alpha>]_<dtype>_<base>[_<prec>base], named by train_lora.py
OUT=${OUTPUT_DIR:-$($PYTHON training/train_lora.py "${ARGS[@]}" --print_out_dir | tail -1)}
[ -n "$OUT" ] || { echo "Could not work out the output folder"; exit 1; }
echo "LoRA $LORA_DTYPE on $QUANT base $BASE | config $CONFIG | target $TARGET $TEACHER | epochs $EPOCHS | lr $LR → $OUT"

$PYTHON -u training/train_lora.py "${ARGS[@]}" --epochs $EPOCHS --lr $LR \
    --batch_size $BATCH_SIZE --seed $SEED --output_dir "$OUT" \
    --num_workers ${SLURM_CPUS_PER_TASK:-2} || { echo "LoRA training failed"; exit 1; }

echo "=== Eval of the LoRA model (fp32 row = ${QUANT} base + ${LORA_DTYPE} LoRA, as deployed) ==="
$PYTHON -u eval/precision_eval.py "$OUT" ${EVAL_ARGS:---precisions fp32} --no_latency \
    --out_dir "$EVAL_DIR" --nc_path $NC_PATH --num_workers ${SLURM_CPUS_PER_TASK:-2}
STATUS=$?
echo "Job finished at $(date) with exit code $STATUS"
exit $STATUS
