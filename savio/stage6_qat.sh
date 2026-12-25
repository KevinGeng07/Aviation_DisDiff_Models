#!/bin/bash
# ---------------------------------------------------------------------------
# SLURM job script: stage 6b — quantization-aware training (QAT) of a finished model, then its eval, 1 GPU
#   1. training/train_qat.py    fine-tunes the model with int8 / int4 fake-quantized weights (STE)
#                               → finished_ckpt/6_qat/qat_<prec>[_mixed]_<base>/model/best.pt
#   2. eval/precision_eval.py   scores it at fp32 (latent weights) and <prec> (what you'd deploy)
#                               → results/eval/stage_6_precision/qat_<prec>[_mixed]_<base>_<N>step.json
# Compare the <prec> row with the PTQ <prec> row of the original model's JSON (same folder).
#
# Usage (on Savio, from the repo root — the job runs in the folder you submit from):
#   B=finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_04
#   for P in int8 int4; do sbatch --job-name=qat_$P --export=ALL,PREC=$P savio/stage6_qat.sh $B; done
#   sbatch --export=ALL,PREC=int4,GROUP_SIZE=32,EPOCHS=20 savio/stage6_qat.sh $B
#   sbatch --export=ALL,PREC=int4,TARGET=two_step,TEACHER=${B%/*}/steps_08 savio/stage6_qat.sh $B
#   W8A8 / W4A4 (activations quantized too; own folders, the weight-only runs are left untouched):
#   for P in int8 int4; do sbatch --job-name=qat_wa_$P --export=ALL,PREC=$P,ACT_QUANT=1 savio/stage6_qat.sh $B; done
#     → finished_ckpt/6_qat/<w8a8|w4a4>/qat_<w8a8|w4a4>_<base>/model, eval → results/eval/stage_6_precision/wa/
#   W8A16 / W4A16 (weight-only quantization, trained AND scored with everything else in fp16):
#   for P in int8 int4; do sbatch --job-name=qat_a16_$P --export=ALL,PREC=$P,HALF=1 savio/stage6_qat.sh $B; done
#     → finished_ckpt/6_qat/<w8a16|w4a16>/qat_<w8a16|w4a16>_<base>/model, eval rows fp32 / fp16 / <prec>_fp16
#       → results/eval/stage_6_precision/a16/
#   W4A8: PREC=int4,ACT_PREC=int8,ACT_QUANT=1 → finished_ckpt/6_qat/w4a8/qat_w4a8[_mixed]_<base>/model
#   + SCOPE=mixed: adaLN / time MLPs / input / output layers stay unquantized (…/qat_<w8a8|w4a4>_mixed_<base>/);
#     EVAL_ARGS=--half adds the rows with those layers (and everything else unquantized) in fp16
# Resubmitting the same command resumes (training from last.pt; eval skips finished variants).
# ---------------------------------------------------------------------------
#SBATCH --job-name=stage6_qat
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

[ $# -eq 1 ] || { echo "Usage: sbatch --export=ALL,PREC=int8 savio/stage6_qat.sh <model folder>"; exit 1; }
BASE=$1

NC_PATH=/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"

PREC=${PREC:-int8}                 # int8 | int4 | fp8
SCOPE=${SCOPE:-all}                # all | mixed (keep conditioning/input/output layers fp32)
GROUP_SIZE=${GROUP_SIZE:-64}       # int4 inputs per scale
TARGET=${TARGET:-self}             # self (match fp32 model) | two_step (needs TEACHER)
TEACHER=${TEACHER:-}
EPOCHS=${EPOCHS:-10}
LR=${LR:-2e-5}
BATCH_SIZE=${BATCH_SIZE:-256}
SEED=${SEED:-42}
ACT_QUANT=${ACT_QUANT:-0}          # 1: activations fake-quantized too (W8A8 for int8, W4A4 for int4)
ACT_PREC=${ACT_PREC:-$PREC}        #   their precision: int8 / int4 (PREC=int4,ACT_PREC=int8 → W4A8)
HALF=${HALF:-0}                    # 1 (without ACT_QUANT): W8A16 / W4A16, forward in fp16 in training and eval

LABEL=$(basename "$(dirname "$BASE")")                       # …/<run>/model/steps_04 → model
[ "$LABEL" = model ] && LABEL=$(basename "$(dirname "$(dirname "$BASE")")") || LABEL=$(basename "$BASE")
LABEL=${LABEL#distill_}
TAG=$([ "$SCOPE" = mixed ] && echo _mixed)
if [ "$ACT_QUANT" = 1 ]; then
    bits() { case $1 in int4) echo 4;; *) echo 8;; esac; }
    WA=w$(bits $PREC)a$(bits $ACT_PREC); [[ "$PREC $ACT_PREC" == *fp8* ]] && WA=${WA}fp8
    OUT=${OUTPUT_DIR:-$REPO/finished_ckpt/6_qat/$WA/qat_${WA}${TAG}_${LABEL}/model}
    EVAL_DIR=${EVAL_DIR:-results/eval/stage_6_precision/wa}
    AQ="--act_quant --act_prec $ACT_PREC"
    AQ_EVAL="--act_quant --act_precs $ACT_PREC"
elif [ "$HALF" = 1 ]; then
    bits() { case $1 in int4) echo 4;; *) echo 8;; esac; }
    WA=w$(bits $PREC)a16; [ "$PREC" = fp8 ] && WA=${WA}fp8
    OUT=${OUTPUT_DIR:-$REPO/finished_ckpt/6_qat/$WA/qat_${WA}${TAG}_${LABEL}/model}
    EVAL_DIR=${EVAL_DIR:-results/eval/stage_6_precision/a16}
    AQ="--half"
    AQ_EVAL="--half_only"
    EVAL_PRECS="fp32 fp16 $PREC"
else
    OUT=${OUTPUT_DIR:-$REPO/finished_ckpt/6_qat/qat_${PREC}${TAG}_${LABEL}/model}
    EVAL_DIR=${EVAL_DIR:-results/eval/stage_6_precision}
    AQ=
    AQ_EVAL=
fi

$PYTHON -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" \
    || { echo "Environment check failed (see .err log)"; exit 1; }
echo "QAT $PREC ${AQ:++ activations} (scope $SCOPE, group $GROUP_SIZE) | base $BASE | target $TARGET ${TEACHER} | epochs $EPOCHS | lr $LR → $OUT"

$PYTHON -u training/train_qat.py \
    --nc_path $NC_PATH --base "$BASE" --prec $PREC --scope $SCOPE --group_size $GROUP_SIZE \
    --target $TARGET ${TEACHER:+--teacher "$TEACHER"} --epochs $EPOCHS --lr $LR $AQ \
    --batch_size $BATCH_SIZE --seed $SEED --output_dir "$OUT" \
    --num_workers ${SLURM_CPUS_PER_TASK:-2} || { echo "QAT failed"; exit 1; }

echo "=== Eval of the QAT model ==="
$PYTHON -u eval/precision_eval.py "$OUT" --precisions ${EVAL_PRECS:-fp32 $PREC} --scope $SCOPE --group_size $GROUP_SIZE $AQ_EVAL $EVAL_ARGS \
    --out_dir "$EVAL_DIR" --no_latency --nc_path $NC_PATH --num_workers ${SLURM_CPUS_PER_TASK:-2}
STATUS=$?
echo "Job finished at $(date) with exit code $STATUS"
exit $STATUS
