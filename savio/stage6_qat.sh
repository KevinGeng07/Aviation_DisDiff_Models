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
ACT_QUANT=${ACT_QUANT:-0}          # 1: W8A8 (int8) / W4A4 (int4), activations fake-quantized too

LABEL=$(basename "$(dirname "$BASE")")                       # …/<run>/model/steps_04 → model
[ "$LABEL" = model ] && LABEL=$(basename "$(dirname "$(dirname "$BASE")")") || LABEL=$(basename "$BASE")
LABEL=${LABEL#distill_}
TAG=$([ "$SCOPE" = mixed ] && echo _mixed)
if [ "$ACT_QUANT" = 1 ]; then
    case $PREC in int8) WA=w8a8;; int4) WA=w4a4;; fp8) WA=w8a8fp8;; esac
    OUT=${OUTPUT_DIR:-$REPO/finished_ckpt/6_qat/$WA/qat_${WA}${TAG}_${LABEL}/model}
    EVAL_DIR=${EVAL_DIR:-results/eval/stage_6_precision/wa}
    AQ=--act_quant
else
    OUT=${OUTPUT_DIR:-$REPO/finished_ckpt/6_qat/qat_${PREC}${TAG}_${LABEL}/model}
    EVAL_DIR=${EVAL_DIR:-results/eval/stage_6_precision}
    AQ=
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
$PYTHON -u eval/precision_eval.py "$OUT" --precisions fp32 $PREC --scope $SCOPE --group_size $GROUP_SIZE $AQ \
    --out_dir "$EVAL_DIR" --no_latency --nc_path $NC_PATH --num_workers ${SLURM_CPUS_PER_TASK:-2}
STATUS=$?
echo "Job finished at $(date) with exit code $STATUS"
exit $STATUS
