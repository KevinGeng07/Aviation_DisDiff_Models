#!/bin/bash
# ---------------------------------------------------------------------------
# K-curve on Savio: accuracy (every metric + 95% bootstrap CIs) at K = 1, 5, 10, 20, 50
# sampled futures, for 7 models (eval/k_curve.py): one GPU job per model, then one collector job
# (afterany on all) that writes results/eval/k_curve/summary.json with paired differences vs. the 7M.
#     dit_cfm_7M  4_256_full  gru3_full                         (20 steps)
#     4_256_int8ptq_lora  4_256_int4qat_shmoe  gru3_int8ptq_lora  gru3_int4qat_shmoe   (4 steps)
#
# Run from the repo root on a login node (it only submits jobs):
#   bash savio/k_curve.sh
#   MODELS="gru3_full dit_cfm_7M" bash savio/k_curve.sh          # a subset
#   KS="1 5 10 20 50 100" bash savio/k_curve.sh                    # other K (new out dir: OUT_DIR=…)
#   LATENCY=1 bash savio/k_curve.sh                                # also time each K (keeps the metrics)
# Resubmitting the same command resumes (finished accuracy / latency parts are skipped).
# Re-collect any time (no GPU):  python eval/k_curve.py --collect
# ---------------------------------------------------------------------------
set -e

MODELS=${MODELS:-"dit_cfm_7M 4_256_full gru3_full 4_256_int8ptq_lora 4_256_int4qat_shmoe gru3_int8ptq_lora gru3_int4qat_shmoe"}
KS=${KS:-"1 5 10 20 50"}
ACCOUNT=${ACCOUNT:-fc_mixedav}
OUT_DIR=${OUT_DIR:-results/eval/k_curve}
LATENCY=${LATENCY:-0}           # 1: also latency per K
TIME_20=${TIME_20:-08:00:00}    # 20-step models: K=50 accuracy ≈ 3 h on a 2080 Ti (7M)
TIME_4=${TIME_4:-03:00:00}      # 4-step models
NC_PATH=/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc
PY=$HOME/.conda/envs/adsb/bin/python

[ -f eval/k_curve.py ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs
LAT=$([ "$LATENCY" = 1 ] || echo --no_latency)
SB="--partition=savio3_gpu --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --nodes=1 --ntasks=1 --cpus-per-task=2"

IDS=
for M in $MODELS; do
  case $M in *_full|dit_cfm_*) T=$TIME_20;; *) T=$TIME_4;; esac
  J=$(sbatch --parsable --account=$ACCOUNT $SB --time=$T --job-name=kcurve_$M \
    --output=logs/%x_%j.out --error=logs/%x_%j.err \
    --wrap="$PY -u eval/k_curve.py --models $M --ks $KS --nc_path $NC_PATH --num_workers 2 --out_dir $OUT_DIR $LAT")
  J=${J%%;*}
  IDS=$IDS:$J
  echo "submitted $J  $M ($T)"
done

C=$(sbatch --parsable --dependency=afterany$IDS --account=$ACCOUNT --job-name=kcurve_collect \
  --partition=savio3_gpu --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:30:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$PY -u eval/k_curve.py --collect --out_dir $OUT_DIR")
echo "collector ${C%%;*} waits for $(echo ${IDS#:} | tr ':' '\n' | wc -l | tr -d ' ') jobs"
echo "→ $OUT_DIR/<model>.{json,npz} and $OUT_DIR/summary.json  (tables in logs/kcurve_collect_${C%%;*}.out)"
