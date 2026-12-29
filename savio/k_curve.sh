#!/bin/bash
# ---------------------------------------------------------------------------
# K-curve on Savio: accuracy (every metric + 95% bootstrap CIs) at K = 1, 5, 10, 20, 50
# sampled futures, for 7 models (eval/k_curve.py), split seed 42 and noise seed 0 (as the other evals): one GPU job per model,
# then one collector job (afterany on all) that writes $OUT_DIR/summary.json with paired differences vs. the 7M.
#     dit_cfm_7M (Flow Small)  4_256_full  gru3_full     scored fp32         (20 steps)
#     4_256_w4a16  4_256_w8a8  gru3_w4a16  gru3_w8a8         scored fp16         (4 steps)
# K = 20 uses the same futures as evaluate.py / precision_eval.py. Latency: all fp16 except Flow Small (fp32).
#
# Run from the repo root on a login node (it only submits jobs):
#   bash savio/k_curve.sh
#   MODELS="gru3_full dit_cfm_7M" bash savio/k_curve.sh          # a subset
#   KS="1 5 10 20 50 100" bash savio/k_curve.sh                    # other K (new out dir: OUT_DIR=…)
#   LATENCY=1 bash savio/k_curve.sh           # also: ONE A40 job timing every model at each K, one after another
#   LATENCY=only bash savio/k_curve.sh        # just that job + the collector (LAT_B=1 windows, LAT_CALLS=1000 calls)
# Resubmitting the same command resumes (finished accuracy / latency parts are skipped).
# Re-collect any time (no GPU):  python eval/k_curve.py --collect
# ---------------------------------------------------------------------------
set -e

MODELS=${MODELS:-"dit_cfm_7M 4_256_full 4_256_w4a16 4_256_w8a8 gru3_full gru3_w4a16 gru3_w8a8"}
KS=${KS:-"1 5 10 20 50"}
ACCOUNT=${ACCOUNT:-fc_mixedav}
OUT_DIR=${OUT_DIR:-results/eval/k_curve_s42}
LATENCY=${LATENCY:-0}           # 1: also latency per K; only: latency without the accuracy jobs
LAT_B=${LAT_B:-1}               # windows per timed call (1 = one aircraft, as latency_evals/)
LAT_CALLS=${LAT_CALLS:-1000}
TIME_20=${TIME_20:-08:00:00}    # 20-step models: K=50 accuracy ≈ 3 h on a 2080 Ti (7M)
TIME_4=${TIME_4:-03:00:00}      # 4-step models
NC_PATH=/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc
PY=$HOME/.conda/envs/adsb/bin/python

[ -f eval/k_curve.py ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs
SB="--partition=savio3_gpu --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --nodes=1 --ntasks=1 --cpus-per-task=2"

IDS=
[ "$LATENCY" = only ] || for M in $MODELS; do
  case $M in *_full|dit_cfm_*) T=$TIME_20;; *) T=$TIME_4;; esac
  J=$(sbatch --parsable --account=$ACCOUNT $SB --time=$T --job-name=kcurve_$M \
    --output=logs/%x_%j.out --error=logs/%x_%j.err \
    --wrap="$PY -u eval/k_curve.py --models $M --ks $KS --nc_path $NC_PATH --num_workers 2 --out_dir $OUT_DIR --no_latency")
  J=${J%%;*}
  IDS=$IDS:$J
  echo "submitted $J  $M ($T)"
done

if [ "$LATENCY" != 0 ]; then          # one job: every model on the same GPU
  J=$(sbatch --parsable --account=$ACCOUNT --partition=savio3_gpu --qos=a40_gpu3_normal --gres=gpu:A40:1 \
    --nodes=1 --ntasks=1 --cpus-per-task=8 --time=${TIME_LAT:-04:00:00} --job-name=kcurve_latency \
    --output=logs/%x_%j.out --error=logs/%x_%j.err \
    --wrap="$PY -u eval/k_curve.py --models $MODELS --ks $KS --nc_path $NC_PATH --out_dir $OUT_DIR --latency_only --lat_batch_size $LAT_B --lat_n_calls $LAT_CALLS")
  J=${J%%;*}
  IDS=$IDS:$J
  echo "submitted $J  latency (A40, batch $LAT_B, $LAT_CALLS calls per K)"
fi

C=$(sbatch --parsable --dependency=afterany$IDS --account=$ACCOUNT --job-name=kcurve_collect \
  --partition=savio3_gpu --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --cpus-per-task=2 --time=00:30:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$PY -u eval/k_curve.py --collect --out_dir $OUT_DIR")
echo "collector ${C%%;*} waits for $(echo ${IDS#:} | tr ':' '\n' | wc -l | tr -d ' ') jobs"
echo "→ $OUT_DIR/<model>.{json,npz} and $OUT_DIR/summary.json  (tables in logs/kcurve_collect_${C%%;*}.out)"
