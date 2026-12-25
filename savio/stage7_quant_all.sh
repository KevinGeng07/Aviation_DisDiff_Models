#!/bin/bash
# ---------------------------------------------------------------------------
# Every stage 7 adapter (LoRA / MoE-LoRA, split / shared, fp32 / fp16) on every quantized base still
# missing results, then one collector job that waits for all of them:
#   savio/stage7_a16.sh   W8A16 / W4A16 bases, PTQ + QAT (64 runs)
#   savio/stage7_wa.sh    W8A8 / W4A8 bases, PTQ + QAT (64 runs; the 32 finished QAT runs are skipped,
#                         except MoE runs whose fp16 eval row crashed: those only re-run the eval)
#   collector             python eval/collect_stage7_quant.py → results/eval/stage_7_quant/
#                         (summary.md, summary.json, runs.csv)
# Run from the repo root on a login node. Settings of the two grids pass through (ARCHS, DTYPES, COMBOS,
# EPOCHS, TIME, SPLIT, SHARED, ...; METHODS / BASES are per grid, so set them only with one grid):
#   DRY=1 bash savio/stage7_quant_all.sh       # list what would be submitted
#   bash savio/stage7_quant_all.sh
# ---------------------------------------------------------------------------
set -e
[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
ACCOUNT=${ACCOUNT:-fc_mixedav}
GRIDS=${GRIDS:-"stage7_a16 stage7_wa"}
mkdir -p logs

IDS=
for g in $GRIDS; do
  echo "=== $g"
  out=$(bash savio/$g.sh) || { echo "$out"; echo "$g failed"; exit 1; }
  echo "$out"
  for j in $(echo "$out" | awk '/^[0-9]+ /{print $1}'); do IDS=$IDS:$j; done
done

[ "${DRY:-0}" = 1 ] && { echo "(dry run: no collector)"; exit 0; }
DEP=${IDS:+--dependency=afterany$IDS}
C=$(sbatch --parsable --account=$ACCOUNT $DEP --job-name=collect_stage7_quant \
  --partition=savio3_gpu --qos=gtx2080_gpu3_normal --gres=gpu:GTX2080TI:1 --cpus-per-task=1 --time=00:10:00 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap="$HOME/.conda/envs/adsb/bin/python eval/collect_stage7_quant.py")
echo "collector ${C%%;*} waits for $(echo "${IDS#:}" | tr ':' '\n' | grep -c . || true) job(s) → results/eval/stage_7_quant/"
