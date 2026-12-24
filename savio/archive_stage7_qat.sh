#!/bin/bash
# ---------------------------------------------------------------------------
# Moves the stage 7 adapters trained on the int8 / int4 WEIGHT-ONLY QAT bases (superseded by the W8A8 /
# W4A8 bases, savio/stage7_wa.sh) into OLD_qat folders. PTQ-base runs stay where they are.
#   finished_ckpt/7_<lora|moelora>/<kind>/<arch>/qat/*_qat_int[48]_*     → …/<arch>/OLD_qat/
#   results/eval/stage_7_<lora|moelora>/runs/<kind>/*_qat_int[48]_*      → …/runs/<kind>/OLD_qat/
#   results/eval/stage_7_lora/{split,shared}_qat.json,
#   results/eval/stage_7_moelora/{split,shared}_qat.json                  → …/OLD_qat/
# Only names of the old scheme move, so the new runs (lora_fp16_w8a8_4_256, …) are never touched and it
# is safe to run again (e.g. on Savio after git pull, for files git doesn't track). Moves only, no deletes.
#   DRY=1 bash savio/archive_stage7_qat.sh      # list
#   bash savio/archive_stage7_qat.sh
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")/.." || exit 1
DRY=${DRY:-0}
n=0
mv_into() {   # src dst_dir
  [ -e "$1" ] || return 0
  if [ -e "$2/$(basename "$1")" ]; then echo "SKIP (already in $2): $1"; return 0; fi
  echo "$1  →  $2/"
  n=$((n + 1))
  [ "$DRY" = 1 ] || { mkdir -p "$2" && mv "$1" "$2/"; }
}
shopt -s nullglob
for T in lora moelora; do
  for K in split shared; do
    for A in 4_256 gru3; do
      for r in finished_ckpt/7_$T/$K/$A/qat/*_qat_int[48]_*; do mv_into "$r" "finished_ckpt/7_$T/$K/$A/OLD_qat"; done
      rmdir "finished_ckpt/7_$T/$K/$A/qat" 2>/dev/null || true
    done
    for f in results/eval/stage_7_$T/runs/$K/*_qat_int[48]_*; do mv_into "$f" "results/eval/stage_7_$T/runs/$K/OLD_qat"; done
    mv_into "results/eval/stage_7_$T/${K}_qat.json" "results/eval/stage_7_$T/OLD_qat"
  done
done
echo "$n item(s) $([ "$DRY" = 1 ] && echo "would move (dry run)" || echo moved)"
