#!/bin/bash
# ---------------------------------------------------------------------------
# Delete the old int8 / int4 runs (weight-only quantization with fp32 activations) and the adapters
# trained on them, now replaced by W8A16 / W4A16 (savio/stage6_qat.sh HALF=1, savio/stage7_a16.sh).
#
#   checkpoints  finished_ckpt/6_qat/OLD_intX/                       weight-only int8 / int4 QAT
#                finished_ckpt/7_{lora,moelora}/*/*/ptq/*_ptq_int[48]_*   adapters on int8 / int4 PTQ bases
#                finished_ckpt/7_{lora,moelora}/*/*/OLD_qat/          adapters on int8 / int4 QAT bases
#                finished_ckpt/7_moelora/{smoke_e3,moe_budget_e3,moe_nkr_e3,moe_e10,_smoke_eval}/  MoE config
#                                                                     sweep (int4 PTQ base; rerun on W4A16)
#                finished_ckpt/7_seed43/                              seed-43 adapters (int8 / int4 PTQ bases)
#   results      per-run evals of all of the above, the QAT int8 / int4 evals, and the summary JSONs that
#                hold ONLY these runs (stage_6 qat_4step.json, stage_7_lora {split,shared}_ptq.json and
#                OLD_qat/, stage_7_moelora {split,shared}.json and OLD_qat/, stage_7_seed43/, the sweep
#                folders, 4 k_curve per-model files), and the real-kernel int8 (W8A32) latency file
#   KEPT         summaries that also hold other runs (stage_6 ptq_4step.json, wa/progressive_*, wa/runs/
#                progressive_*, k_curve/summary.json, cka/, latency precision.*), the W8A8 / W4A8 runs,
#                6_qat/OLD_wXaY (W8A8 / W4A4 all-layer QAT), and the int4 latency file (that kernel is W4A16)
#
# Run on Savio from the repo root BEFORE submitting savio/stage7_a16.sh (its PTQ runs go in the same ptq/
# folders; only *_ptq_int[48]_* names are deleted, so they would survive, but keep the order simple):
#   bash savio/delete_old_intx.sh            # dry run: lists every path and its size
#   DO=1 bash savio/delete_old_intx.sh       # deletes, then stages the deletions in git
# Then: git commit -m "Remove old int8/int4 (fp32-activation) runs" && git push
# Everything committed before stays recoverable from git history (files never committed, e.g. the
# untracked .pt files of OLD_intX / OLD_qat, are gone for good).
# ---------------------------------------------------------------------------
set -e
shopt -s nullglob
[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
DO=${DO:-0}

F=finished_ckpt; E=results/eval
PATHS=(
  $F/6_qat/OLD_intX
  $F/7_lora/*/*/ptq/*_ptq_int[48]_*
  $F/7_lora/*/*/OLD_qat
  $F/7_moelora/*/*/ptq/*_ptq_int[48]_*
  $F/7_moelora/*/*/OLD_qat
  $F/7_moelora/smoke_e3 $F/7_moelora/moe_budget_e3 $F/7_moelora/moe_nkr_e3 $F/7_moelora/moe_e10 $F/7_moelora/_smoke_eval
  $F/7_seed43
  $E/stage_6_precision/qat_int8_*_4step.json $E/stage_6_precision/qat_int4_*_4step.json
  $E/stage_6_precision/qat_4step.json
  $E/stage_6_precision/wa/runs/qat_int8_*_4step.json $E/stage_6_precision/wa/runs/qat_int4_*_4step.json
  $E/stage_6_precision/runs/qat_int8_*_4step.json $E/stage_6_precision/runs/qat_int4_*_4step.json
  $E/stage_7_lora/runs/*/*_ptq_int[48]_*_4step.json
  $E/stage_7_lora/runs/*/OLD_qat
  $E/stage_7_lora/OLD_qat
  $E/stage_7_lora/split_ptq.json $E/stage_7_lora/shared_ptq.json
  $E/stage_7_moelora/runs/*/*_ptq_int[48]_*_4step.json
  $E/stage_7_moelora/runs/*/OLD_qat
  $E/stage_7_moelora/OLD_qat
  $E/stage_7_moelora/split.json $E/stage_7_moelora/shared.json
  $E/stage_7_moelora/smoke_e3 $E/stage_7_moelora/moe_budget_e3 $E/stage_7_moelora/moe_nkr_e3 $E/stage_7_moelora/moe_e10
  $E/stage_7_seed43
  $E/k_curve/*_int8ptq_lora.json $E/k_curve/*_int4qat_shmoe.json
  latency_evals/results/quant/latency/*_int8_b32.json latency_evals/results/quant/latency/*_int8_b32.npy
)

total=0
for p in "${PATHS[@]}"; do
  [ -e "$p" ] || continue
  kb=$(du -sk "$p" | cut -f1); total=$((total + kb))
  printf "%8.1f MB  %s\n" "$(echo "$kb / 1024" | bc -l)" "$p"
done
printf "total %.2f GB in %d paths\n" "$(echo "$total / 1048576" | bc -l)" "$(for p in "${PATHS[@]}"; do [ -e "$p" ] && echo; done | wc -l)"

if [ "$DO" != 1 ]; then
  echo "dry run: nothing deleted. DO=1 bash savio/delete_old_intx.sh to delete."
  exit 0
fi
for p in "${PATHS[@]}"; do
  [ -e "$p" ] || continue
  git rm -r -q --cached --ignore-unmatch --sparse -- "$p" 2>/dev/null || git rm -r -q --cached --ignore-unmatch -- "$p"
  rm -rf -- "$p"
done
echo "deleted; staged in git:"
git status --short | grep '^D' | wc -l
echo "next: git commit -m \"Remove old int8/int4 (fp32-activation) runs\" && git push"
