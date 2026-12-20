#!/bin/bash
# ---------------------------------------------------------------------------
# Remove everything built on the OLD 4_256 progressive run (progressive_4_256_a0.5, 10 epochs per
# round), so stages 6-7 can be rerun on progressive_4_256_a0.5_e20 (savio/rerun_4_256_e20.sh).
# GRU3 is untouched (its chain is already e20). Combined result files that hold both models
# (stage_6_precision/{ptq,qat}_4step.json, stage_7_*/{split,shared}*.json, k_curve/summary.json,
# stage_7_seed43/*.json) are NOT deleted: the rerun's collectors rewrite them.
#
#   bash savio/cleanup_4_256_old.sh                  # dry run: list what would go
#   bash savio/cleanup_4_256_old.sh --yes            # delete (git rm for tracked files + rm -rf leftovers)
#   bash savio/cleanup_4_256_old.sh --yes --exploratory   # also the 3-epoch MoE-LoRA search sweeps
# Run it on your Mac (then commit) AND on Savio after `git pull` (clears untracked leftovers there,
# e.g. ignored files, which would otherwise make the rerun "resume" from old checkpoints).
# ---------------------------------------------------------------------------
set -e
[ -f savio/stage7_seed.sh ] || { echo "Run from the repo root"; exit 1; }
YES=0; EXPL=0
for a in "$@"; do case $a in --yes) YES=1;; --exploratory) EXPL=1;; *) echo "unknown option $a"; exit 1;; esac; done

PATHS=(
  # stage 5: the old progressive chain itself
  finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5
  # stage 6: PTQ eval + QAT
  results/eval/stage_6_precision/runs/progressive_4_256_a0.5_4step.json
  finished_ckpt/6_qat/qat_int8_progressive_4_256_a0.5
  finished_ckpt/6_qat/qat_int4_progressive_4_256_a0.5
  results/eval/stage_6_precision/runs/qat_int8_progressive_4_256_a0.5_4step.json
  results/eval/stage_6_precision/runs/qat_int4_progressive_4_256_a0.5_4step.json
  # stage 7, seed 42: LoRA + MoE-LoRA, split + shared, PTQ + QAT
  finished_ckpt/7_lora/split/4_256  finished_ckpt/7_lora/shared/4_256
  finished_ckpt/7_moelora/split/4_256  finished_ckpt/7_moelora/shared/4_256
  # stage 7, seed 43 (PTQ)
  finished_ckpt/7_seed43/lora/split/4_256  finished_ckpt/7_seed43/lora/shared/4_256
  finished_ckpt/7_seed43/moelora/split/4_256  finished_ckpt/7_seed43/moelora/shared/4_256
  # k-curve entries built on stage 7 4_256 models
  results/eval/k_curve/4_256_int8ptq_lora.json  results/eval/k_curve/4_256_int8ptq_lora.npz
  results/eval/k_curve/4_256_int4qat_shmoe.json results/eval/k_curve/4_256_int4qat_shmoe.npz
)
# per-run stage 7 eval JSONs (4_256 only)
for f in results/eval/stage_7_lora/runs/*/*4_256* results/eval/stage_7_moelora/runs/*/*4_256* \
         results/eval/stage_7_seed43/runs/*/*/*4_256*; do PATHS+=("$f"); done
while IFS= read -r f; do PATHS+=("$f"); done < <(git ls-files 'results/eval/stage_7_lora/runs/*4_256*' \
  'results/eval/stage_7_moelora/runs/*4_256*' 'results/eval/stage_7_seed43/runs/*4_256*')

if [ $EXPL = 1 ]; then
  PATHS+=(finished_ckpt/7_moelora/smoke_e3/4_256 finished_ckpt/7_moelora/moe_nkr_e3/4_256
          finished_ckpt/7_moelora/moe_budget_e3/4_256 finished_ckpt/7_moelora/moe_e10/4_256
          results/eval/stage_7_moelora/smoke_e3 results/eval/stage_7_moelora/moe_e10
          results/eval/stage_7_moelora/benchmark_lora results/eval/stage_7_moelora/moe_nkr_e3/4_256.json)
  while IFS= read -r f; do PATHS+=("$f"); done < <(git ls-files 'results/eval/stage_7_moelora/moe_nkr_e3/runs/*4_256*')
fi

# keep only paths that exist on disk or in git (sparse checkouts keep .pt files out of the working tree)
KEEP=()
while IFS= read -r p; do
  [ -z "$p" ] && continue
  [[ "$p" == *"*"* ]] && continue
  if [ -e "$p" ] || [ -n "$(git ls-files -- "$p" | head -1)" ]; then KEEP+=("$p"); fi
done < <(printf '%s\n' "${PATHS[@]}" | sort -u)
[ ${#KEEP[@]} -gt 0 ] || { echo "Nothing to remove."; exit 0; }
NT=$(git ls-files -- "${KEEP[@]}" | wc -l | tr -d ' ')
printf '%s\n' "${KEEP[@]}"
echo "→ ${#KEEP[@]} paths, $NT tracked files"
if [ $YES = 0 ]; then echo "Dry run. Add --yes to delete."; exit 0; fi
git rm -r -q --sparse --ignore-unmatch -- "${KEEP[@]}" 2>/dev/null || git rm -r -q --ignore-unmatch -- "${KEEP[@]}"
rm -rf -- "${KEEP[@]}"
echo "Removed. Tracked deletions are staged; commit them yourself."
