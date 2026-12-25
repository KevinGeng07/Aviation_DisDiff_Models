#!/bin/bash
# ---------------------------------------------------------------------------
# Stage 7 adapters on W8A16 / W4A16 bases (int8 / int4 weights, everything else fp16), seed 42:
#   COMBOS x ARCHS x BASES x METHODS x DTYPES jobs (default 4 x 2 x 2 x 2 x 2 = 64)
#     lora:split      plain LoRA r16, one per FFN
#     lora:shared     ONE LoRA r16 for all FFNs
#     moelora:split   MoE-LoRA n:k:r = $SPLIT, one per FFN
#     moelora:shared  ONE MoE-LoRA n:k:r = $SHARED for all FFNs
#   METHODS  ptq: base = the stage 5 4-step student, rounded to int8 / int4 at load
#            qat: base = finished_ckpt/6_qat/<w8a16|w4a16>/qat_<w8a16|w4a16>_<prog>/model (savio/stage6_qat.sh HALF=1)
# Same settings as the earlier stage 7 runs (10 epochs, lr 1e-4, two_step target = progressive steps_08,
# fp32 and fp16 adapters), but trained with the forward in fp16 (HALF=1 → train_lora.py --half). The eval
# writes rows fp32 and fp16; the fp16 row is the W8A16 / W4A16 model as deployed.
#
# Layout:
#   finished_ckpt/7_<lora|moelora>/<split|shared>/<arch>/<ptq|qat>/<run>/model
#   results/eval/stage_7_<lora|moelora>/runs/<split|shared>/<run>_4step.json
#   run = lora_<dtype>_<w8a16|w4a16>_<ptq|qat>_<arch>            e.g. lora_fp16_w8a16_qat_4_256
#         shlora_…  |  moe_n8k4r16_…  |  shmoe_n12k6r16_…
# Collect: python eval/collect_stage7_a16.py → results/eval/stage_7_a16/summary.{json,md}
#
# Run from the repo root on a login node (it only submits jobs; finished or queued runs are skipped,
# stopped ones resume from last.pt):
#   DRY=1 bash savio/stage7_a16.sh                         # list what would be submitted
#   bash savio/stage7_a16.sh                               # everything (QAT bases must exist)
#   DEPEND=afterok:123:124 bash savio/stage7_a16.sh        # wait for the QAT jobs that make the bases
#   METHODS=ptq BASES=w4a16 ARCHS=gru3 bash savio/stage7_a16.sh
# ---------------------------------------------------------------------------
set -e

COMBOS=${COMBOS:-"lora:split lora:shared moelora:split moelora:shared"}
ARCHS=${ARCHS:-"4_256 gru3"}
BASES=${BASES:-"w8a16 w4a16"}
METHODS=${METHODS:-"ptq qat"}
DTYPES=${DTYPES:-"fp32 fp16"}
SPLIT=${SPLIT:-8:4:16}           # MoE experts:top_k:rank
SHARED=${SHARED:-12:6:16}
EPOCHS=${EPOCHS:-10}
TIME=${TIME:-12:00:00}
ACCOUNT=${ACCOUNT:-fc_mixedav}
DEPEND=${DEPEND:-}               # e.g. afterok:<qat job ids>; the QAT bases may then not exist yet
DRY=${DRY:-0}

[ -f savio/stage7_lora.sh ] || { echo "Run from the repo root"; exit 1; }
mkdir -p logs
export EVAL_ARGS="--precisions fp32 fp16"     # read by stage7_lora.sh (--export=ALL)

# a run counts as done only when its eval has both rows (the MoE fp16 row used to crash: re-eval those)
has_rows() { python3 -c "import json,sys; r=json.load(open(sys.argv[1]))['results']; sys.exit(0 if all('accuracy' in r.get(v, {}) for v in ('fp32', 'fp16')) else 1)" "$1" 2>/dev/null; }
n=0
for A in $ARCHS; do
  if [ "$A" = gru3 ]; then
    PROG=progressive_gru3_1L_256_a0.5_e20
    CFG_SPLIT=configs/LoRAs/gru3_1L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/gru3_1L_256_shared_lora.json
  else
    PROG=progressive_4_256_a0.5_e20
    CFG_SPLIT=configs/LoRAs/swi_dit_4L_256_lora_r16.json
    CFG_SHARED=configs/LoRAs/swi_dit_4L_256_shared_lora.json
  fi
  G=finished_ckpt/5_stepwise_distillation/$PROG/model
  for W in $BASES; do
    case $W in
      w8a16) Q=int8;;
      w4a16) Q=int4;;
      *) echo "BASES: w8a16 / w4a16"; exit 1;;
    esac
    for M in $METHODS; do
      case $M in
        ptq) BASE=$G/steps_04; DEP=;;                  # PTQ bases exist already: no waiting
        qat) BASE=finished_ckpt/6_qat/$W/qat_${W}_$PROG/model; DEP=$DEPEND;;
        *) echo "METHODS: ptq / qat"; exit 1;;
      esac
      if [ ! -f "$BASE/best.pt" ] && [ -z "$DEP" ]; then
        echo "missing base $BASE/best.pt (run savio/stage6_qat.sh with HALF=1 first, or set DEPEND)"
        [ "$DRY" = 1 ] || exit 1
      fi
      for C in $COMBOS; do
        IFS=: read T K <<< "$C"
        case "$T:$K" in lora:split|lora:shared|moelora:split|moelora:shared) ;; *) echo "bad combo $C"; exit 1;; esac
        if [ "$K" = shared ]; then CFG=$CFG_SHARED; NKR=$SHARED; P=sh; else CFG=$CFG_SPLIT; NKR=$SPLIT; P=; fi
        if [ "$T" = moelora ]; then
          IFS=: read N TK R <<< "$NKR"
          PRE=${P}moe_n${N}k${TK}r${R}; EXTRA=,EXPERTS=$N,TOP_K=$TK,RANK=$R
        else
          PRE=${P}lora; EXTRA=
        fi
        CK=finished_ckpt/7_$T/$K/$A/$M; EV=results/eval/stage_7_$T/runs/$K
        for D in $DTYPES; do
          RUN=${PRE}_${D}_${W}_${M}_${A}
          if [ -f "$CK/$RUN/model/done" ] && has_rows "$EV/${RUN}_4step.json"; then echo "done     $CK/$RUN"; continue; fi
          if [ -n "$(squeue -h -u "$USER" -n "a16_$RUN" -o %i 2>/dev/null)" ]; then echo "queued   $CK/$RUN"; continue; fi
          n=$((n + 1))
          if [ "$DRY" = 1 ]; then echo "submit   $CK/$RUN"; continue; fi
          J=$(sbatch --parsable --time=$TIME --account=$ACCOUNT --job-name=a16_$RUN ${DEP:+--dependency=$DEP} \
            --export=ALL,CONFIG=$CFG,QUANT=$Q,HALF=1,LORA_DTYPE=$D,EPOCHS=$EPOCHS,TEACHER=$G/steps_08,OUTPUT_DIR=$CK/$RUN/model,EVAL_DIR=$EV$EXTRA \
            savio/stage7_lora.sh $BASE)
          echo "${J%%;*}  $CK/$RUN"
        done
      done
    done
  done
done
echo "$n job(s) $([ "$DRY" = 1 ] && echo "would be submitted (dry run)" || echo submitted)"
