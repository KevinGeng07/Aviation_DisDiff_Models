#!/bin/bash
# One link of an extraneous training chain (submitted by extraneous/submit.sh, settings via
# --export). Resumes from last.pt if it exists; exits 0 at once if the run already finished.
# Do not run two links of the same run at once: submit.sh chains them with afterany.
PY=$HOME/.conda/envs/adsb/bin/python
NC_PATH=${NC_PATH:-/global/scratch/users/kevingeng/aviation-bayen/data/trajectories_adsblol_seq86_stage2.nc}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO" || exit 1
: "${INIT:?}" "${OPTIM:?}" "${OUT:?}"

echo "Job $SLURM_JOB_ID on $(hostname) at $(date) | $INIT × $OPTIM → $OUT"
$PY -c "import torch, netCDF4; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" \
    || { echo "Environment check failed"; exit 1; }

$PY -u extraneous/train.py --init "$INIT" --optim "$OPTIM" --nc_path "$NC_PATH" \
    --output_dir "$OUT" --num_workers "${SLURM_CPUS_PER_TASK:-2}" ${EXTRA_ARGS}
STATUS=$?
echo "Finished at $(date) with exit code $STATUS"
exit $STATUS
