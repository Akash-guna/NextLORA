#!/bin/bash
# Resubmit everything still to run, while the EAGLE head on W0 trains. From the repo root, on the
# eagle branch:
#   bash slurm/submit_rest.sh 76192            (76192 = the running EAGLE-on-W0 job)
#   bash slurm/submit_rest.sh 76192 --dry-run  (prints the sbatch commands and submits nothing)
#
#   merge (skipped if already done) --> EAGLE head on the NextLat model --+
#   EAGLE head on W0 (already running, job id given) ---------------------+--> speculative decoding
#   intruder-removal benchmarks, learned alpha (x2): start right away
#
# Jobs read the code when they start, so keep this checkout on this branch until the last one ends.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

if [ $# -lt 1 ]; then
    echo "usage: bash slurm/submit_rest.sh <EAGLE-on-W0 job id> [--dry-run]" >&2
    exit 1
fi
W0_JOB=$1
DRY_RUN=false
if [ "${2:-}" = "--dry-run" ]; then
    DRY_RUN=true
fi

NEXTLAT=output/stage1/stage1-nextlat-warm-seed1234
FROZEN=output/stage1/stage1-frozen-seed1234
FROZEN_CONTINUED=output/stage1/stage1-frozen-continued-seed1234
MERGED=output/merged/stage1-nextlat-warm-seed1234
EAGLE_W0=output/stage1/stage1-eagle-w0-seed1234
EAGLE_NEXTLAT=output/stage1/stage1-eagle-nextlat-seed1234

# Check the inputs now rather than hours into the queue
for f in EAGLE/eagle/model/cnets1.py output/w0/config.json "$NEXTLAT/adapter_config.json" "$NEXTLAT/dynamics.pt" \
         "$FROZEN/dynamics.pt" "$FROZEN_CONTINUED/dynamics.pt"; do
    if [ ! -e "$f" ]; then
        echo "missing $f: nothing submitted" >&2
        exit 1
    fi
done
if ! $DRY_RUN && ! squeue -h -j "$W0_JOB" >/dev/null 2>&1 && [ ! -e "$EAGLE_W0" ]; then
    echo "job $W0_JOB is not in the queue and $EAGLE_W0 does not exist: nothing submitted" >&2
    exit 1
fi
mkdir -p logs

submit() {  # submit <label> <sbatch arguments...>: prints the job id (the label in a dry run)
    local label=$1 id
    shift
    echo "sbatch $*" >&2
    if $DRY_RUN; then
        echo "$label"
    else
        id=$(sbatch --parsable "$@")
        echo "${id%%;*}"  # --parsable may print "<id>;<cluster>"
    fi
}

# W0's EAGLE head: wait on the running job if it is still queued, otherwise its output already exists
if squeue -h -j "$W0_JOB" 2>/dev/null | grep -q .; then
    w0_dep=":$W0_JOB"
else
    w0_dep=""
fi

if [ -e "$MERGED/config.json" ]; then
    echo "merged model already at $MERGED: merge skipped" >&2
    nextlat_dep=()
    merge="skipped"
else
    merge=$(submit MERGE slurm/merge_adapter.sbatch --tuned "$NEXTLAT" --out "$MERGED")
    nextlat_dep=(--dependency="afterok:$merge" --kill-on-invalid-dep=yes)
fi

nextlat=$(submit EAGLE_NEXTLAT --time=10:00:00 ${nextlat_dep[@]+"${nextlat_dep[@]}"} \
    slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=frozen model.use_lora=false \
    trainer.gradient_checkpointing=false model.nextlat.drafter=eagle model.nextlat.lambda_kl=0.1 \
    model.base_model="$MERGED" trainer.save_reference_outputs=false trainer.report_reference_kl=false \
    trainer.experiment_name=stage1-eagle-nextlat)
speculative=$(submit SPECULATIVE --time=03:00:00 --dependency="afterok${w0_dep}:$nextlat" --kill-on-invalid-dep=yes \
    slurm/speculative.sbatch --models frozen="$FROZEN" frozen-continued="$FROZEN_CONTINUED" eagle-w0="$EAGLE_W0" \
    nextlat="$NEXTLAT" eagle-nextlat="$NEXTLAT+$EAGLE_NEXTLAT" --name stage1-eagle)

intruders=$(submit INTRUDERS --time=04:00:00 slurm/benchmarks.sbatch --models nextlat="$NEXTLAT" w0=output/w0 \
    "intruders-0.7=$NEXTLAT#intruders:0.7" "random-0.7=$NEXTLAT#random:0.7" \
    "intruders-0.8=$NEXTLAT#intruders:0.8" "random-0.8=$NEXTLAT#random:0.8" \
    "intruders-0.8-update=$NEXTLAT#intruders:0.8:update" --name stage1-intruders)
alpha=$(submit ALPHA slurm/learn_alpha.sbatch --tuned "$NEXTLAT" --name nextlat-warm)
alpha_refit=$(submit ALPHA_REFIT slurm/learn_alpha.sbatch --tuned "$NEXTLAT" --name nextlat-warm-refit300 --refit-steps 300)

echo "merge $merge | eagle-nextlat $nextlat | speculative $speculative (after ${W0_JOB} and $nextlat)"
echo "intruder benchmarks $intruders | learned alpha $alpha | learned alpha refit-300 $alpha_refit"
