#!/bin/bash
# Submit the EAGLE experiments as one Slurm dependency chain, so nothing has to be submitted by
# hand later. From the repo root, on the branch that has this file:
#   bash slurm/submit_eagle.sh             (--dry-run prints the sbatch commands and submits nothing)
#
#   merge (NextLat adapter -> full float32 model) --> EAGLE head on the NextLat model --+
#   EAGLE head on W0 (starts right away) -----------------------------------------------+--> speculative decoding
#
# The last job also scores the matched-budget f_psi baseline (frozen-continued). A job whose
# dependency fails is cancelled (--kill-on-invalid-dep=yes) instead of pending forever. Jobs read
# the code when they start, so keep this checkout on this branch until the last one has finished.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

DRY_RUN=false
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN=true
fi

W0=output/w0
NEXTLAT=output/stage1/stage1-nextlat-warm-seed1234
FROZEN=output/stage1/stage1-frozen-seed1234
FROZEN_CONTINUED=output/stage1/stage1-frozen-continued-seed1234
MERGED=output/merged/stage1-nextlat-warm-seed1234
EAGLE_W0=output/stage1/stage1-eagle-w0-seed1234
EAGLE_NEXTLAT=output/stage1/stage1-eagle-nextlat-seed1234
EAGLE_ARM=(configs/stage1.yaml model.nextlat.mode=frozen model.use_lora=false trainer.gradient_checkpointing=false
           model.nextlat.drafter=eagle model.nextlat.lambda_kl=0.1)

# Check the inputs now rather than hours into the queue
git submodule update --init EAGLE
for f in EAGLE/eagle/model/cnets1.py "$W0/config.json" "$NEXTLAT/adapter_config.json" "$NEXTLAT/dynamics.pt" \
         "$FROZEN/dynamics.pt" "$FROZEN_CONTINUED/dynamics.pt" output/ref_cache/w0-val4-bs128.pt; do
    if [ ! -e "$f" ]; then
        echo "missing $f: nothing submitted" >&2
        exit 1
    fi
done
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

merge=$(submit MERGE slurm/merge_adapter.sbatch --tuned "$NEXTLAT" --out "$MERGED")
w0=$(submit EAGLE_W0 --time=10:00:00 slurm/train.sbatch "${EAGLE_ARM[@]}" trainer.experiment_name=stage1-eagle-w0)
nextlat=$(submit EAGLE_NEXTLAT --time=10:00:00 --dependency="afterok:$merge" --kill-on-invalid-dep=yes \
    slurm/train.sbatch "${EAGLE_ARM[@]}" model.base_model="$MERGED" trainer.save_reference_outputs=false \
    trainer.report_reference_kl=false trainer.experiment_name=stage1-eagle-nextlat)
speculative=$(submit SPECULATIVE --time=03:00:00 --dependency="afterok:$w0:$nextlat" --kill-on-invalid-dep=yes \
    slurm/speculative.sbatch --models frozen="$FROZEN" frozen-continued="$FROZEN_CONTINUED" eagle-w0="$EAGLE_W0" \
    nextlat="$NEXTLAT" eagle-nextlat="$NEXTLAT+$EAGLE_NEXTLAT" --name stage1-eagle)

echo "merge $merge | eagle-w0 $w0 | eagle-nextlat $nextlat (after $merge) | speculative $speculative (after $w0 and $nextlat)"
