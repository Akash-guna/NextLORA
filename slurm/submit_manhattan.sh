#!/bin/bash
# Submit the Manhattan extension as Slurm dependency chains (MANHATTAN.md). From the repo root:
#   bash slurm/submit_manhattan.sh pilot    229-step pilots of the three arms, then their evaluations
#   bash slurm/submit_manhattan.sh full     the full runs (2,288 steps), then the evaluations
#   bash slurm/submit_manhattan.sh seed2    control and NextLat with seed 2 (after full), then their evaluations
#   add --dry-run to print the sbatch commands and submit nothing
#
#   prepare (skipped if done) --> frozen --+--> control --> eval control
#                                          +--> NextLat (warm start) --> eval NextLat (full: alpha 1, 0.5, 0.25)
#                                          +--> eval W0 (with the frozen arm's dynamics model)
# The frozen arm runs first because it builds the W0 reference cache the other arms read (two jobs
# building it at once could write it over each other).
#
# Jobs read the code when they start, so keep this checkout on this branch until the last one ends.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

MODE=${1:?usage: bash slurm/submit_manhattan.sh pilot|full|seed2 [--dry-run]}
DRY_RUN=false
if [ "${2:-}" = "--dry-run" ]; then DRY_RUN=true; fi

PREFIX=manhattan STEPS=() FROZEN_TIME=06:00:00 ARM_TIME=10:00:00 ALPHAS=(1.0 0.5 0.25) SEED=1234
case $MODE in
    pilot)
        PREFIX=manhattan-pilot ALPHAS=(1.0) FROZEN_TIME=02:00:00 ARM_TIME=03:00:00
        STEPS=(trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46
               trainer.val_interval=46 trainer.checkpoint_interval=46) ;;
    full) ;;
    seed2) SEED=2 ALPHAS=(1.0) ;;
    *) echo "mode must be pilot, full or seed2" >&2; exit 1 ;;
esac
FROZEN_DIR=output/manhattan/$PREFIX-frozen-seed1234
mkdir -p logs

submit() {  # submit <label> <sbatch arguments...>: prints the job id (the label in a dry run)
    local label=$1 id
    shift
    echo "sbatch $*" >&2
    if $DRY_RUN; then
        echo "$label"
    else
        id=$(sbatch --parsable "$@")
        echo "${id%%;*}"
    fi
}
after() {  # dependency arguments: wait for the given job id (none if empty)
    if [ -n "${1:-}" ]; then echo "--dependency=afterok:$1 --kill-on-invalid-dep=yes"; fi
}

frozen=""
if [ "$MODE" = seed2 ]; then
    if [ ! -e "$FROZEN_DIR/dynamics.pt" ]; then
        echo "$FROZEN_DIR/dynamics.pt missing: run the full chain first" >&2
        exit 1
    fi
else
    prep=""
    if [ -e output/manhattan/w0/config.json ] && [ -e data/manhattan/val_000000.bin ]; then
        echo "data/manhattan and output/manhattan/w0 exist: prepare skipped" >&2
    else
        prep=$(submit PREPARE slurm/manhattan_prepare.sbatch)
    fi
    # shellcheck disable=SC2046
    frozen=$(submit FROZEN --time=$FROZEN_TIME $(after "$prep") slurm/train.sbatch configs/manhattan.yaml \
        model.nextlat.mode=frozen model.use_lora=false trainer.gradient_checkpointing=false \
        trainer.experiment_name=$PREFIX-frozen ${STEPS[@]+"${STEPS[@]}"})
    # shellcheck disable=SC2046
    submit EVAL_W0 $(after "$frozen") slurm/manhattan_eval.sbatch --name $PREFIX-w0 --model output/manhattan/w0 \
        --dynamics $FROZEN_DIR/dynamics.pt >/dev/null
fi

seed_args=(seed=$SEED)
if [ "$SEED" != 1234 ]; then seed_args+=(data.order_seed=$SEED); fi
# shellcheck disable=SC2046
control=$(submit CONTROL --time=$ARM_TIME $(after "$frozen") slurm/train.sbatch configs/manhattan.yaml \
    model.nextlat.mode=shadow trainer.experiment_name=$PREFIX-control "${seed_args[@]}" ${STEPS[@]+"${STEPS[@]}"})
# shellcheck disable=SC2046
nextlat=$(submit NEXTLAT --time=$ARM_TIME $(after "$frozen") slurm/train.sbatch configs/manhattan.yaml \
    model.nextlat.mode=nextlat model.nextlat.init_dynamics=$FROZEN_DIR/dynamics.pt \
    trainer.experiment_name=$PREFIX-nextlat "${seed_args[@]}" ${STEPS[@]+"${STEPS[@]}"})
# shellcheck disable=SC2046
submit EVAL_CONTROL $(after "$control") slurm/manhattan_eval.sbatch --name $PREFIX-control-seed$SEED \
    --model output/manhattan/$PREFIX-control-seed$SEED >/dev/null
for alpha in "${ALPHAS[@]}"; do
    # shellcheck disable=SC2046
    submit EVAL_NEXTLAT_$alpha $(after "$nextlat") slurm/manhattan_eval.sbatch --name $PREFIX-nextlat-seed$SEED-alpha$alpha \
        --model output/manhattan/$PREFIX-nextlat-seed$SEED --alpha $alpha >/dev/null
done
echo "submitted ($MODE); check with: squeue -u $USER" >&2
