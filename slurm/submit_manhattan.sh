#!/bin/bash
# Submit the Manhattan extension as one Slurm dependency chain (MANHATTAN.md), the way distilling-wm
# chains its runs: named jobs, --dependency=afterok with --kill-on-invalid-dep, jobs that re-queue
# themselves from a bad node (slurm/preflight.sh), and slurm/watch_jobs.sh to keep the queue moving.
# From the repo root:
#   bash slurm/submit_manhattan.sh all      pilot -> gate -> full runs and their evaluations (one command)
#   bash slurm/submit_manhattan.sh pilot    the pilot alone (229 steps per arm) and its evaluations
#   bash slurm/submit_manhattan.sh full     the full runs alone (2,288 steps) and their evaluations
#   bash slurm/submit_manhattan.sh seed2    control and NextLat with seed 2 (after full), and their evaluations
#   add --dry-run to print the sbatch commands and submit nothing
# then, in tmux:  tmux new -s watch 'bash slurm/watch_jobs.sh'
#
#   prepare (skipped if done) -> frozen -+-> control -> eval control
#                                        +-> NextLat (warm start) -> eval NextLat (full: alpha 1, 0.5, 0.25)
#                                        +-> eval W0 (with the frozen arm's dynamics model)
#   all: the pilot's chain, then scripts/manhattan_gate.py (after the pilot's three arms and W0's
#        evaluation), then the full chain, which waits for the gate: a failed gate cancels it.
# The frozen arm runs first because it builds the W0 reference cache the other arms read.
# prepare and the gate run on the CPU partition (n2c48m24): the cluster cancels GPU jobs that leave their
# GPU idle. Training and the evaluations use the GPU partition.
# Jobs read the code when they start, so keep this checkout on this branch until the last one ends.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

MODE=${1:?usage: bash slurm/submit_manhattan.sh all|pilot|full|seed2 [--dry-run]}
DRY_RUN=false
if [ "${2:-}" = "--dry-run" ]; then DRY_RUN=true; fi
case $MODE in all|pilot|full|seed2) ;; *) echo "mode must be all, pilot, full or seed2" >&2; exit 1 ;; esac
mkdir -p logs

sub() {  # sub <label> <sbatch arguments...>: prints the job id (the label in a dry run)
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
after() {  # dependency arguments: wait for every given job id (none if there are none)
    local ids
    ids=$(printf ':%s' "$@")
    if [ "$ids" != ":" ]; then echo "--dependency=afterok$ids --kill-on-invalid-dep=yes"; fi
}

PILOT_STEPS=(trainer.train_batches=229 lr_scheduler.warmup_iters=11 lr_scheduler.warmdown_iters=46
             trainer.val_interval=46 trainer.checkpoint_interval=46)
SUBMITTED=()  # "name id" lines for the summary

# chain <prefix> <seed> <alphas> <frozen time> <arm time> <wait for (job id or "")> [train overrides...]
# Submits frozen (seed 1234 only), W0's evaluation, control, NextLat and their evaluations.
# Sets LAST_TRAINING (the three arms' and W0's evaluation's ids) for a gate to wait on.
chain() {
    local prefix=$1 seed=$2 alphas=$3 frozen_time=$4 arm_time=$5 wait=$6
    shift 6
    local steps=("$@") frozen_dir=output/manhattan/$prefix-frozen-seed1234 frozen="" seed_args=(seed=$seed) id
    if [ "$seed" != 1234 ]; then seed_args+=(data.order_seed=$seed); fi
    if [ "$seed" = 1234 ]; then
        # shellcheck disable=SC2046
        frozen=$(sub FROZEN -J $prefix-frozen --time=$frozen_time $(after $wait) slurm/train.sbatch configs/manhattan.yaml \
            model.nextlat.mode=frozen model.use_lora=false trainer.gradient_checkpointing=false \
            trainer.experiment_name=$prefix-frozen ${steps[@]+"${steps[@]}"})
        SUBMITTED+=("$prefix-frozen $frozen")
        # shellcheck disable=SC2046
        id=$(sub EVAL_W0 -J eval-$prefix-w0 $(after $frozen) slurm/manhattan_eval.sbatch --name $prefix-w0 \
            --model output/manhattan/w0 --dynamics $frozen_dir/dynamics.pt)
        SUBMITTED+=("eval-$prefix-w0 $id")
        LAST_TRAINING=("$frozen" "$id")
    else
        frozen=$wait
        LAST_TRAINING=()
    fi
    local control nextlat alpha
    # shellcheck disable=SC2046
    control=$(sub CONTROL -J $prefix-control-s$seed --time=$arm_time $(after $frozen) slurm/train.sbatch configs/manhattan.yaml \
        model.nextlat.mode=shadow trainer.experiment_name=$prefix-control "${seed_args[@]}" ${steps[@]+"${steps[@]}"})
    # shellcheck disable=SC2046
    nextlat=$(sub NEXTLAT -J $prefix-nextlat-s$seed --time=$arm_time $(after $frozen) slurm/train.sbatch configs/manhattan.yaml \
        model.nextlat.mode=nextlat model.nextlat.init_dynamics=$frozen_dir/dynamics.pt \
        trainer.experiment_name=$prefix-nextlat "${seed_args[@]}" ${steps[@]+"${steps[@]}"})
    SUBMITTED+=("$prefix-control-s$seed $control" "$prefix-nextlat-s$seed $nextlat")
    LAST_TRAINING+=("$control" "$nextlat")
    # shellcheck disable=SC2046
    id=$(sub EVAL_CONTROL -J eval-$prefix-control-s$seed $(after $control) slurm/manhattan_eval.sbatch \
        --name $prefix-control-seed$seed --model output/manhattan/$prefix-control-seed$seed)
    SUBMITTED+=("eval-$prefix-control-s$seed $id")
    for alpha in $alphas; do
        # shellcheck disable=SC2046
        id=$(sub EVAL_NEXTLAT -J eval-$prefix-nextlat-s$seed-a$alpha $(after $nextlat) slurm/manhattan_eval.sbatch \
            --name $prefix-nextlat-seed$seed-alpha$alpha --model output/manhattan/$prefix-nextlat-seed$seed --alpha $alpha)
        SUBMITTED+=("eval-$prefix-nextlat-s$seed-a$alpha $id")
    done
}

prepare() {  # prints the prepare job's id, or nothing if data and W0 exist
    if [ -e output/manhattan/w0/config.json ] && [ -e data/manhattan/val_000000.bin ]; then
        echo "data/manhattan and output/manhattan/w0 exist: prepare skipped" >&2
    else
        sub PREPARE -J manhattan-prepare slurm/manhattan_prepare.sbatch
    fi
}

LAST_TRAINING=()
case $MODE in
    pilot|all)
        prep=$(prepare)
        [ -n "$prep" ] && SUBMITTED+=("manhattan-prepare $prep")
        chain manhattan-pilot 1234 "1.0" 02:00:00 03:00:00 "$prep" "${PILOT_STEPS[@]}"
        if [ "$MODE" = all ]; then
            # shellcheck disable=SC2046
            gate=$(sub GATE -J manhattan-gate $(after "${LAST_TRAINING[@]}") slurm/manhattan_gate.sbatch)
            SUBMITTED+=("manhattan-gate $gate")
            chain manhattan 1234 "1.0 0.5 0.25" 06:00:00 10:00:00 "$gate"
        fi ;;
    full)
        prep=$(prepare)
        [ -n "$prep" ] && SUBMITTED+=("manhattan-prepare $prep")
        chain manhattan 1234 "1.0 0.5 0.25" 06:00:00 10:00:00 "$prep" ;;
    seed2)
        if [ ! -e output/manhattan/manhattan-frozen-seed1234/dynamics.pt ]; then
            echo "output/manhattan/manhattan-frozen-seed1234/dynamics.pt missing: run the full chain first" >&2
            exit 1
        fi
        chain manhattan 2 "1.0" 06:00:00 10:00:00 "" ;;
esac

echo >&2
printf '%s\n' "${SUBMITTED[@]}" | column -t >&2
if ! $DRY_RUN; then
    squeue -u "$USER" -o "%.8i %.34j %.9T %.20R %E"
    echo "keep the queue moving: tmux new -s watch 'bash slurm/watch_jobs.sh'" >&2
fi
