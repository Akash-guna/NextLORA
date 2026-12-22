#!/bin/bash
# Run a training config on one GPU.
#
# Submit from the repo root (logs/ must exist before sbatch opens the log file); every argument
# goes to scripts/train.py (a config, then key=value overrides). The README lists each run.
#   mkdir -p logs
#   sbatch --time=08:00:00 slurm/train.sbatch configs/w0.yaml
#   sbatch --time=10:00:00 slurm/train.sbatch configs/stage1.yaml model.nextlat.mode=shadow \
#       trainer.gradient_checkpointing=false trainer.experiment_name=stage1-control
#
#SBATCH --job-name=nextlora-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
# requeue: slurm/preflight.sh re-queues the job (same id) from a bad node; append keeps every attempt in one log
#SBATCH --requeue
#SBATCH --open-mode=append
##SBATCH --constraint=a100

set -euo pipefail

CONFIG=${1:?usage: sbatch slurm/train.sbatch <config.yaml> [key=value overrides]}
shift

cd "$SLURM_SUBMIT_DIR"

# Copy this job's log into artifacts/runs/ when the job ends (also on failure), so it can be
# committed and read elsewhere. Named <config>-<jobid>.log.
LOG_FILE="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
ARTIFACT_LOG="artifacts/runs/$(basename "$CONFIG" .yaml)-${SLURM_JOB_ID}.log"
mkdir -p artifacts/runs
trap 'cp "$LOG_FILE" "$ARTIFACT_LOG" && echo "log copied to $ARTIFACT_LOG"' EXIT

# Keep model downloads and wandb files off the small home quota if a scratch dir exists
if [ -d "/scratch/$USER" ]; then
    export HF_HOME="/scratch/$USER/hf_cache"
    export WANDB_DIR="/scratch/$USER/wandb"
    mkdir -p "$WANDB_DIR"
    # data/ and output/ hold the heavy files (shards, W0 ~7GB, adapters, reference caches)
    for dir in data output; do
        if [ ! -L "$dir" ]; then
            echo "WARNING: $dir/ is not on scratch; move it to /scratch/$USER/nextlora/$dir and symlink it here (see README)"
        fi
    done
fi
# uv's default install location; don't rely on shell rc files in batch jobs
export PATH="$HOME/.local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "config: $CONFIG $*"
echo "commit: $(git rev-parse --short HEAD) $(git diff --quiet || echo '(uncommitted changes)')"
source slurm/preflight.sh

uv run python scripts/train.py "$CONFIG" "$@"

echo "finished at $(date)"
