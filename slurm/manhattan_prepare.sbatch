#!/bin/bash
# Manhattan extension, step 1 (CPU job: downloads and conversion use no GPU): NextLat's tokenized taxi
# rides and graph files -> data/manhattan/, then Vafa et al.'s random-walks model -> output/manhattan/w0
# (scripts/manhattan_prepare.py). Downloads
# ~2.5 GB of data and the 17.8 GB checkpoint (removed after conversion); both steps skip what exists.
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch slurm/manhattan_prepare.sbatch
#
#SBATCH --job-name=nextlora-manhattan-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=csci_ga_3033-134-2026fa
# CPU partition (as distilling-wm's slurm/cpu.sbatch): the cluster cancels GPU jobs that leave their GPU idle
#SBATCH --partition=n2c48m24
# requeue: slurm/preflight.sh re-queues the job (same id) from a bad node; append keeps every attempt in one log
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

LOG_FILE="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
ARTIFACT_LOG="artifacts/runs/manhattan-prepare-${SLURM_JOB_ID}.log"
mkdir -p artifacts/runs
trap 'cp "$LOG_FILE" "$ARTIFACT_LOG" && echo "log copied to $ARTIFACT_LOG"' EXIT

if [ -d "/scratch/$USER" ]; then
    export HF_HOME="/scratch/$USER/hf_cache"
    for dir in data output; do
        if [ ! -L "$dir" ]; then
            echo "WARNING: $dir/ is not on scratch; move it to /scratch/$USER/nextlora/$dir and symlink it here (see README)"
        fi
    done
fi
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=error

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "commit: $(git rev-parse --short HEAD) $(git diff --quiet || echo '(uncommitted changes)')"
NL_DEVICE=cpu source slurm/preflight.sh

uv run python scripts/manhattan_prepare.py data
uv run python scripts/manhattan_prepare.py w0

echo "finished at $(date)"
