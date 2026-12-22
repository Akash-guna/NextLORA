#!/bin/bash
# Manhattan extension: the gate between the pilot and the full runs (scripts/manhattan_gate.py; every
# argument goes to it). A CPU job: it only reads the pilot's logs and evaluation. It fails, cancelling the full chain, unless the pilot shows the setup works.
#   sbatch slurm/manhattan_gate.sbatch
#
#SBATCH --job-name=nextlora-manhattan-gate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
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
ARTIFACT_LOG="artifacts/runs/manhattan-gate-${SLURM_JOB_ID}.log"
mkdir -p artifacts/runs
trap 'cp "$LOG_FILE" "$ARTIFACT_LOG" && echo "log copied to $ARTIFACT_LOG"' EXIT

if [ -d "/scratch/$USER" ]; then
    export HF_HOME="/scratch/$USER/hf_cache"
fi
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=error

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "args: $*"
echo "commit: $(git rev-parse --short HEAD) $(git diff --quiet || echo '(uncommitted changes)')"
NL_DEVICE=cpu source slurm/preflight.sh

uv run python scripts/manhattan_gate.py "$@"

echo "finished at $(date)"
