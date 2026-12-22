#!/bin/bash
# Manhattan extension: world-model metrics of one model (scripts/manhattan_eval.py; every argument goes
# to it). The JSON report lands in artifacts/analysis/manhattan-<name>.json, the log in artifacts/runs/.
#
# Submit from the repo root, e.g.:
#   sbatch slurm/manhattan_eval.sbatch --name w0 --model output/manhattan/w0 \
#       --dynamics output/manhattan/manhattan-frozen-seed1234/dynamics.pt
#   sbatch slurm/manhattan_eval.sbatch --name nextlat-half --model output/manhattan/manhattan-nextlat-seed1234 --alpha 0.5
#
#SBATCH --job-name=nextlora-manhattan-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
# requeue: slurm/preflight.sh re-queues the job (same id) from a bad node; append keeps every attempt in one log
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

LOG_FILE="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
ARTIFACT_LOG="artifacts/runs/manhattan-eval-${SLURM_JOB_ID}.log"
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
source slurm/preflight.sh

uv run python scripts/manhattan_eval.py "$@"

echo "finished at $(date)"
