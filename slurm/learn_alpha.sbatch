#!/bin/bash
# Learned per-matrix scaling of a NextLat adapter against KL from W0 (scripts/learn_alpha.py).
#
# Submit from the repo root:
#   sbatch slurm/learn_alpha.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm
#   sbatch slurm/learn_alpha.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --name nextlat-warm --refit-steps 300
# The JSON report lands in artifacts/analysis/<name>-learned-alpha[-refit<N>].json and the log in
# artifacts/runs/.
#
#SBATCH --job-name=nextlora-learn-alpha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

LOG_FILE="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
ARTIFACT_LOG="artifacts/runs/learn-alpha-${SLURM_JOB_ID}.log"
mkdir -p artifacts/runs
trap 'cp "$LOG_FILE" "$ARTIFACT_LOG" && echo "log copied to $ARTIFACT_LOG"' EXIT

if [ -d "/scratch/$USER" ]; then
    export HF_HOME="/scratch/$USER/hf_cache"
fi
export PATH="$HOME/.local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error
export PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "args: $*"
echo "commit: $(git rev-parse --short HEAD) $(git diff --quiet || echo '(uncommitted changes)')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

uv run python scripts/learn_alpha.py "$@"

echo "finished at $(date)"
