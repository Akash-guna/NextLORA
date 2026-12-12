#!/bin/bash
# Merge a LoRA adapter into W0 in float32 and save the full model (scripts/merge_adapter.py).
#
# Submit from the repo root:
#   sbatch slurm/merge_adapter.sbatch --tuned output/stage1/stage1-nextlat-warm-seed1234 --out output/merged/stage1-nextlat-warm-seed1234
# The merged model (about 6.8 GB) lands in --out and the log in artifacts/runs/.
#
#SBATCH --job-name=nextlora-merge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

LOG_FILE="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
ARTIFACT_LOG="artifacts/runs/merge-${SLURM_JOB_ID}.log"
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

uv run python scripts/merge_adapter.py "$@"

echo "finished at $(date)"
