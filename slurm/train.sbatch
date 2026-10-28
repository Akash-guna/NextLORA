#!/bin/bash
# Run a training config on one GPU.
#
# Submit from the repo root (logs/ must exist before sbatch opens the log file):
#   mkdir -p logs
#   sbatch slurm/train.sbatch configs/throughput_lora.yaml
#   sbatch slurm/train.sbatch configs/throughput_lora.yaml data.effective_batch_size=32
# Override resources on the command line rather than editing this file, e.g.:
#   sbatch --time=08:00:00 slurm/train.sbatch configs/control_lora.yaml
#
#SBATCH --job-name=nextlora-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Fill in if your cluster requires them (check with your HPC docs / `sacctmgr show assoc user=$USER`):
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_GPU_PARTITION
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

# Keep model downloads off the small home quota if a scratch dir exists
if [ -d "/scratch/$USER" ]; then
    export HF_HOME="/scratch/$USER/hf_cache"
fi
# uv's default install location; don't rely on shell rc files in batch jobs
export PATH="$HOME/.local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_VERBOSITY=error

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "config: $CONFIG $*"
echo "commit: $(git rev-parse --short HEAD) $(git diff --quiet || echo '(uncommitted changes)')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

uv run python scripts/train_lora_base.py "$CONFIG" "$@"

echo "finished at $(date)"
