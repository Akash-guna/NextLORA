#!/bin/bash
# Pack the backup for NYU Box (scripts/backup_box.sh pack) on the CPU partition: packing leaves a
# GPU idle, and the cluster cancels GPU jobs that do (distilling-wm, slurm/cpu.sbatch). Then upload
# from an interactive session with: bash scripts/backup_box.sh upload
#   mkdir -p logs
#   sbatch slurm/backup_pack.sbatch
# If the partition refuses this account, run `bash scripts/backup_box.sh pack` in tmux instead.
#
#SBATCH --job-name=nextlora-backup-pack
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
echo "job $SLURM_JOB_ID on $(hostname) at $(date), CPU only"
NL_DEVICE=cpu source slurm/preflight.sh
bash scripts/backup_box.sh list
bash scripts/backup_box.sh pack
echo "finished at $(date); now: bash scripts/backup_box.sh upload"
