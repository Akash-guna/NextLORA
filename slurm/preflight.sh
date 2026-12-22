# Sourced by the job scripts after `cd "$SLURM_SUBMIT_DIR"` (as in distilling-wm's slurm/job.sbatch):
# a bad node (no GPU, broken driver, a Python that cannot see CUDA) should not count as a failed run.
# NL_DEVICE=cpu (the CPU-partition jobs) checks only that the Python environment loads. Every job prints
# "PREFLIGHT OK" once it starts, which tells slurm/watch_jobs.sh that a later failure is a real error.
# The job re-queues itself under the SAME job id, so jobs that depend on it
# (--dependency=afterok:<id>, --kill-on-invalid-dep) stay intact; slurm/watch_jobs.sh then keeps it
# off the nodes listed in logs/preflight/<id>.failed. Gives up after NL_MAX_REQUEUE tries (default 3).
# Needs #SBATCH --requeue (and --open-mode=append, so the log keeps every attempt).

preflight_fail() {
    local node
    node="$(hostname -s)"
    echo "PREFLIGHT FAILED on $node (attempt $((${SLURM_RESTART_COUNT:-0} + 1))): $*" >&2
    mkdir -p logs/preflight
    echo "$(date +%FT%T) $node $*" >> "logs/preflight/$SLURM_JOB_ID.failed"
    if (( ${SLURM_RESTART_COUNT:-0} < ${NL_MAX_REQUEUE:-3} )); then
        trap '' TERM
        scontrol requeue "$SLURM_JOB_ID" && sleep 300  # Slurm stops this script and re-queues the job
    fi
    exit 1
}

if [ "${NL_DEVICE:-gpu}" = cpu ]; then
    timeout 900 uv run python -c 'import torch' || preflight_fail "the Python environment does not load"
else
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || preflight_fail "nvidia-smi failed"
    timeout 900 uv run python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)' \
        || preflight_fail "python cannot see a CUDA GPU"
fi
echo "PREFLIGHT OK on $(hostname -s)"
