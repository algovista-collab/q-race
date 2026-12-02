#!/bin/bash
#SBATCH --job-name=qrace_pilot            # Job name
#SBATCH --partition=medium                # Partition name
#SBATCH --nodes=1                         # Run all processes on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=1                 # Number of CPU cores per task
#SBATCH --mem=3gb                         # Total memory limit
#SBATCH --time=1-00:00:00                 # Time limit days-hrs:min:sec (per worker)
#SBATCH --array=0-19                      # W workers; set W on the sbatch line: --array=0-<W-1>
#SBATCH --requeue                         # if a node fails, the worker restarts and skips finished work
#SBATCH --output=/scratch/data/%u/qrace/logs/%x_%A_%a.log   # Standard output and error log

# Step 03 (worker version, for clusters with a per-user limit on submitted jobs): W workers share
# shards 1..519; worker i runs shards 1+i, 1+i+W, 1+i+2W, ... one after another. Every finished task
# is saved at once, so a resubmitted worker skips what is already done.
set -uo pipefail
export OMP_NUM_THREADS=1
source "/scratch/data/${USER}/qrace/q-race-main/slurm/iitj/config.sh"
activate_qrace
cd "${QRACE_REPO}"
NUM_SHARDS="${NUM_SHARDS:-520}"
MAX_ACTIVE="${MAX_ACTIVE:-14}"
W="${WORKERS:-$SLURM_ARRAY_TASK_COUNT}"
I=$(( SLURM_ARRAY_TASK_ID - ${TASK_MIN:-$SLURM_ARRAY_TASK_MIN} ))
echo "== worker ${I} of ${W}, node $(hostname), $(date)"

for (( s = 1 + I; s < NUM_SHARDS; s += W )); do
    echo "== shard ${s} start $(date +%T)"
    qrace-data run --suite pilot --variants all \
        --shard "${s}" --num-shards "${NUM_SHARDS}" \
        --max-active-qubits "${MAX_ACTIVE}" --threads 1 \
        --run-id "qrd-pilot-iitj-${SLURM_ARRAY_JOB_ID}" --out "${QRACE_DATA}" \
        || echo "== shard ${s} FAILED (exit $?)"
done
echo "== worker ${I} finished $(date)"
