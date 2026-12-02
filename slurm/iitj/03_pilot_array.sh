#!/bin/bash
#SBATCH --job-name=qrace_pilot            # Job name
#SBATCH --partition=small                 # Partition name
#SBATCH --nodes=1                         # Run all processes on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=1                 # Number of CPU cores per task
#SBATCH --mem=3gb                         # Total memory limit
#SBATCH --time=24:00:00                   # Time limit hrs:min:sec (per array task)
#SBATCH --array=1-519%40                  # shards 1..519 of 520 (shard 0 = step 02); at most 40 at once
#SBATCH --requeue                         # if a node fails, the task restarts and skips finished work
#SBATCH --output=/scratch/data/%u/qrace/logs/%x_%A_%a.log   # Standard output and error log

# Step 03: the D1.5 pilot dataset. 104 training circuits x 10 noise variants = 1,040 tasks
# (24 rows each) in 520 shards of 2 tasks. Every finished task is saved at once, so a
# restarted shard continues where it stopped.
set -euo pipefail
export OMP_NUM_THREADS=1
source "/scratch/data/${USER}/qrace/q-race-main/slurm/iitj/config.sh"
activate_qrace
cd "${QRACE_REPO}"
NUM_SHARDS="${NUM_SHARDS:-520}"
MAX_ACTIVE="${MAX_ACTIVE:-14}"

qrace-data run --suite pilot --variants all \
    --shard "${SLURM_ARRAY_TASK_ID}" --num-shards "${NUM_SHARDS}" \
    --max-active-qubits "${MAX_ACTIVE}" --threads 1 \
    --run-id "qrd-pilot-iitj-${SLURM_ARRAY_JOB_ID}" --out "${QRACE_DATA}"
