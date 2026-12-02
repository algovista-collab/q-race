#!/bin/bash
#SBATCH --job-name=qrace_test_shard       # Job name
#SBATCH --partition=small                 # Partition name
#SBATCH --nodes=1                         # Run all processes on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=1                 # Number of CPU cores per task
#SBATCH --mem=3gb                         # Total memory limit
#SBATCH --time=04:00:00                   # Time limit hrs:min:sec
#SBATCH --output=/scratch/data/%u/qrace/logs/%x_%j.log   # Standard output and error log

# Step 02: the plan, then shard 0 of the pilot (2 tasks = up to 48 rows) to measure seconds per row.
# Shard 0 is part of the real pilot: the array job (03) skips it because it is already done.
set -euo pipefail
export OMP_NUM_THREADS=1
source "/scratch/data/${USER}/qrace/q-race-main/slurm/iitj/config.sh"
activate_qrace
cd "${QRACE_REPO}"
NUM_SHARDS="${NUM_SHARDS:-520}"
MAX_ACTIVE="${MAX_ACTIVE:-14}"

qrace-data plan --suite pilot --variants all --shards "${NUM_SHARDS}" --max-active-qubits "${MAX_ACTIVE}"
qrace-data run --suite pilot --variants all --shard 0 --num-shards "${NUM_SHARDS}" \
    --max-active-qubits "${MAX_ACTIVE}" --threads 1 \
    --run-id "qrd-pilot-iitj-${SLURM_JOB_ID}" --out "${QRACE_DATA}"
qrace-data validate "${QRACE_DATA}"
qrace-data summary "${QRACE_DATA}"
