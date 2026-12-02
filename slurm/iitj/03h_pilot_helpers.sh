#!/bin/bash
#SBATCH --job-name=qrace_helper           # Job name
#SBATCH --partition=medium                # Partition name
#SBATCH --nodes=1                         # Run all processes on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=1                 # Number of CPU cores per task
#SBATCH --mem=3gb                         # Total memory limit
#SBATCH --time=1-00:00:00                 # Time limit days-hrs:min:sec (per helper)
#SBATCH --array=0-18                      # H helpers
#SBATCH --output=/scratch/data/%u/qrace/logs/%x_%A_%a.log   # Standard output and error log

# Helpers for slow pilot workers: take the not-yet-started slices of the workers listed in SLOW,
# starting from their LAST slice and working backwards, while the original workers move forward.
# A slice that is already finished is skipped at once (shard log exists); finished tasks are skipped.
set -uo pipefail
export OMP_NUM_THREADS=1
source "/scratch/data/${USER}/qrace/q-race-main/slurm/iitj/config.sh"
activate_qrace
cd "${QRACE_REPO}"
NUM_SHARDS="${NUM_SHARDS:-520}"
MAX_ACTIVE="${MAX_ACTIVE:-14}"
W_OLD="${W_OLD:-40}"
SLOW="${SLOW:-2,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28}"
FROM_SLICE="${FROM_SLICE:-5}"
H="${HELPERS:-$SLURM_ARRAY_TASK_COUNT}"
h=$(( SLURM_ARRAY_TASK_ID - ${TASK_MIN:-$SLURM_ARRAY_TASK_MIN} ))

LIST=()
for (( j = (NUM_SHARDS - 2) / W_OLD + 1; j >= FROM_SLICE; j-- )); do
    for w in ${SLOW//,/ }; do
        s=$(( 1 + w + W_OLD * (j - 1) ))
        (( s < NUM_SHARDS )) && LIST+=("$s")
    done
done
echo "== helper ${h} of ${H}, $(hostname), $(date); ${#LIST[@]} slices in the shared list"

for (( k = h; k < ${#LIST[@]}; k += H )); do
    s="${LIST[$k]}"
    echo "== shard ${s} start $(date +%T)"
    qrace-data run --suite pilot --variants all \
        --shard "${s}" --num-shards "${NUM_SHARDS}" \
        --max-active-qubits "${MAX_ACTIVE}" --threads 1 \
        --run-id "qrd-pilot-iitj-${SLURM_ARRAY_JOB_ID}" --out "${QRACE_DATA}" \
        || echo "== shard ${s} FAILED (exit $?)"
done
echo "== helper ${h} finished $(date)"
