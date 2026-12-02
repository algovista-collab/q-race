#!/bin/bash
# D1.5 pilot simulation dataset on the institute HPC: 1,040 tasks in 200 array shards.
#
#   cd q-race && sbatch slurm/qrd_pilot.sbatch
#   # afterwards:  qrace-data validate data/qrd_pilot && qrace-data summary data/qrd_pilot
#
# Adjust partition/account/module lines to the cluster. Each array task uses one core and
# resumes where it stopped if it is restarted (finished tasks are skipped).
#SBATCH --job-name=qrd-pilot
#SBATCH --array=0-199
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/qrd-pilot-%A_%a.out
#SBATCH --requeue

set -euo pipefail
mkdir -p logs
# module load python/3.12        # if the cluster uses environment modules
source "${QRACE_VENV:-$HOME/venvs/qrace}/bin/activate"   # created with: pip install -r requirements.lock && pip install -e . --no-deps

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
qrace-data run \
  --suite pilot --variants all \
  --shard "${SLURM_ARRAY_TASK_ID}" --num-shards 200 \
  --threads 1 \
  --run-id "qrd-pilot-${SLURM_ARRAY_JOB_ID}" \
  --out "${QRD_OUT:-data/qrd_pilot}"
