#!/bin/bash
#SBATCH --job-name=qrace_check            # Job name
#SBATCH --partition=small                 # Partition name
#SBATCH --nodes=1                         # Run all processes on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=1                 # Number of CPU cores per task
#SBATCH --mem=2gb                         # Total memory limit
#SBATCH --time=00:05:00                   # Time limit hrs:min:sec
#SBATCH --output=/scratch/data/%u/qrace/logs/%x_%j.log   # Standard output and error log

# Step 00: what does a compute node look like? (No installation, about 1 minute.)
export OMP_NUM_THREADS=1
source "/scratch/data/${USER}/qrace/q-race-main/slurm/iitj/config.sh"

echo "== node: $(hostname)   date: $(date)"
echo "== CPUs on node: $(nproc)   memory:"; free -g | head -2
echo "== operating system:"; cat /etc/os-release 2>/dev/null | head -3
echo "== glibc (must be >= 2.28 for the uploaded wheels):"; ldd --version | head -1
echo "== uploaded files in ${QRACE_ROOT}/bundle:"; ls -la "${QRACE_ROOT}/bundle" 2>/dev/null
echo "== scratch usage:"; du -sh "${QRACE_ROOT}" 2>/dev/null
echo "== internet from a compute node (information only; not needed):"
if curl -s -m 5 -o /dev/null https://pypi.org; then echo "yes"; else echo "no (fine: the install is offline)"; fi
echo "== done"
