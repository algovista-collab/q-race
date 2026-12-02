#!/bin/bash
#SBATCH --job-name=qrace_setup            # Job name
#SBATCH --partition=small                 # Partition name
#SBATCH --nodes=1                         # Run all processes on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=2                 # Number of CPU cores per task
#SBATCH --mem=6gb                         # Total memory limit
#SBATCH --time=01:00:00                   # Time limit hrs:min:sec
#SBATCH --output=/scratch/data/%u/qrace/logs/%x_%j.log   # Standard output and error log

# Step 01: unpack Python 3.12 and the wheels, create the environment OFFLINE, run the test suite.
# Everything heavy happens here, on a compute node, never on hpc-login.
set -euo pipefail
export OMP_NUM_THREADS=1
source "/scratch/data/${USER}/qrace/q-race-main/slurm/iitj/config.sh"
cd "${QRACE_ROOT}"

echo "== [1/5] Python 3.12 (standalone build)"
if [ ! -x "${QRACE_ROOT}/python/bin/python3.12" ]; then
    tar -xzf bundle/cpython-3.12*-x86_64-unknown-linux-gnu-install_only.tar.gz -C "${QRACE_ROOT}"
fi
"${QRACE_ROOT}/python/bin/python3.12" --version

echo "== [2/5] wheels"
if [ ! -d "${QRACE_ROOT}/wheelhouse" ]; then
    tar -xf bundle/qrace_wheelhouse_py312_linux.tar -C "${QRACE_ROOT}"
fi
echo "$(ls "${QRACE_ROOT}/wheelhouse" | wc -l) wheel files"

echo "== [3/5] virtual environment ${QRACE_VENV}"
if [ ! -f "${QRACE_VENV}/bin/activate" ]; then
    "${QRACE_ROOT}/python/bin/python3.12" -m venv "${QRACE_VENV}"
fi
activate_qrace
python -m pip install --no-index --find-links "${QRACE_ROOT}/wheelhouse" --upgrade pip
python -m pip install --no-index --find-links "${QRACE_ROOT}/wheelhouse" -r "${QRACE_REPO}/requirements.lock"
python -m pip install --no-index --find-links "${QRACE_ROOT}/wheelhouse" --no-deps -e "${QRACE_REPO}"
python -c "import qiskit, qiskit_aer, qiskit_ibm_runtime, qrace; print('qiskit', qiskit.__version__, '| aer', qiskit_aer.__version__, '| runtime', qiskit_ibm_runtime.__version__, '| qrace', qrace.__version__)"

echo "== [4/5] test suite (about 2-4 minutes)"
cd "${QRACE_REPO}"
python -m pytest -q -p no:cacheprovider

echo "== [5/5] done: the environment is ready ($(date))"
