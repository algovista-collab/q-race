#!/bin/bash
# Shared settings for the IIT Jodhpur HPC scripts (sourced by every job; do not submit this file).
# Everything lives under /scratch/data/<user>/qrace, never in the home folder (HPC rules).

export QRACE_ROOT="/scratch/data/${USER}/qrace"
export QRACE_REPO="${QRACE_ROOT}/q-race-main"
export QRACE_VENV="${QRACE_ROOT}/venv"
export QRACE_DATA="${QRACE_ROOT}/data/qrd_pilot"
export QRACE_RESULTS="${QRACE_ROOT}/results"
export QRACE_GIT_SHA="cp1-update-2026-11-29"      # provenance stored in every dataset row

# Keep every cache in scratch, not in the home folder.
export XDG_CACHE_HOME="${QRACE_ROOT}/cache"
export PIP_CACHE_DIR="${QRACE_ROOT}/cache/pip"
export MPLCONFIGDIR="${QRACE_ROOT}/cache/matplotlib"
export MPLBACKEND=Agg
export PYTHONNOUSERSITE=1

# One thread per task (the scheduler gives each task one core).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mkdir -p "${QRACE_ROOT}/logs" "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}" "${MPLCONFIGDIR}" "${QRACE_RESULTS}"

activate_qrace() {
    if [ ! -f "${QRACE_VENV}/bin/activate" ]; then
        echo "ERROR: ${QRACE_VENV} does not exist. Run 01_setup_env.sh first." >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${QRACE_VENV}/bin/activate"
}
