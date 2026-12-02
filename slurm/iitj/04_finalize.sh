#!/bin/bash
#SBATCH --job-name=qrace_finalize         # Job name
#SBATCH --partition=small                 # Partition name
#SBATCH --nodes=1                         # Run all processes on a single node
#SBATCH --ntasks=1                        # Run a single task
#SBATCH --cpus-per-task=2                 # Number of CPU cores per task
#SBATCH --mem=6gb                         # Total memory limit
#SBATCH --time=02:00:00                   # Time limit hrs:min:sec
#SBATCH --output=/scratch/data/%u/qrace/logs/%x_%j.log   # Standard output and error log

# Step 04: check every row, summarise, make one heatmap per noise variant, pack the results.
set -euo pipefail
export OMP_NUM_THREADS=1
source "/scratch/data/${USER}/qrace/q-race-main/slurm/iitj/config.sh"
activate_qrace
cd "${QRACE_REPO}"
OUT="${QRACE_RESULTS}/d1_5_pilot"
mkdir -p "${OUT}"

qrace-data validate "${QRACE_DATA}" | tee "${OUT}/validate.txt"
qrace-data summary  "${QRACE_DATA}" | tee "${OUT}/summary.md"

python - "${QRACE_DATA}" "${OUT}" <<'PY'
import glob, json, sys
logs = [json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/logs/*.json")]
rows = sum(l["rows"] for l in logs)
secs = sum(l["elapsed_seconds"] for l in logs)
skipped = sorted({(s["circuit_id"], s["layout"], s.get("active_qubits")) for l in logs for s in l["skipped"]})
info = {"shards_finished": len(logs), "rows": rows, "cpu_hours": round(secs / 3600, 2),
        "seconds_per_row": round(secs / rows, 2) if rows else None,
        "skipped_layouts": len(skipped)}
json.dump({**info, "skipped": skipped}, open(f"{sys.argv[2]}/run_info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
PY

for REG in A B C D E A-drift B-drift C-drift D-drift E-drift; do
    if qrace-eval heatmap --data "${QRACE_DATA}" --regime "${REG}" --out "${OUT}/heatmaps" --crossfit 200 \
        --title "Q-RACE pilot: regret per circuit and arm (SIMULATION, noise variant ${REG})" > /dev/null 2>&1; then
        echo "heatmap ${REG}: done"
    else
        echo "heatmap ${REG}: not enough complete circuits yet (needs >= 2 circuits with all 24 arms)"
    fi
done

cd "${QRACE_ROOT}"
tar -czf "${QRACE_RESULTS}/qrace_d1_5_pilot_results.tar.gz" -C "${QRACE_ROOT}" \
    data/qrd_pilot results/d1_5_pilot
ls -la "${QRACE_RESULTS}/qrace_d1_5_pilot_results.tar.gz"
echo "== done: download ${QRACE_RESULTS}/qrace_d1_5_pilot_results.tar.gz"
