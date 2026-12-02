# Simulation datasets on the IIT Jodhpur HPC (as run for D1.5, 29–30 Nov 2026)

This is the procedure that produced the D1.5 pilot (16,080 rows, 109 s per row, ≈ 486 CPU-hours;
results in [`docs/cp1/pilot/`](../../docs/cp1/pilot/README.md)). It follows the institute's HPC rules:

* **No computation on hpc-login.** On the login node: make folders, unzip, edit a line, `sbatch`,
  `squeue`, `sacct`, read logs. Installing, testing and simulating happen in batch jobs.
* **Batch files** are `.sh` files with the guide's `#SBATCH` header and `export OMP_NUM_THREADS=1`.
* **Nothing in the home folder:** code, environment, caches, data and logs live in
  `/scratch/data/<user>/qrace/`.
* **Offline:** Python 3.12 and the pinned packages are uploaded and installed without internet.

## Cluster rules we met (IITJ, Nov 2026)

| Rule | Consequence in these files |
|---|---|
| Partitions `small` (5 days, 3 nodes) and `medium` (10 days, 7 nodes); `test` is 4 h on 1 node | 00–04 use `small`; the long workers (`03w`, `03h`) use `medium`, which usually has more free CPUs |
| At most **3 GB per CPU** on `small` | 1 CPU → `--mem=3gb`; 2 CPUs → `--mem=6gb` |
| **One partition per job** (`small,medium` is refused) | choose one with `--partition=` on the `sbatch` line |
| A per-user cap on **submitted** jobs; every array element counts | a 519-element array is refused; use 40 workers (`03w`) that each run 13 shards |
| Users cannot extend a running job's time limit | ask for enough time up front (`--time=1-00:00:00` or more); finished tasks survive a timeout |

## Folder layout

```
/scratch/data/<user>/qrace/
├── bundle/          uploaded files (can be deleted after job 01)
├── q-race-main/     the repository; batch files in q-race-main/slurm/iitj/
├── python/  wheelhouse/  venv/     made by job 01 (keep for Phase 2)
├── data/qrd_pilot/  the dataset: train/<shard>/<task>.parquet and logs/<shard>.json
├── results/         summary, heatmaps, run_info.json, the download file (job 04)
├── logs/            one log per job
└── cache/           pip and matplotlib caches
```

## Files

| File | What it does | Resources |
|---|---|---|
| `config.sh` | paths, caches on scratch, provenance (`QRACE_GIT_SHA`), `activate_qrace` | – |
| `00_check_node.sh` | node, OS, glibc (≥ 2.28 needed), bundle, scratch use | 1 CPU, 2 GB, 5 min |
| `01_setup_env.sh` | unpack Python and wheels, create the venv offline, run the full test suite | 2 CPUs, 6 GB, 1 h |
| `02_test_shard.sh` | `qrace-data plan` and shard 0 as a timing test | 1 CPU, 3 GB, 4 h |
| `03w_pilot_workers.sh` | W workers; worker i runs shards 1+i, 1+i+W, … one after another | 1 CPU, 3 GB, 1 day each |
| `03h_pilot_helpers.sh` | helpers that take the **last** unstarted shards of slow workers (backwards) | 1 CPU, 3 GB, 1 day each |
| `03_pilot_array.sh` | one array element per shard: use only to rerun a few missing shards | 1 CPU, 3 GB, 1 day |
| `04_finalize.sh` | validate, summary, run_info, heatmaps + H1 numbers for 10 variants, pack results | 2 CPUs, 6 GB, 2 h |

Every finished task is saved at once (`train/<shard>/<circuit>__<variant>.parquet`), and a shard that
finished writes `logs/<shard>.json`. Anything restarted skips finished work, so cancelling, timeouts and
duplicates never lose data.

## Commands

**Laptop (PowerShell)**

```powershell
Get-FileHash E:\Downloads\qrace_wheelhouse_py312_linux.tar -Algorithm SHA256      # compare with SHA256SUMS.txt
ssh <user>@hpclogin.iitj.ac.in "mkdir -p /scratch/data/<user>/qrace/bundle /scratch/data/<user>/qrace/logs"
scp E:\Downloads\q-race_CP1_update.zip E:\Downloads\qrace_wheelhouse_py312_linux.tar "E:\Downloads\cpython-3.12.7+20241016-x86_64-unknown-linux-gnu-install_only.tar.gz" <user>@hpclogin.iitj.ac.in:/scratch/data/<user>/qrace/bundle/
```

**HPC login node**

```bash
cd /scratch/data/$USER/qrace
unzip -q bundle/q-race_CP1_update.zip -d .
sinfo -o "%P %a %l %D %c %m"                                 # partitions and limits

sbatch q-race-main/slurm/iitj/00_check_node.sh               # then: cat logs/qrace_check_<job>.log
sbatch q-race-main/slurm/iitj/01_setup_env.sh                # log must end: "... passed ... the environment is ready"
sbatch q-race-main/slurm/iitj/02_test_shard.sh               # log ends with "OK: ..." and seconds per row

W=40
sbatch --test-only --array=0-$((W-1)) q-race-main/slurm/iitj/03w_pilot_workers.sh
ARRAY=$(sbatch --parsable --array=0-$((W-1)) q-race-main/slurm/iitj/03w_pilot_workers.sh); echo $ARRAY
```

**Watching**

```bash
squeue -u $USER -h -t R | wc -l                              # running
ls data/qrd_pilot/train/*/*.parquet | wc -l                  # finished tasks
grep -h "FAILED\|Traceback" logs/qrace_pilot_*.log logs/qrace_helper_*.log | head     # must be empty
for f in logs/qrace_pilot_${ARRAY}_*.log; do echo "$(basename $f): $(grep -c '== shard .* start' $f)/13 | $(grep '== shard' $f | tail -n 1)"; done
```

**When some workers finish early and others are slow** (free CPUs, slow workers listed in `SLOW`):

```bash
sbatch --export=ALL,SLOW="9,10,11,12" --array=0-18 q-race-main/slurm/iitj/03h_pilot_helpers.sh
```

**When `squeue -u $USER` is empty**

```bash
missing=$(for s in $(seq 1 519); do f=$(printf "data/qrd_pilot/logs/shard-%05d-of-00520.json" $s); [ -f "$f" ] || echo -n "$s,"; done); echo "missing: ${missing%,}"
sbatch --partition=medium --array=${missing%,} q-race-main/slurm/iitj/03_pilot_array.sh   # only if something is missing
sbatch q-race-main/slurm/iitj/04_finalize.sh
cat results/d1_5_pilot/validate.txt results/d1_5_pilot/run_info.json
```

**Laptop:** `scp <user>@hpclogin.iitj.ac.in:/scratch/data/<user>/qrace/results/qrace_d1_5_pilot_results.tar.gz E:\Downloads\`

## Measured cost (D1.5 pilot)

| Active qubits | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|
| Seconds per row (1 core) | 1.5 | 2.4 | 8.8 | 49 | 287 | ≈ 1,000 |

Cost grows about 4× per two qubits, so the limit is **14 active qubits** (`MAX_ACTIVE` in 02/03\*). The
slowest task (14-qubit QAOA p=2, coherent-error regime B, 24 rows) took ≈ 20 hours, which is why the
workers ask for a day. A 16-qubit pilot would have cost ≈ 1,900 CPU-hours instead of ≈ 486.

For the full dataset (D2.1: ≈ 467 circuits that fit 14 active qubits, ≈ 112k rows) the same table gives
≈ 4,200 CPU-hours, about 4–5 days on 40 cores. Use `--suite full` and a new output folder, and plan the
shards so that the 12–14-qubit tasks are spread across workers.
