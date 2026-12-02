# D1.5: pilot simulation dataset

* **Goal:** ≥ 10k schema-valid rows; seconds per row measured on HPC.
* **Command:** `sbatch slurm/qrd_pilot.sbatch` (or locally `qrace-data run --suite pilot --variants all --shard K --num-shards N --out data/qrd_pilot`).
* **Check:** `qrace-data validate data/qrd_pilot` and `qrace-data summary data/qrd_pilot > experiments/d1_5_pilot_dataset/summary.md`.
* **Record here:** commit, date, number of rows, seconds per row (from `data/qrd_pilot/logs/*.json`), skipped circuits.
* A local sample (regime A, circuits ≤ 6 qubits) made on 28 Nov 2026 is in `docs/cp1/sim_sample/`.
