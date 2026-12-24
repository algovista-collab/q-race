# Data card: Q-RACE Reliability Dataset (QRD)

**Version:** v1.0 (schema 1.0), 25 December 2026: QRD v1, deliverable D2.1 (Checkpoint 2).
Earlier versions: draft v0.2 (28 November 2026, D1.5 pilot).

## Summary

The QRD records how well each of 24 execution strategies ("arms") runs each benchmark circuit, in
simulation under five noise regimes and on IBM Quantum hardware. One row = one **evaluation**: one
circuit run with one arm at equal cost T0, under one noise variant (simulation) or in one QPU job
(hardware). Every circuit has observables with exactly known ideal values, so the error of every row
is measured, not estimated.

| Part | Rows | Circuits | Produced by |
|---|---|---|---|
| Pilot simulation (D1.5) | 16,080 | 67 | `qrace-data run --suite pilot`, IIT Jodhpur HPC, 30 Nov 2026 |
| **QRD v1 simulation, training families F1–F6 (D2.1)** | **74,988** | **315** | `qrace-data run --suite full --variants all --include-heldout`, IIT Jodhpur HPC, 21–24 Dec 2026 |
| **QRD v1 simulation, held-out F7/F8 (sealed)** | **35,760** | 149 | same run, written to `sealed_heldout/` |
| Hardware, P1 (ibm_marrakesh) | 464 | 26 | pilot 80 + oracle batch 1 384 |
| Hardware, P2 (ibm_kingston) | 912 so far | 38 | oracle batch 2 768 + B4 calibration 144; batch-1 rerun and drift repeats to follow |

QRD v1 in total: **110,748 simulated rows** (planned ≈ 112k).

## Schema (version 1.0)

Defined in code: `qrace.data.COLUMNS`; every file is checked by `qrace.data.validate`.

| Group | Columns |
|---|---|
| Provenance | `schema_version`, `run_id`, `git_sha`, `qrace_version`, `timestamp`, `seed` |
| Circuit | `circuit_id`, `family`, `variant` (circuit sub-type, e.g. `qaoa-p1`), `split` (train / heldout), `n_qubits`, `twin_of`, `twin_kind` (none / abstract / isa) |
| Execution | `arm_id`, `layout`, `suppression`, `mitigation`, `backend`, `regime` (noise variant: A … E, A-drift … E-drift, hw), `sim_method`, `calib_snapshot_id`, `job_id` |
| Cost | `shots_total` (every shot run, incl. TREX calibration), `qpu_seconds` (hardware, from `job.usage()`), `wall_seconds` |
| Measurement | `observables`, `ideal`, `estimate`, `std_err` (lists, one entry per observable) |
| Target | `mse` = mean over observables of (estimate − ideal)² (`inf` if an estimate is not finite); `y` = log10(clip(mse, 1e-12, 4)); `n_nonfinite` counts non-finite estimates (e.g. a diverging ZNE fit) |
| Features | `f_*`: 37 features from `qrace.features` (arm, circuit, timing, hardware, physics). The D1.5 pilot stores an earlier 42-feature set (see `docs/cp1/pilot/README.md`). |

The schema version and column descriptions are stored in the metadata of every Parquet file.

## QRD v1 (D2.1)

### Run

| Item | Value |
|---|---|
| Run ID | `qrd-v1-iitj` |
| Code | tag `v0.2.0` = commit `f483a72` (rows: `git_sha = v0.2.0-d2.1@f483a72`, `qrace_version = 0.1.0`; see Provenance) |
| Environment | Python 3.12, qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1 (`requirements.lock`) |
| Compute | IIT Jodhpur HPC (Slurm), one task = one circuit × one noise variant × 24 arms; 6,400 tasks; up to 160 single-threaded simulations at once |
| Dates | 21 Dec 2026 13:39 UTC – 24 Dec 2026 (last rows 24 Dec) |
| CPU time | 6,934 CPU-hours in total (4,248 of them for the training rows); 225 s per row on average |
| Scripts | `slurm/iitj/d21/` (`10_plan_and_test.sh`, `11_workers.sh`, `11b_workers2.sh`, `13_finalize.sh`) |

The cost was 57 % above the plan (4,429 CPU-hours): the full suite's 10–12-qubit circuits are deeper
than the pilot's, and two simulations shared each core. Mean task time at 10 qubits was ≈ 2.9 h; the
12-qubit F8 (phase estimation) tasks took 9.8 h on average (max 13.5 h).

### Contents

**Training rows (F1–F6): 74,988 rows, 315 circuits, 3,138 files, all 10 noise variants.**

| Family | Circuits | Rows |
|---|---|---|
| F1 GHZ / graph states | 45 | 10,800 |
| F2 random Clifford | 45 | 10,800 |
| F3 mirror circuits | 45 | 10,800 |
| F4 QAOA | 66 | 15,228 |
| F5 hardware-efficient ansatz | 69 | 16,560 |
| F6 Clifford twins | 45 | 10,800 |

| Width (qubits) | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|
| Rows | 14,400 | 14,400 | 14,400 | 13,920 | 13,548 | 4,320 |

Each noise variant has 7,488–7,512 rows (A, B, C, D, E and their drift twins).

**Held-out rows (F7 Ising, F8 phase estimation): 35,760 rows in 1,490 files** (= 1,490 tasks × 24 arms,
complete). Counted from Parquet metadata only; no held-out value has been read (see Held-out discipline).

### Width rule and skipped evaluations

Simulation is limited to **14 active qubits after transpilation** (`--max-active-qubits 14`). A layout
whose transpiled circuit is wider is skipped with a logged reason; the other layout of the same circuit
still runs. This removes:

* all circuits wider than 14 qubits (F1–F3, F5–F7 at 16–30 qubits): hardware-only by design;
* some **F4 QAOA** circuits of 12–14 qubits, where routing adds qubits (15–17 active). Because the
  noise variant changes the calibration and therefore the chosen layout and routing, the skip can
  depend on the variant:
  * no rows at all: `F4-qaoa-p1-n12-s0074`, `F4-qaoa-p1-n14-s0005`, `F4-qaoa-p1-n14-s0061`;
  * some variants missing or with one layout only: `F4-qaoa-p1-n14-s0075`, `F4-qaoa-p2-n12-s0053`,
    `F4-qaoa-p2-n14-s0012`, `F4-qaoa-p2-n14-s0026`, `F4-qaoa-p2-n14-s0040`.

Against the plan (3,180 training tasks × 24 = 76,320 rows), 42 tasks have no rows and 27 have 12 rows
(one layout): 1,332 rows fewer. Every skip is listed in `run_info.json` (369 distinct circuit × layout ×
width entries). Users of the data should not assume 24 arms for every (circuit, variant): 3,111 of
3,138 have all 24.

### Quality checks (24–25 Dec 2026)

* `qrace-data validate`: OK, 74,988 rows, 315 circuits, 10 noise variants.
* All 6,400 tasks finished (`missing.txt` empty).
* No duplicate (circuit, variant, arm); no non-finite estimates (`n_nonfinite = 0` everywhere).
* `y` from −5.89 to −0.40 (mean −2.80, s.d. 0.68).
* SHA-256 of every Parquet file in `CHECKSUMS.sha256` (4,628 files: 3,138 training + 1,490 sealed);
  the 3,138 training checksums were verified after download.
* Failures during the run: 78 held-out F8 (phase estimation) tasks, mostly 12-qubit, ran out of memory
  when two simulations shared 2 GB. They left no rows; they were rerun from scratch at 6 GB and all
  completed (the duplicate check above covers them). No training task failed.

### First look: simulated H1 (training rows, per noise variant)

Regret in decades of MSE of the best fixed arm, relative to each circuit's best arm. The plain regret is
biased upward by shot noise; the cross-fitted regret (arm chosen on one pseudo-replicate, scored on
another) is the shot-noise-aware number. From `results/d2_1_qrd_v1/heatmaps/`.

| Variant | Circuits (all 24 arms) | Distinct best arms | Best fixed arm | Plain regret [95% CI] | B1 regret | Cross-fitted regret [95% CI] |
|---|---|---|---|---|---|---|
| A | 311 | 24 | `L-std\|S2\|M2` | 0.74 [0.67, 0.76] | 0.77 | 0.36 [0.33, 0.41] |
| A-drift | 311 | 24 | `L-na\|S0\|M1` | 0.73 [0.67, 0.76] | 0.76 | 0.33 [0.29, 0.37] |
| B | 311 | 23 | `L-std\|S2\|M2` | 0.62 [0.56, 0.66] | 0.90 | 0.45 [0.42, 0.49] |
| B-drift | 312 | 23 | `L-std\|S3\|M2` | 0.63 [0.57, 0.67] | 0.89 | 0.42 [0.38, 0.46] |
| C | 312 | 23 | `L-na\|S0\|M1` | 0.63 [0.58, 0.68] | 0.69 | 0.28 [0.24, 0.31] |
| C-drift | 312 | 24 | `L-na\|S1\|M1` | 0.63 [0.57, 0.68] | 0.66 | 0.27 [0.23, 0.31] |
| D | 310 | 24 | `L-na\|S2\|M2` | 0.68 [0.62, 0.73] | 0.83 | 0.38 [0.34, 0.42] |
| D-drift | 310 | 24 | `L-na\|S2\|M2` | 0.69 [0.64, 0.73] | 0.88 | 0.38 [0.34, 0.43] |
| E | 311 | 24 | `L-na\|S3\|M2` | 0.72 [0.66, 0.75] | 0.76 | 0.36 [0.33, 0.40] |
| E-drift | 311 | 24 | `L-na\|S2\|M2` | 0.72 [0.66, 0.74] | 0.73 | 0.35 [0.32, 0.39] |

In every variant 23–24 of the 24 arms are best for some circuit, and the cross-fitted regret of the best
fixed arm (0.27–0.45) is of the same size as on hardware (ibm_kingston, 32 circuits: 0.32 [0.24, 0.41]).
The best fixed arm itself changes with the noise variant. These are descriptive; the model results with
confidence intervals are D2.4.

### Files

```
data/qrd_v1/
  train/shard-NNNNN-of-06400/<circuit_id>__<variant>.parquet     3,138 files
  sealed_heldout/shard-NNNNN-of-06400/...                        1,490 files (do not open before the freeze)
  logs/shard-NNNNN-of-06400.json                                 6,400 task logs (time, rows, skips)
  plan/                                                          task order, number of shards
results/d2_1_qrd_v1/
  summary.md, run_info.json, validate.txt, missing.txt, CHECKSUMS.sha256, heatmaps/
```

Archive: `qrace_d2_1_qrd_v1.tar.gz`, 81.7 MB, SHA-256
`3d8ba6b00938ffa98303fbf24a0f42fafa831dfe3ac9ea62578d598c6dd757ab` (`CHECKSUMS.sha256`:
`a97b10dbd029680c8f6caf3065a88b4806836321b1f441d812470b9e78506fb3`). Too large for git: kept on the
IIT Jodhpur HPC (`/scratch/data/m25iqt013/qrace/`) and with the lead; released on Zenodo at D3.4.
To check a copy: `cd data/qrd_v1 && sha256sum -c ../../results/d2_1_qrd_v1/CHECKSUMS.sha256`
(the sealed entries fail if `sealed_heldout/` was not extracted; that is expected).

### Provenance

* The run started from tag `v0.2.0-d2.1` (commit `f483a72`). The tag was later re-pushed as `v0.2.0`
  with the version bumped to 0.2.0; the simulation code is identical (checked file by file), so the rows
  carry `qrace_version = 0.1.0` and `git_sha = v0.2.0-d2.1@f483a72`. Both labels mean tag `v0.2.0`.
* Simulation calibration is the `FakeMarrakesh` snapshot. ibm_marrakesh was retired on 15 Dec 2026 and
  hardware from P2 on runs on **ibm_kingston** (QPU A). Both are IBM Heron r2 devices; the sim-to-real gap,
  including the change of device, is what the Stage-2 hardware correction learns (H3).

## Simulation

* **Calibration:** IBM Heron fake backend `FakeMarrakesh` (qiskit-ibm-runtime 0.52.1). Each noise regime
  changes this calibration in a documented, seeded way (`qrace.noise`).
* **Regimes:** A calibration-faithful, B coherent (CZ over-rotation 0.05 rad, 20 kHz static ZZ), C readout × 3,
  D T1/T2 × 0.5 with coherent idle Z drift (10 kHz scale), E log-normal hot spots (σ = 0.5); each with a
  drift variant (rates × U(0.8, 1.2)). See `docs/SIMULATION.md`.
* **Simulator:** qiskit-aer 0.18.4, statevector (quantum trajectories), through the same client-side
  Estimator code that runs on hardware. Idle windows are padded with delays for every arm, so idle noise
  is charged equally with and without DD.
* **Width limit:** at most **14 active qubits** after transpilation (see Width rule above).

## Hardware

* Backends: ibm_marrakesh (P1, 4 Dec 2026; retired 15 Dec 2026) and **ibm_kingston** (QPU A from P2 on),
  in Arpitha's allocation (170 minutes). Fractional gates off.
* Every row has a `job_id` and a `calib_snapshot_id`; snapshots are stored in `qpu/snapshots/`.
* Jobs are grouped by (arm, number of measurement bases); TREX calibration shots are shared within a job
  and apportioned in `shots_total`; QPU seconds are apportioned per circuit.
* Every QPU run is a manifest approved by the lead before submission; usage is logged in `qpu/QPU_LOG.csv`.

## Held-out discipline

Rows of F7 and F8 are written only to `sealed_heldout/`. `qrace.data.load_dataset` does not read them
unless `unseal=True` *and* the freeze tag `v1.0-frozen` exists. The D2.1 finalize step counted them from
Parquet metadata only, and the downloaded copy was checked without extracting them.

## Known limitations

* Noise regimes are models; hardware is the final judge (Project Guide §8).
* Simulation uses the calibration of a retired device (ibm_marrakesh); hardware is ibm_kingston.
* 14-qubit F4 QAOA is under-represented (routing pushes several circuits past the width limit).
* In qiskit-aer 0.18.4, statevector trajectories with noise do not change with `seed_simulator`
  (checked 28 Nov 2026); repeated simulations of the same (circuit, arm, regime) are therefore not
  independent replicates. Each row is simulated once; replicate studies use the density-matrix method.
* Aer's shot branching is disabled: it gave biased expectation values with these noise models.

## Licence and access

Code: Apache-2.0. Data: to be released with a Zenodo DOI (D3.4) under CC BY 4.0 (to be confirmed by the
lead). IBM job IDs are published; account details are not.
