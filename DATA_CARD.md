# Data card: Q-RACE Reliability Dataset (QRD). Draft, completed for D2.1.

**Version:** draft v0.2 (schema 1.0), 28 November 2026. Completed with final counts and checksums for
D2.1 (QRD v1) at Checkpoint 2.

## Summary

The QRD records how well each of 24 execution strategies ("arms") runs each benchmark circuit, in
simulation under five noise regimes and on IBM Quantum hardware. One row = one **evaluation**: one
circuit run with one arm at equal cost T0, under one noise variant (simulation) or in one QPU job
(hardware). Every circuit has observables with exactly known ideal values, so the error of every row
is measured, not estimated.

| Part | Rows (planned) | Produced by |
|---|---|---|
| Pilot simulation (D1.5) | ≥ 10,000 | `qrace-data run --suite pilot` on the institute HPC |
| Full simulation, QRD v1 (D2.1) | ≈ 120–150k (training families); held-out F7/F8 in a sealed file | `qrace-data run --suite full --include-heldout` |
| Hardware (D1.6, D2.2, D3.x) | ≈ 3,360 evaluations | `qrace-qpu submit` / `collect` |

## Schema (version 1.0)

Defined in code: `qrace.data.COLUMNS`; every file is checked by `qrace.data.validate`.

| Group | Columns |
|---|---|
| Provenance | `schema_version`, `run_id`, `git_sha`, `qrace_version`, `timestamp`, `seed` |
| Circuit | `circuit_id`, `family`, `variant`, `split` (train / heldout), `n_qubits`, `twin_of`, `twin_kind` (none / abstract / isa) |
| Execution | `arm_id`, `layout`, `suppression`, `mitigation`, `backend`, `regime` (A … E, A-drift … E-drift, hw), `sim_method`, `calib_snapshot_id`, `job_id` |
| Cost | `shots_total` (every shot run, incl. TREX calibration), `qpu_seconds` (hardware, from `job.usage()`), `wall_seconds` |
| Measurement | `observables`, `ideal`, `estimate`, `std_err` (lists, one entry per observable) |
| Target | `mse` = mean over observables of (estimate − ideal)² (`inf` if an estimate is not finite); `y` = log10(clip(mse, 1e-12, 4)); `n_nonfinite` counts non-finite estimates (e.g. a diverging ZNE fit) |
| Features | `f_*`: 37 features from `qrace.features` (arm, circuit, timing, hardware, physics). The D1.5 pilot stores an earlier 42-feature set (see `docs/cp1/pilot/README.md`). |

The schema version and column descriptions are stored in the metadata of every Parquet file.

## Simulation

* **Calibration:** IBM Heron fake backend `FakeMarrakesh` (qiskit-ibm-runtime 0.52.1). Each noise regime
  changes this calibration in a documented, seeded way (`qrace.noise`).
* **Regimes:** A calibration-faithful, B coherent (CZ over-rotation 0.05 rad, 20 kHz static ZZ), C readout × 3,
  D T1/T2 × 0.5 with coherent idle Z drift (10 kHz scale), E log-normal hot spots (σ = 0.5); each with a
  drift variant (rates × U(0.8, 1.2)). See `docs/SIMULATION.md`.
* **Simulator:** qiskit-aer 0.18.4, statevector (quantum trajectories), through the same client-side
  Estimator code that runs on hardware. Idle windows are padded with delays for every arm, so idle noise
  is charged equally with and without DD.
* **Width limit:** datasets are built with at most **14 active qubits** after transpilation
  (`--max-active-qubits 14`; the code allows up to 16). Measured cost grows ≈ 4× per two qubits
  (D1.5 pilot: 287 s per row at 12 qubits, ≈ 1,000 s at 14). Wider circuits are hardware-only.

## Hardware

* Backend(s): IBM Heron QPU(s) in Arpitha's allocation (120 minutes). Fractional gates off.
* Every row has a `job_id` and a `calib_snapshot_id`; snapshots are stored in `qpu/snapshots/`.
* Jobs are grouped by (arm, number of measurement bases); TREX calibration shots are shared within a job
  and apportioned in `shots_total`; QPU seconds are apportioned per circuit.

## Held-out discipline

Rows of F7 and F8 are written only to `sealed_heldout/`. `qrace.data.load_dataset` does not read them
unless `unseal=True` *and* the freeze tag `v1.0-frozen` exists.

## Known limitations

* Noise regimes are models; hardware is the final judge (Project Guide §8).
* In qiskit-aer 0.18.4, statevector trajectories with noise do not change with `seed_simulator`
  (checked 28 Nov 2026); repeated simulations of the same (circuit, arm, regime) are therefore not
  independent replicates. Each row is simulated once; replicate studies use the density-matrix method.
* Aer's shot branching is disabled: it gave biased expectation values with these noise models.

## Licence and access

Code: Apache-2.0. Data: to be released with a Zenodo DOI (D3.4) under CC BY 4.0 (to be confirmed by the
lead). IBM job IDs are published; account details are not.
