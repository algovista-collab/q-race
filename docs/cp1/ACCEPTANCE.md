# Checkpoint 1: acceptance evidence (D1.1–D1.8)

This file records how each "done when…" condition of the Checkpoint-1 deliverables
was checked. Laptop and CI results come from the project log (`LOG.md`); *local*
numbers come from a clean Linux machine (25 November 2026, after the F7 update).

## D1.1 Repository, CI, README, licence, pinned environment

**Done when:** CI is green; a fresh clone installs in < 15 min.

| Check | Evidence | Result |
|---|---|---|
| Package skeleton | `src/qrace` (src layout), `pyproject.toml`, console script `qrace-bench`; planned modules (`arms`, `run`, `features`, `noise`, `data`, `models`, `select`, `eval`) present as documented stubs with import tests | ✅ |
| Pinned environment | `requirements.lock`: universal lock from `uv pip compile` (Python 3.11 and 3.12, Linux/macOS/Windows) | ✅ |
| Fresh clone install, Windows laptop | Python 3.12, `pip install -r requirements.lock`: 2 min 47 s (limit 15 min); repeated on a second Windows laptop | ✅ |
| Fresh install, no cache (*local*) | Linux, Python 3.12: 84 s | ✅ |
| CI | `.github/workflows/ci.yml`: tests on Ubuntu (Python 3.11, 3.12) and Windows (Python 3.12) | ✅ green · ☐ add run link |
| HPC | same `requirements.lock` on the institute cluster | ☐ add HPC run log |
| README and licence | install instructions, repository layout; Apache-2.0 (`LICENSE`, declared in `pyproject.toml`) | ✅ |
| Hygiene | `.gitignore` blocks IBM tokens (`.env`, `qiskit-ibm.json`); drafts of `DATA_CARD.md` and `PREREGISTRATION.md` | ✅ |

## D1.2 Benchmark suite F1–F8 with Clifford twins and exact ideal values

**Done when:** tests confirm ideal values against a state vector for ≤ 10 qubits.

| Check | Evidence | Result |
|---|---|---|
| Eight families implemented | `qrace.bench.families`: F1–F8 with every variant and parameter value used by the suite grids (41 settings) | ✅ |
| Exact ideal values | stabilizer (F1, F2, F6, twins), state vector (F4, F5, F7, F8), analytic (F3) | ✅ |
| **Acceptance test** (*local*) | `tests/test_ideal_values.py`: **985 tests**. All 41 family settings × n ∈ {4, 6, 8, 10} (even n only where required) × 3 seeds, for the circuits and for their Clifford twins, against an independent dense state vector, tolerance 10⁻⁹ | ✅ 985/985 pass |
| Pilot suite re-verification (*local*) | `qrace-bench verify`: 61 instances with n ≤ 10, 455 observables, max deviation 1.4 × 10⁻¹⁴ | ✅ |
| Clifford twins | same instruction count, same two-qubit gates on the same qubits, same barriers; Clifford by construction; ≥ 1 observable with ideal ±1 (`tests/test_twins.py`) | ✅ |
| Wide circuits | 30-qubit F1, F2, F6 via the stabilizer route; F3 analytic values match the state vector at 16 qubits (`tests/test_wide.py`) | ✅ |
| F7 regimes | three tilted-field regimes (angles of the AI-QEM Ising benchmarks) plus the pure transverse-field Ising regime; all four appear in the pilot suite (`tests/test_families.py`, `tests/test_suite.py`) | ✅ |
| Determinism | pilot `circuits.qpy` SHA-256 `17b4dfd911c691a0…`, identical across repeated runs and across Python 3.11 and 3.12 | ✅ |
| Held-out discipline | F7, F8 (and their twins) carry `split = "heldout"` (tested) | ✅ |
| Whole test suite (*local*) | 1,310 passed, 1 skipped (by design), Python 3.11 and 3.12 | ✅ |

## D1.3 Arm adapter: 24 arms, equal-cost shot accounting, ISA twins

**Done when:** 24 arms run on a fake Heron backend; mitigation verifiably changes results; tests show the
ISA twin keeps the layout, two-qubit gates and duration of its source.

| Check | Evidence | Result |
|---|---|---|
| 24 arms run on `FakeMarrakesh` | `tests/test_run.py::test_every_arm_runs` (GHZ-4, all 24 arms) | ✅ |
| Mitigation changes results | `tests/test_run.py::test_mitigation_changes_results` (M1, M2 vs M0) | ✅ |
| Equal cost, counted in executed shots | `tests/test_run.py::test_equal_cost_in_executed_shots` (every shot the simulator runs, incl. TREX calibration) | ✅ |
| L-na never worse than L-std (ESP) | `tests/test_run.py::test_l_na_is_never_worse_than_l_std` | ✅ |
| ISA twin keeps layout, 2q gates, pulses, duration; is Clifford | `tests/test_isa_twin.py` (F4, F5, F7, F8 × both layouts) | ✅ |
| ISA-twin observables and exact ideal values (Guide §4, step 3) | `qrace.probes`; `tests/test_probes.py` (ideal values = state vector; ±1 signal observables; chip mapping; runs through the Estimator) | ✅ |

## D1.4 Feature extractor v1

**Done when:** features computed for every circuit-arm pair; unit-tested. Implemented by Arpitha (30 Nov).

| Check | Evidence | Result |
|---|---|---|
| 37 features: arm (one-hot layout / suppression / mitigation, shots per circuit), circuit, timing, hardware, physics; computed after transpiling with the arm's layout | `qrace.features.extract_features`, `features_for_all_arms` (2 transpilations for 24 arms); every QRD row | ✅ |
| Every circuit-arm pair | `tests/test_feature.py::test_features_for_every_circuit_arm_pair`, `test_extract_features_matches_all_arms` | ✅ |
| ASAP schedule matches Qiskit's `estimate_duration`; idle windows positive | `test_schedule_matches_qiskit_duration`, `test_idle_windows_are_positive` | ✅ |
| Hardware features match the calibration; ZNE variance amplification 15.7 for factors (1, 3, 5) | `test_hardware_features_match_the_calibration`, `test_zne_variance_amplification_for_1_3_5` | ✅ |
| Used by the dataset and QPU code (`qrace.pipeline`, `qrace.qpu`) | `tests/test_pipeline.py::test_evaluate_task_produces_valid_rows` (every row carries the full feature set) | ✅ |

Note: the D1.5 pilot (29–30 Nov) was produced before this extractor was merged and stores an earlier
42-feature set (same groups, different names); see [`pilot/README.md`](pilot/README.md). Rows from now on carry
these 37 features.

## D1.5 Noise regimes A–E and pilot simulation dataset

**Done when:** schema-valid Parquet; seconds per row measured on HPC.

| Check | Evidence | Result |
|---|---|---|
| Regimes A–E and drift variants (10 noise variants) | `qrace.noise`; `tests/test_noise.py` (C triples readout, D halves T1/T2, E hot spots reproducible, drift within ±20 %) | ✅ |
| Idle noise charged to every arm; DD refocuses coherent drift (D) but not Markovian decay (A) | `test_idle_noise_hits_every_arm_and_dd_refocuses_drift` | ✅ |
| Simulation unbiased against the exact density-matrix method | `test_statevector_trajectories_agree_with_the_exact_density_matrix` (Aer shot branching failed this and is disabled) | ✅ |
| QRD contract (schema 1.0), validation, sealed held-out split | `qrace.data`; `tests/test_data.py` | ✅ |
| Pipeline and CLI with per-task checkpoints; SLURM job array | `qrace.pipeline`, `slurm/qrd_pilot.sbatch`; `tests/test_pipeline.py` | ✅ |
| Local sample (regime A, 26 training circuits with ≤ 6 qubits, 24 arms; 2-core cloud machine): 624 schema-valid rows, 2.2–2.5 s per row (one thread per process) | [`sim_sample/`](sim_sample/) (data, summary, shard logs) | ✅ |
| Finding: exponential ZNE (M2) returned non-finite estimates in 42 of 208 M2 rows (observables with ideal value ≈ 0); `y` is capped at log10(4) and `n_nonfinite` records it | `qrace.data.MSE_CAP`; `tests/test_data.py::test_unphysical_estimates_are_capped` | ✅ · resolved 4 Dec 2026: `arms.py` uses `("exponential", "linear")` (linear fit when the exponential fit fails); confirmed by the lead; locked by `tests/test_arms.py::test_zne_uses_exponential_with_linear_fallback`. GHZ-4 check (regime A, 8 M2 arms): exponential only 5/8 at the cap, fallback 0/8. The D1.5 pilot ran with exponential only. |
| **Pilot dataset ≥ 10k rows on HPC; seconds per row measured on HPC** | IIT Jodhpur HPC, 29–30 Nov 2026 (`slurm/iitj/`, 40 workers + 19 helpers, 1 CPU each): `qrace-data validate` → **OK: 16,080 rows, 67 circuits, all 10 noise variants**; **109.4 s per row** (one thread; 4–6 qubits ≈ 2 s, 12 qubits ≈ 100–300 s, 14 qubits up to many hours per 24-row task); ≈ 486 CPU-hours. Active-qubit limit 14 (wider layouts are hardware-only; 75 skipped layouts in `run_info.json`). Early H1 signal (simulation): cross-fitted regret 0.21–0.44 decades, CI > 0 in all 10 variants. | ✅ · [`pilot/`](pilot/) |

## D1.6 QPU pilot and first oracle batch

**Done when:** cost per evaluation measured; every row has a job ID and a calibration snapshot.

| Check | Evidence | Result |
|---|---|---|
| Manifests: pilot 10 circuits × 8 arms = 80 evaluations (2.0 min); oracle batch 16 × 24 = 384 (9.6 min); total 11.6 min ≤ 12 | `qrace-qpu plan`; `tests/test_qpu.py::test_phase1_selection_matches_the_deliverables` | ✅ (plan at 1.5 s per evaluation; the measured 2.52 s exceeded it, see the hardware row) |
| Review gate (approval hash, edits invalidate it), confirm flag, backend check, budget, held-out refusal | `tests/test_qpu.py` | ✅ |
| Dry run of the complete pilot manifest on `FakeMarrakesh` (80 evaluations, schema-valid) | 28 Nov 2026, 3 min 56 s on 2 cores | ✅ |
| Collection: job IDs, snapshot ID, apportioned QPU seconds, QPU log with minutes left | `tests/test_qpu.py::test_dry_run_and_collect` (simulated service) | ✅ |
| **QPU pilot and oracle batch on hardware** | `ibm_marrakesh`, 4 Dec 2026, Arpitha's account, plans approved by the lead. Pilot `P1-pilot-20261204T150240Z-df7b27`: 80 evaluations, 24 jobs, 202 QPU s → **2.52 s per evaluation** (plan 1.5 s). Decision gate triggered (oracle 16.16 min + 3.37 min used > 12-min cap); the lead approved raising the Phase-1 cap to 20 min. Oracle `P1-oracle1-20261204T152125Z-1092fd`: 384 evaluations, 72/72 jobs DONE. **17.97 QPU min in total.** Job IDs: `qpu/runs/*/submission.json`; calibration snapshots: `qpu/snapshots/`; rows: `qpu/results/train/`; log: `qpu/QPU_LOG.csv`; record: [`experiments/d1_6_qpu_pilot/README.md`](../../experiments/d1_6_qpu_pilot/README.md) | ✅ |

## D1.7 First result: hardware heatmap

**Done when:** figure generated by a script from stored data.

| Check | Evidence | Result |
|---|---|---|
| `qrace-eval heatmap`: regret heatmap (PNG + PDF), table (CSV), H1 statistics (JSON + Markdown) with bootstrap CIs | `qrace.eval`; `tests/test_eval.py` | ✅ |
| Shot-noise-aware H1 check (cross-fitted regret; the plain regret is biased upwards by picking the best of 24 noisy values) | `qrace.eval.h1_crossfit`; `tests/test_eval.py::test_crossfit_separates_real_heterogeneity_from_shot_noise` | ✅ |
| Demonstrated on the local simulation sample (regime A, 26 circuits, 624 rows): 15 distinct best arms; best fixed arm `L-na\|S0\|M1`; cross-fitted regret 0.30 [0.17, 0.44] decades | [`sim_sample/heatmap_A.png`](sim_sample/heatmap_A.png), [`sim_sample/h1_A.md`](sim_sample/h1_A.md) | ✅ (simulation, not hardware) |
| **Hardware heatmap** | `qrace-eval heatmap --data qpu/results --regime hw --out docs/cp1` → [`heatmap_hw.png`](heatmap_hw.png) (PDF alongside), [`h1_hw.md`](h1_hw.md): 16 circuits × 24 arms, 10 distinct best arms; best fixed arm `L-na\|S2\|M2` (oracle on 1/16), regret 0.48 [0.29, 0.57]; **cross-fitted regret 0.31 [0.18, 0.44]** (early H1 signal on hardware, not the pre-registered test); B1 regret 0.75 [0.53, 1.01] | ✅ |

## D1.8 Related-work table v1 and pre-registration draft v0

| Check | Evidence | Result |
|---|---|---|
| Related-work table v1 (9 research works, 5 Qiskit Functions, IBM primitives; claims-to-hypotheses map) | [`docs/RELATED_WORK.md`](../RELATED_WORK.md) | ✅ draft · ☐ lead review |
| Pre-registration draft v0 (hypotheses, tests, frozen items, blind-circuit rule, exclusions) | [`PREREGISTRATION.md`](../../PREREGISTRATION.md) | ✅ draft · ☐ lead review |

## Whole repository

| Check | Result |
|---|---|
| Tests | 1,461 passed, 1 skipped (by design), on Python 3.11 and 3.12 (30 Nov, with D1.4 by Arpitha); 1,479 passed, 1 skipped on Windows, Python 3.12 (5 Dec, after D1.6), CI green |
| Statement coverage | 93 % (`qrace.qpu` 77 %: the real-hardware submission path needs a QPU) |
| Lint | `ruff check src tests`: clean |
| Package | sdist and wheel build; `twine check` passes; 4 console scripts |

## Pilot suite (input to the D1.5 pilot dataset)

![Pilot benchmark suite](benchmark_overview.png)

See [`pilot_summary.md`](pilot_summary.md) for the per-family table.

## How to reproduce this evidence

```bash
python -m venv .venv
.venv\Scripts\activate                      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock
pip install -e . --no-deps
pytest -q                                   # whole suite
pytest -q tests/test_ideal_values.py        # D1.2 acceptance test only
qrace-bench build --spec pilot --out data/bench/pilot
qrace-bench verify data/bench/pilot --max-qubits 10
qrace-data run --suite pilot --variants A --max-active-qubits 6 --out data/qrd_sample   # D1.5 sample
qrace-eval heatmap --data data/qrd_sample --regime A --out docs/cp1/sim_sample            # D1.7 on the sample
qrace-qpu plan --backend <ibm_backend> && qrace-qpu dry-run qpu/manifests/P1/<pilot>.json  # D1.6 dry run
```

The SHA-256 of `data/bench/pilot/circuits.qpy` should start with `17b4dfd911c691a0`
(PowerShell: `Get-FileHash data\bench\pilot\circuits.qpy`).