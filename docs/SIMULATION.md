# Simulation: noise regimes, the dataset pipeline and HPC runs (D1.4, D1.5)

## 1. Why five noise regimes

A noise model built from a backend's calibration (depolarizing + thermal relaxation + readout) has no
coherent errors and no crosstalk, exactly the errors that DD and twirling target. A simulator with only
default noise would wrongly report that suppression never helps. Every simulated row therefore comes from
one of five regimes (Project Guide §8), all built on the calibration stored in the Heron fake backend
`FakeMarrakesh`:

| Regime | Name | Construction (`qrace.noise.REGIME_SPECS`) | Expected to reward |
|---|---|---|---|
| A | calibration-faithful | gate depolarizing + thermal relaxation + readout from the calibration | layout, TREX |
| B | coherent | A + 0.05 rad systematic ZZ over-rotation on every CZ + 20 kHz static ZZ crosstalk between coupled neighbours | twirling, DD |
| C | readout-dominated | A with every readout error × 3 (capped at 0.5) | TREX |
| D | idle-dominated | A with T1, T2 × 0.5 + coherent idle Z drift (10 kHz × U(0.5, 1.5), random sign per qubit) | DD |
| E | heterogeneous | A with log-normal (σ = 0.5) per-qubit and per-coupler error multipliers ("hot spots") | noise-aware layout |

Each regime has a **drift** variant: every error rate and T1/T2 is multiplied by an independent factor
U(0.8, 1.2). Five regimes × {base, drift} = the 10 noise variants. All randomness is seeded
(`CALIBRATION_SEED = 2026`), so a variant is reproducible.

## 2. Three design decisions, and the checks behind them

**(a) The transpiler sees the regime's calibration.** Error-rate changes (C, D, E, drift) are written into
the backend `Target` *before* transpilation, so the noise-aware layout L-na can avoid hot spots, as it
would on a real device. Coherent terms (B, D) are not visible in the calibration, as on real hardware.

**(b) Idle noise is charged equally to every arm.** The client-side Estimator inserts explicit delays only
when DD is on, and Aer applies idle noise only to circuits with delays. Left alone, DD arms would pay for
idling and non-DD arms would idle for free, a bias *against* DD. `RegimeSimulator` schedules every circuit
without delays (ALAP, the Estimator's DD default) and pads its idle windows before simulation. Check
(`tests/test_noise.py::test_idle_noise_hits_every_arm_and_dd_refocuses_drift`): a qubit idling for 13.6 µs
loses coherence without DD in regimes A and D; regime D loses more; DD recovers regime D's coherent
drift but, correctly, not regime A's Markovian decay.

**(c) No Aer shot branching.** It is faster, but with these noise models it returned biased and
occasionally wrong expectation values against the exact density-matrix method (qiskit-aer 0.18.4,
28 Nov 2026). `regime_simulator` switches it off, and
`test_statevector_trajectories_agree_with_the_exact_density_matrix` guards against reintroducing it.

Two further observations from 28 Nov 2026, recorded so nobody is surprised later:

* **Seeds:** with noise, Aer's statevector trajectories do not change with `seed_simulator`. Each row is
  simulated once, so this does not bias the dataset, but repeated runs are not independent replicates.
* **Wide Clifford circuits cannot use the stabilizer method after transpilation:** optimisation level 3
  re-synthesises two-qubit blocks into `cz` plus non-Clifford single-qubit rotations, so the transpiled
  circuit is no longer Clifford gate by gate. Noisy simulation is limited to 14 active qubits (the code
  allows 16, but the D1.5 pilot measured ≈ 4× more cost per two qubits); wider circuits are hardware-only.
  (This replaces the Pauli-twirled stabilizer plan of Project Guide v1.5; see v1.7 §8.1.)

## 3. Features (D1.4)

`qrace.features.extract_features(circuit, labels, arm, backend, isa=None)` returns 37 features, computed after
transpiling with the arm's layout; `features_for_all_arms` does all 24 arms with 2 transpilations. The
pipeline calls `layout_features` once per layout and adds `arm_features` and `physics_features` per arm.

| Group | Features |
|---|---|
| Arm | `f_layout_L_std/L_na`, `f_supp_S0…S3`, `f_mitig_M0…M2` (one-hot), `f_shots_per_circuit` |
| Circuit | `f_width`, `f_depth`, `f_n_1q`, `f_n_2q`, `f_depth_2q`, `f_swap_overhead`, `f_clifford_fraction`, `f_obs_weight_mean/max`, `f_lightcone_2q_mean/max` |
| Timing | `f_duration`, `f_idle_fraction`, `f_longest_idle`, `f_dd_windows` |
| Hardware region | `f_err_2q_mean/max`, `f_err_readout_mean/max`, `f_t1_mean/min`, `f_t2_mean/min` (seconds) |
| Physics-informed | `f_esp`, `f_idle_decay`, `f_readout_loss`, `f_zne_var_amp` (15.7 for factors 1, 3, 5) |

The D1.5 pilot dataset was produced on 29–30 Nov with an earlier 42-feature set and with L-na ranked by ESP
alone; both changed on 30 Nov (see `docs/cp1/pilot/README.md`).

## 4. Running the pilot dataset (D1.5)

```bash
qrace-data plan --suite pilot --variants all --shards 200     # 104 training circuits x 10 variants = 1,040 tasks
sbatch slurm/qrd_pilot.sbatch                                  # job array 0-199, one core per task
qrace-data validate data/qrd_pilot                             # every row checked against the contract
qrace-data summary  data/qrd_pilot                             # rows and seconds per row, per family and regime
```

* Each task (one circuit, one variant) writes its own Parquet file as soon as it finishes; a pre-empted
  array task that is restarted continues where it stopped.
* Layouts with more than `--max-active-qubits` (14 for the datasets) are skipped and listed in the shard log.
* Measured (D1.5 pilot, IITJ HPC, 30 Nov): 67 circuits × 24 arms × 10 variants = 16,080 rows, 109 s per row,
  ≈ 486 CPU-hours; results in `docs/cp1/pilot/`. HPC procedure: `slurm/iitj/README_IITJ.md`.
* **Seconds per row are measured, not assumed** (D1.5 "done when"): the shard logs contain
  `seconds_per_row`; `qrace-data summary` reports the mean per family.

Measured on a 2-core cloud machine (28 Nov 2026, one thread per process): 4–6-qubit circuits take
about 1–6 s per evaluation (twirled and ZNE arms are the slowest); an 8-qubit QAOA circuit 2–6 s;
a 12-qubit ansatz 30–40 s for twirled arms. Cost grows roughly 1.6× per added qubit, so the full
dataset is dominated by its 12–16-qubit circuits: plan HPC hours from the pilot's measured numbers,
not from the 3 s/row assumption of the Project Guide.
