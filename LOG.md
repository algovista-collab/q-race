# Q-RACE log

One entry per week: done, next, blocked. Newest first.

## Week 6 (28 Dec 2026 – 3 Jan 2027)

### Done
- **Batch-1 re-run collected** (29 Dec): 384 rows on ibm_kingston, 14.4 QPU min (est. 13.8).
  All 48 oracle circuits are now on one device (QPU A).
- **48-circuit kingston oracle (H1):** 14 distinct best arms; best fixed arm L-std|S2|M2 is the
  oracle for 12 % of circuits; regret 0.48 [0.36, 0.56], cross-fitted 0.32 [0.25, 0.39]
  (CI excludes 0). Figs. 2–3 regenerated with 48 circuits (`make_figures.py --only 2 3`).
- **Baselines on 48 circuits** (mean regret; median in brackets): B4 0.55 (0.41), B1 0.55 (0.54),
  B3 0.65 (0.62), B2 0.68 (0.60), B5 0.78 (0.79), B0 1.06 (1.12). B4 = L-std|S1|M2.
  Best simple strategies: B4 and B1, about 0.55.
- **Same 16 circuits on two devices** (ibm_marrakesh 4 Dec vs ibm_kingston 23 Dec): the best arm
  is the same on only 2 of 16 circuits; per-circuit Spearman rho of the 24-arm ranking: median
  0.51 (range 0.01–0.93); marrakesh's best arm used on kingston has regret 0.45 on average.
  The best arm depends on the device, not only on the circuit (input for H5). Kingston has
  lower error overall (mean y -2.40 vs -2.19).
- **Drift #1 submitted 29 Dec 2026 15:00 UTC** (day 6; calibration snapshot
  ibm_kingston-20261229T150049+0000-86eed6cd), approved by Sumit: 3 drift circuits x 24 arms =
  72 evaluations, 48 jobs, est. 2.6 min.
- **Drift #1 collected** (72 rows, 4.4 QPU min, git_sha clean). Day 0 (23 Dec) vs day 6 (29 Dec),
  same 3 circuits on ibm_kingston: the best arm changed on all 3; Spearman rho of the 24-arm
  ranking 0.76 / 0.43 / 0.39 (F1-ghz-n12 / F4-qaoa-p2-n10 / F5-hea-r2-n04); using day 0's best arm
  on day 6 costs 0.10 / 0.44 / 1.18 decades. Shot noise alone (pseudo-replicates of day 0) would
  give rho 0.96 / 0.90 / 0.78 and cost ~0.1–0.2. The mean error level stayed the same (mean y
  -1.64/-1.66, -2.49/-2.55, -3.02/-3.06), but the arm ranking drifted beyond shot noise for F4
  and F5: the choice should use the current calibration.
- **D2.4 Stage 1 on QRD v1** (74,988 training rows, 312 circuits x 10 noise variants = 3,111 test
  cases; `qrace-eval stage1`, results in `docs/cp2/stage1/`). Mean regret [95 % CI]:

  | Policy | Leave-one-family-out | Leave-one-regime-out |
  |---|---|---|
  | Stage 1, LightGBM ensemble (B6) | **0.60 [0.57, 0.64]** | **0.54 [0.52, 0.56]** |
  | Random forest | 0.64 [0.61, 0.68] | 0.52 [0.50, 0.55] |
  | B3 physics rule | 0.66 [0.63, 0.70] | 0.66 [0.63, 0.70] |
  | B1 IBM default | 0.79 [0.73, 0.84] | 0.79 [0.73, 0.84] |
  | Best fixed arm (chosen on training folds) | 0.99 [0.94, 1.03] | 0.77 [0.74, 0.80] |
  | Ridge | 1.03 [0.98, 1.07] | 0.88 [0.85, 0.92] |

  Stage 1 minus best fixed arm, per circuit: LOFO -0.38 [-0.42, -0.34], Wilcoxon p = 2e-39;
  LORO -0.23 [-0.27, -0.19], p = 9e-25 (n = 312). **CP2 decision gate passed in simulation.**
  Random forest and LightGBM are within each other's CIs in LORO; LightGBM stays Stage 1
  (pre-registered; gives the uncertainty Stage 3 needs). Top-1 10–12 %, median regret 0.48–0.51.
  **Uncertainty:** raw ensemble spread far too small (7–9 % of values within mu +- sigma);
  one factor of ~11 (LOFO 11.2, LORO 10.9, fitted on the other folds) gives 68 %. Fixed at the freeze.
- QPU budget: 72.0 of 170 min used (P1 17.97, P2 54.0 of 70, P3 0 of 60).

### Next
- Drift #2 ~5 Jan (`plan-drift`, clean commit).
- D2.6: `plan-twins` command, twin run (~10.6 min) after approval. Open question for Sumit: the
  oracle runs did not store their transpiled circuits, so twins are transpiled with the current
  calibration and stored in the manifest; `submit` should store transpiled circuits (QPY) from now on.
- D2.5: Stages 2–3 (`qrace.select`) and the replay tuning of beta and b.
- D2.8 passports; freeze (D2.7 checklist); CP2 report draft (Sat 9 Jan).

### Blocked
- Twin run (D2.6) waits for Sumit's OK on transpiling the twins with the current calibration.

## Week 5 (21–27 Dec 2026): Phase 2 start

### Done
- **Tag `v0.2.0`** (21 Dec): version 0.2.0 = the code for D2.1. Sumit started D2.1 on the
  IIT Jodhpur HPC on 21 Dec: 6,500 tasks, 80 workers, about 65–70 hours.
- **D2.3 baselines code** (`qrace.baselines`, `qrace-eval baselines`): every baseline's pick
  and regret for every circuit; B3 physics rule (predicted bias^2 + variance from ESP, idle
  and readout features, no ML); B4 from its calibration run.
- **D2.4 Stage-1 code** (`qrace.models`, `qrace-eval stage1`): LightGBM ensemble (5 seeds),
  leave-one-family-out / leave-one-regime-out / grouped k-fold, comparison with ridge, random
  forest, B3, best fixed arm and B1, bootstrap CIs, uncertainty calibration. New `ml` extra
  (lightgbm, scikit-learn); lock file: only new packages added. Results need D2.1.
- **Phase-2 QPU code** (`qrace-qpu plan-p2`, `plan-drift`, `plan-oracle1k`): circuits not
  used before (no identical copies), training families only, at most 12 qubits; the batch-1
  re-run uses the same rule as P1, so the same 16 circuits.
- **Oracle batch 2 (ibm_kingston, 22 Dec):** 32 new circuits x 24 arms = 768 evaluations
  + B4 6 x 24 = 144; 144 jobs; 35.2 QPU min (2.2 s/eval; B4 3.2 s/eval: small jobs).
  All rows have job IDs and calibration snapshots.
- **Kingston heatmap (32 circuits):** 13 distinct best arms; best fixed arm L-std|S2|M2,
  regret 0.44 [0.28, 0.55], cross-fitted 0.32 [0.24, 0.41]: H1 holds on a second device.
- **D2.3 complete:** B4 = L-std|S1|M2. Regret on kingston: B0 1.07, B1 0.55, B2 0.69,
  B3 0.65, B4 0.58, B5 0.81. Best simple strategy: B1 (IBM default).
- **Batch-1 re-run on ibm_kingston (oracle1k), submitted 23 Dec 2026 12:11 UTC**
  (calibration snapshot ibm_kingston-20261223T121153+0000-bdee02f6): the same 16 circuits
  as oracle batch 1, 16 x 24 = 384 evaluations, 72 jobs, est. 13.8 min. This is **day 0 for
  the drift circuits** (F1-ghz-n12-s0004, F4-qaoa-p2-n10-s0010, F5-hea-r2-n04-s0007);
  drift #1 ~29–30 Dec, drift #2 ~5 Jan.
- QPU budget: 53.2 of 170 min used before the re-run (P1 17.97, P2 35.20 of 70).
- **D2.1 complete (QRD v1), 21–24 Dec, IIT Jodhpur HPC** (run `qrd-v1-iitj`, tag `v0.2.0`;
  rows labelled `v0.2.0-d2.1@f483a72`, `qrace_version 0.1.0`: same simulation code). All 6,400
  tasks finished; **110,748 rows**: 74,988 training (315 circuits, F1–F6, 10 noise variants;
  validate OK, no duplicates, no non-finite values) + 35,760 sealed held-out (F7/F8, 1,490
  files, counted from metadata only). 6,934 CPU-hours (plan 4,429). 1,332 training rows fewer
  than planned: F4 QAOA at 12–14 qubits routes past the 14-active-qubit limit on some
  layouts/variants (3 circuits have no rows). 78 F8 tasks ran out of memory at 2 GB and were
  rerun at 6 GB. Checksums of all 3,138 training files verified after download. Archive
  `qrace_d2_1_qrd_v1.tar.gz` (81.7 MB, sha256 3d8ba6b0…d757ab) on the HPC and with Sumit.
  Details in `DATA_CARD.md` (v1.0).
- **Simulated H1 (D2.1 training rows):** 23–24 distinct best arms in every noise variant;
  cross-fitted regret of the best fixed arm 0.27–0.45 (hardware, kingston: 0.32); the best
  fixed arm changes with the variant.

- **D2.7 pre-registration v1.0-rc1** (Sumit, 25 Dec; `PREREGISTRATION.md`): every [fix at CP2]
  item fixed except the model files, β and b, which are filled in at the freeze (checklist in §10).
  Blind circuits fixed by rule and listed (`qrace.qpu.blind_order`, `select_blind_circuits`;
  48 = 24 F7 + 24 F8, ≤ 12 qubits; oracle subset A 24, QPU-B sets 32 and 16, all prefixes of one
  seeded, stratified order). Twin-run circuits fixed by rule (`select_twin_circuits`: 4 each F3,
  F4, F5). Tests added in `tests/test_qpu.py`.
- **D2.8 paper skeleton (lead part)** (Sumit, 25 Dec): `paper/OUTLINE.md` (outline, methods draft,
  figure plan, CRediT draft) and `paper/figures/make_figures.py` (figures 1–4 from stored data).
  Fig. 4: simulated vs measured y on 744 circuit × arm pairs: Spearman 0.76, hardware worse by
  0.59 decades on average; per-circuit arm-ranking ρ median 0.65–0.69 (regime B: ~0.5).
  `docs/cp2/sim_vs_hw/` (join table) and `docs/cp2/d2_1/` (D2.1 summaries, H1 per variant).

### Decisions
- 21 Dec: regime D stays as it is for D2.1 (no slow-noise addition). Hardware: DD beat
  no-DD in 45 % of pairs (p = 0.17); pilot simulation, regime D: 49 %. The simulation
  already matches the hardware; adding slow noise would bias the training data toward DD.
  If oracle batch 2 shows DD clearly helping on some circuit types, add a separate
  variant D-slow (~10 % of the compute), no full rerun.
- 21 Dec: D2.1 runs from tag `v0.2.0` (D1.4 features, new L-na score, M2 fallback).
- 22 Dec: P2 cap 32.4 → 55 min (approved by Sumit): 1,296 planned evaluations x 2.52 s.
- 22 Dec: ibm_marrakesh retired by IBM on 15 Dec 2026 (IBM status notice; not in the QPU
  list; `service.backends()` on our instance gives only ibm_fez and ibm_kingston).
  **ibm_kingston is QPU A** for the rest of the project (better 2Q error than ibm_fez:
  8.3e-4 vs 1.5e-3 best, 3.7e-3 vs 4.0e-3 layered; readout similar; short queue). Oracle
  batch 2, B4, drift repeats and the blind test run on ibm_kingston. The P1 data from
  ibm_marrakesh (pilot + 16-circuit oracle) stays as the second-device sample for H5.
- 22 Dec: the first P2 manifests (ibm_marrakesh) were approved but never submitted; their
  git_sha shows fddb020+dirty (the only uncommitted change was the cap). From now on,
  manifests are generated from a clean commit.
- 22 Dec: RU on the dashboard = QPU minutes (26.95 used = ~9 personal + 17.97 Q-RACE).
- 23 Dec: **batch-1 re-run on ibm_kingston** (manifest purpose `oracle1k`, Sumit): the same
  16 circuits as oracle batch 1, 16 x 24 = 384 evaluations, ~14 min at 2.16 s/eval. Gives all
  48 oracle circuits on one device (needed for Stage 2 and B4), 16 circuits measured on two
  devices (H5), and kingston day-0 data for the drift circuits.
- 23 Dec: **drift circuits** stay as `select_drift_circuits` picks them by its fixed rule (not
  by results): F1-ghz-n12-s0004, F4-qaoa-p2-n10-s0010, F5-hea-r2-n04-s0007 (3 x 24 = 72
  evaluations, ~3 min each). Day 0 = the batch-1 re-run (23 Dec); drift #1 ~29–30 Dec,
  drift #2 ~5 Jan, both before the CP2 draft (9 Jan).
- 23 Dec: **P2 cap 55 → 70 min** (approved by Sumit): P2 ends around 57 min (35.2 used +
  ~14 re-run + 2 x 3 drift) and leaves room for the Stage-3 probing runs. Total ~84 of
  170 min, enough for P3 plus a reserve.
- 23 Dec: `collect` reads git_sha once, before it writes `QPU_LOG.csv`; earlier hardware rows
  show "+dirty" only because of that file (no code change).
- 25 Dec: **QPU B = ibm_fez** (the other Heron r2 on our instance); H5 is reported as not run if
  it is unavailable in P3.
- 25 Dec: **blind circuits ≤ 12 qubits** (the width range of every hardware training row).
- 25 Dec: **H3b and β, b tuning share one twin run** (D2.5/D2.6): ISA twins of 12 oracle
  circuits (F3, F4, F5) × 24 arms on ibm_kingston, 288 evaluations (~10.6 min). β and b are
  tuned by offline replay on the oracle circuits (every probe outcome measured), replacing
  the 60 adaptive QPU circuits (~8.6 min) of the plan. Rule in PREREGISTRATION.md §5.3.
- 25 Dec: **H4/H5 at equal total QPU time**: baselines are credited with Q-RACE's probe time
  through their measured standard errors (PREREGISTRATION.md §7.2); no extra baseline runs.
- 25 Dec: **P3 cap 40 → 60 min** (approved by Sumit): P3 plan ≤ 1,512 evaluations, ≤ 55.5 min at
  2.2 s/eval. Planned total ≈ 138 of 170 min (P1 18.0, P2 ≈ 65, P3 ≤ 55.5); reserve ≈ 32 min.
  Cut order if short: QPU-B oracle 16 → 8, then all QPU-B blocks; never the QPU-A blind test.

### Next
- Collect the batch-1 re-run (oracle1k); then the 48-circuit kingston heatmap and baselines.
- Drift #1 (~29–30 Dec) and drift #2 (~5 Jan) on ibm_kingston (`qrace-qpu plan-drift`).
- D2.4 Stage 1 on the D2.1 training rows (from 29 Dec).
- D2.5 Stages 2–3 (`qrace.select`) and the replay tuning of β, b; D2.6 twin run (`plan-twins`,
  `select_twin_circuits`), ~10.6 min on ibm_kingston, after lead approval.
- D2.8 passports for every oracle circuit; Figs. 2 and 4 regenerate with 48 circuits after the
  batch-1 rerun is collected (`python paper/figures/make_figures.py`).
- Freeze (D2.7 checklist, PREREGISTRATION.md §10); CP2 report draft (Sat 9 Jan).

### Blocked
- Nothing.

## Weeks 3–4 (1–20 Dec 2026): Checkpoint 1

### Done
- **CP1 update applied** (D1.4–D1.8 code, D1.5 pilot results, QPU notebook). After
  `pip install -r requirements.lock`: 1,478 passed, 1 skipped. CI green after
  ruff fixes in `tests/test_arms.py`.
- **D1.5 pilot (simulation, IIT Jodhpur HPC):** 67 circuits x 24 arms x 10 noise
  variants = 16,080 rows, ≈486 CPU-hours. In every variant 17–23 arms win somewhere;
  best fixed arm 1.6–2.8x more error than per-circuit choice; IBM default 4–8x.
- **M2 (ZNE):** extrapolator ("exponential", "linear") fallback since 30 Nov, with a
  test. GHZ-4 check: exponential alone hit the error cap 5/8 times, fallback 0/8.
- **D1.6 QPU pilot (ibm_marrakesh, 4–5 Dec):** 80 evaluations in 202 s
  = 2.52 s/evaluation (plan 1.5 s). Decision gate triggered.
- **D1.6 oracle batch 1:** 16 circuits x 24 arms = 384 evaluations, 72 jobs.
  17.97 QPU min used in total. All 464 rows have job IDs and calibration snapshots.
- **D1.7 hardware heatmap:** 10 of 24 arms win at least once. Best fixed arm
  L-na|S2|M2: regret 0.48 [0.29, 0.57], cross-fitted 0.31 [0.18, 0.44] (CI excludes 0:
  early H1 signal); it is the oracle for only 1 of 16 circuits. IBM default B1:
  regret 0.75 [0.53, 1.01].
- **DD check on hardware:** DD better than the same arm without DD in 86 of 192 pairs
  (45 %, p = 0.17); helps on average in 6 of 16 circuits. Effect depends on the circuit.
- **D1.8 related work:** every row checked against its paper, docs and code
  (`docs/RELATED_WORK_CHECK.md`); table v2. ACCEPTANCE.md, pilot README and
  design_decisions.md updated. Full suite: 1,479 passed, 1 skipped.
- **CP1 presented:** decision GO.

### Decisions
- 4 Dec: P1 QPU cap 12 → 20 min, allocation 120 → 170 min (approved by Sumit).
- 5 Dec: M2 uses the ("exponential", "linear") fallback.
- Twirling's extra cost on some circuits is expected (extra pulses).

### Next
- Phase-2 QPU manifests (oracle batch 2: 32 circuits, B4: 6 circuits): code pushed
  (PR); submit after approval and a P2 cap decision; drift repeat #1.
- Tag `v0.2.0` by 23 Dec; Sumit launches D2.1 on the HPC.
- D2.3 baseline picks (B0–B5); D2.4 pipeline tested on the pilot data.

## Week 2 (24–30 Nov 2026)

### Done
- **D1.3 arm adapter** (`src/qrace/arms.py`, `src/qrace/run.py`):
  - 24 arms and `configure()`: the only place Estimator options are set.
  - Equal-cost shots (`shot_plan`): explicit randomizations, 64 shots each;
    TREX calibration (16 x 64 = 1,024 shots) counted inside T0. No arm exceeds
    n_bases x T0; ZNE arms with 2 bases fall short by at most ~3 %.
    Before: on "auto", M1 used +50 % and M2 +20 % shots versus M0.
  - Simulation fix: local Estimator measures all 156 qubits of FakeMarrakesh
    ("more memory than max_memory_mb", even for GHZ-4). Now transpile on the full
    chip, then simulate on a `SubsetBackend` with only the active qubits and their
    copied calibration. Real QPUs run the transpiled circuit unchanged.
  - L-std: preset pass manager, opt. level 3. L-na: best of K = 10 by ESP
    (VF2 placements without SWAPs, pre-screened by calibration; fallback 10 routing
    seeds; the L-std result is always a candidate, so L-na never scores lower).
  - `isa_twin`: snap only rz angles of the transpiled circuit, never re-transpile;
    refuses any gate other than rz, cz, sx, x (fractional gates off).
  - Tests (`test_arms.py`, `test_run.py`, `test_isa_twin.py`): all 24 arms run
    GHZ-4 on FakeMarrakesh; M1 and M2 change results versus M0; executed shots
    (counted in the simulator) match the shot plan; ISA twin keeps layout, CZ gates,
    all non-rz instructions and duration (F4, F5, F7, F8 x L-std, L-na) and is
    Clifford.
- **F7 regimes** (PR #1, Sumit): added the pure transverse-field Ising regime next
  to the three tilted-field regimes; F7 grid now cycles all regimes. Reviewed,
  tested locally, merged.
- Read and discussed Guide v1.5 and Deliverables v1.2 (updated 26 Nov).
- **D1.4 feature extractor v1** (`src/qrace/features.py`): 37 features in five groups (arm, circuit, timing, hardware, physics), computed after transpiling with the arm's layout; all 24 arms need only 2 transpilations. Features for every circuit x arm of the smoke suite; 14 tests. Full suite: 1405 passed.

### Decisions
- 26 Nov: hardware probes use the **ISA twin** (made after transpilation); the D1.2
  abstract twins stay for simulation and family F6. Fractional gates off.
- 30 Nov: equal cost counts **TREX calibration shots inside T0**.

### Open questions for Sumit
- L-na: keep our own Mapomatic-style picker (K = 10, ESP), or use the `mapomatic`
  package?
- F1: several GHZ instances share an identical circuit (only observables differ;
  two are exact duplicates). Fewer GHZ instances, or vary the CX pattern?
- Regimes B and D (coherent noise) cannot use the stabilizer simulator, so how are
  wide (> 16-qubit) Clifford circuits simulated there?
- HPC: which cluster, Slurm, Python versions?
- Idea: MQT Bench circuits as an external held-out set (decide before the freeze).

### Next
- D1.4 feature extractor v1.
- D1.5 noise regimes A–E and pilot dataset on HPC.
- Read references [1], [17], [11]; start related-work notes (D1.8).

### Blocked
- Nothing.

## Week 1 (17–23 Nov 2026)

### Done
- **D1.1 repository:** package skeleton, README, Apache-2.0 licence, pinned
  `requirements.lock` (uv, universal, Python 3.11 and 3.12), GitHub Actions CI
  (Ubuntu 3.11/3.12, Windows 3.12): green.
- **Fresh clone install** (Windows, Python 3.12, `pip install -r requirements.lock`):
  2 min 47 s. Tests pass. Limit: 15 min. Also set up on a second laptop
  (Windows, venv, Python 3.12): tests pass.
- **Package moved to `src/` layout** (`src/qrace/`), so tests always run against the
  installed package.
- **D1.2 benchmark suite** imported from Sumit's version into `src/qrace/bench/`
  (families F1-F8, Clifford twins, exact ideal values). Acceptance test
  `tests/test_ideal_values.py`: 865 tests pass (ideal values vs statevector,
  n = 4-10, 3 seeds, tolerance 1e-9). Full suite: ~1157 passed. CI: green.
  `qrace-bench verify` on the smoke suite: passed.

### Next
- Week-1 smoke tests: GHZ through the arms on FakeMarrakesh.
- D1.3 arm adapter (24 arms, equal-cost shot accounting).
- Read references [1], [17], [11]; start related-work notes.

### Blocked
- Nothing.