# Q-RACE log

One entry per week: done, next, blocked. Newest first.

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
    Clifford. Full suite: <FILL IN> passed. CI: <FILL IN>.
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
- 4 Dec 2026: D1.6 pilot measured 2.52 s/evaluation (plan 1.5 s). Phase-1 QPU cap raised from 12 to 20 min, approved by Sumit; oracle batch 16 × 24 completed, 17.97 QPU min used in total.

### Next
- Week-1 smoke tests: GHZ through the arms on FakeMarrakesh.
- D1.3 arm adapter (24 arms, equal-cost shot accounting).
- Read references [1], [17], [11]; start related-work notes.

### Blocked
- Nothing.