# Paper skeleton (D2.8): outline, methods draft, figures 1–4

**Working title:** Q-RACE: Learning Cross-Layer Execution Strategies for Quantum Circuits under a QPU Budget
**Authors:** Arpitha Rajeev, Sumit Tapas Chongder (order agreed at Checkpoint 2, Project Guide §14.4;
contributions recorded with CRediT below).
**Status:** skeleton, 25 December 2026. Results sections are filled after the blind test (P3, D3.3).
**Target venues** (check quartile, scope and deadline in the submission month): IEEE Transactions on
Quantum Engineering; ACM Transactions on Quantum Computing; Quantum Machine Intelligence; EPJ Quantum
Technology; IEEE QCE (conference version).

Every number below comes from a file in the repository, cited in brackets; every figure is produced by
`paper/figures/make_figures.py` from stored rows.

---

## Outline

**Abstract** (≈ 200 words, written last). Problem; Q-RACE in one sentence; pre-registered blind test on
two IBM Heron QPUs; headline regret, gain over IBM's default and QPU-seconds; open release.

### 1. Introduction
* Running a circuit well on today's hardware means choosing a layout, an error-suppression scheme and an
  error-mitigation scheme. Defaults are fixed; the best choice is not (Fig. 2).
* Bias–variance view: at a fixed shot budget, mitigation trades bias for variance, so whether it helps
  depends on the circuit and the device (Project Guide §2.3; [1]).
* Contribution list:
  1. an equal-cost, 24-strategy execution space over three layers, with exact ideal values;
  2. a 110k-row simulation dataset under five noise models plus a 48-circuit × 24-arm hardware oracle;
  3. a three-stage selector (simulation prior, hardware correction, budgeted twin probing);
  4. a pre-registered blind test on unseen circuit families and two QPUs, against strong baselines;
  5. everything open: code, data, manifests, job IDs, calibration snapshots.

### 2. Related work (from `docs/RELATED_WORK.md`, re-verified in the submission week)
Error-mitigation benchmarking and calibration (Mitiq Calibrator); learned mitigation (LTM AI-QEM);
layout and noise-aware compilation (Mapomatic-style selection); DD and twirling studies on Heron;
ML for compilation choices. Gap: no prior work selects across all three layers per circuit, at equal
cost, with a blind hardware test.

### 3. Problem setting
Circuit c with observables {O_k} of known ideal value; arm a = (layout, suppression, mitigation);
equal cost T0 per measurement basis (TREX calibration shots inside the budget); outcome
y = log10 MSE; regret against the per-circuit oracle; probe budget b (ISA twins).

### 4. Methods (draft below)
4.1 Benchmarks · 4.2 Arms and equal cost · 4.3 Noise regimes and the QRD dataset · 4.4 Features ·
4.5 Stage 1 · 4.6 Stage 2 · 4.7 Stage 3 and ISA twins · 4.8 Baselines · 4.9 Hardware protocol ·
4.10 Pre-registration and statistics.

### 5. Results
5.1 Heterogeneity on hardware (H1; Fig. 2) · 5.2 Simulation: selector vs fixed policies (H2, sim half) ·
5.3 Sim-to-real gap and its correction (H3, H3b; Figs. 4, 5) · 5.4 Blind test on QPU A (H2, H3, H4;
Fig. 3) · 5.5 Cross-device test on QPU B (H5) · 5.6 Probe budget (Fig. 6) · 5.7 What drives the choice
(Fig. 7) · 5.8 Uncertainty calibration (Fig. 8).

### 6. Discussion
When to mitigate and when not to; what the selector learned (SHAP); cost of probing vs its benefit;
portability across devices; how to use Q-RACE in practice (Qiskit workflow, passport).

### 7. Limitations
Heron family only; ≤ 16-qubit non-Clifford circuits (simulation ≤ 14 active qubits; blind ≤ 12);
small hardware N (paired design, bootstrap CIs); simulation calibrated on a retired device
(ibm_marrakesh) while hardware is ibm_kingston; PEC excluded; noise models are models.

### 8. Conclusion and availability
Zenodo DOI for code and data (D3.4); Apache-2.0 code, CC BY 4.0 data; IBM job IDs published.

**Appendices:** A. Benchmark families and ideal values · B. Arm settings (twirling, DD, ZNE, TREX) and
shot accounting · C. Noise regimes · D. Feature list (37) · E. Full pre-registration and deviations ·
F. QPU log (minutes, job IDs, snapshots) · G. Per-circuit results tables.

---

## Methods draft

### 4.1 Benchmarks
Eight families, each with observables whose ideal values are computed exactly: GHZ and graph states
(F1), random Clifford brickwork (F2), mirror circuits (F3), QAOA on random graphs (F4),
hardware-efficient ansatz circuits (F5), and Clifford twins of F4/F5 (F6) for training; Trotterized
Ising dynamics in four field regimes (F7) and quantum phase estimation with exact and inexact phases
(F8) are held out completely until the blind test. Clifford circuits reach 30 qubits; non-Clifford
circuits ≤ 16. The full suite has 640 instances (`qrace.bench`, `docs/BENCHMARKS.md`).

### 4.2 Arms and equal cost
An arm combines a layout (L-std: Qiskit's default preset at optimization level 3; L-na: the best of
K = 10 candidate layouts by estimated success probability × T2 idle decay), a suppression scheme (S0
none, S1 XY4 dynamical decoupling, S2 Pauli twirling of gates and measurements, S3 both) and a
mitigation scheme (M0 none, M1 TREX, M2 TREX + zero-noise extrapolation with noise factors 1, 3, 5 and an
exponential fit with linear fallback): 2 × 4 × 3 = 24 arms (`qrace.arms`). All arms run through the
client-side Estimator with explicit settings and the same shot budget T0 = 4,096 per measurement basis;
TREX calibration and ZNE scaling are paid from that budget, so arms are compared at equal cost. Idle
windows are padded for every arm so idle noise is charged equally with and without DD. Fractional gates
are off.

### 4.3 Noise regimes and the QRD dataset
Simulations use the calibration of an IBM Heron r2 device (FakeMarrakesh) under five regimes: A
calibration-faithful; B coherent (CZ over-rotation, static ZZ); C readout × 3; D shorter T1/T2 with
coherent idle drift; E log-normal hot spots; each with a drift twin (rates × U(0.8, 1.2)), ten variants in
all (`qrace.noise`, `docs/SIMULATION.md`). Each row is one evaluation (circuit × arm × variant) with its
estimate, standard error, MSE and features (`qrace.data`, schema 1.0). QRD v1 (D2.1) has 74,988 training
rows (315 circuits, F1–F6) and 35,760 sealed held-out rows (F7/F8), simulated with statevector
trajectories in qiskit-aer on ≤ 14 active qubits, 6,934 CPU-hours [`DATA_CARD.md`].

### 4.4 Features
37 features per (circuit, arm, calibration), computed after transpiling with the arm's layout: arm
one-hots; circuit size and structure (depth, two-qubit count, light cone, observable weight, Clifford
fraction); timing (duration, idle fraction, longest idle, DD windows); hardware (two-qubit and readout
errors, T1/T2 on the used qubits); physics proxies (ESP, idle decay, readout loss) (`qrace.features`).

### 4.5 Stage 1: simulation prior
An ensemble of five LightGBM regressors (different seeds) predicts y from the features; μ is the
ensemble mean, σ its spread, rescaled by one factor fitted on validation folds so that μ ± σ covers
≈ 68 % (`qrace.models`). Evaluated by leave-one-family-out, leave-one-regime-out and grouped k-fold, and
compared with ridge, random forest, the physics rule B3 and the best fixed arm (D2.4).

### 4.6 Stage 2: hardware correction
y_hw ≈ μ_sim(x) + g(x), with g a ridge model on ≤ 8 features fitted on the hardware oracle rows
(48 circuits × 24 arms on QPU A ≈ 1,150 rows) and refitted after each probe batch (D2.5).

### 4.7 Stage 3: budgeted selection with ISA twins
For a new circuit, every arm gets μ and σ; arms whose lower confidence bound μ − βσ is below the best
upper bound form the shortlist. While more than one arm remains and fewer than b probes are used, the
most optimistic arm's ISA twin is run on the QPU and Stage 2 is updated. The ISA twin is made after
transpilation by snapping only the rz angles of the transpiled circuit to Clifford values, so it keeps
the layout, gates and schedule of the real circuit and has exactly computable observables
(`qrace.run.isa_twin`, `qrace.probes`). The final arm then runs the circuit at cost T0. β and b are tuned
on the training oracle set by offline replay (PREREGISTRATION.md §5.3).

### 4.8 Baselines
B0 raw; B1 IBM's default (TREX); B2 every technique on; B3 a physics rule with no learning (predicted
bias² + variance from ESP, idle and readout features); B4 device-level calibration (best mean arm on six
calibration circuits on the same QPU); B5 a random arm (expected value); B6 Q-RACE sim-only; the oracle
(best of 24 measured arms) (`qrace.baselines`).

### 4.9 Hardware protocol
Every QPU run is a manifest built from a clean commit, approved by the lead (content hash), dry-run on a
fake backend, and submitted with a calibration snapshot; arms of a circuit are submitted together in
seeded random order; QPU seconds come from `job.usage()` (`qrace.qpu`, `qpu/`). QPU A: ibm_kingston;
QPU B: ibm_fez; Phase-1 pilot and first oracle batch on ibm_marrakesh (retired 15 Dec 2026).

### 4.10 Pre-registration and statistics
Hypotheses H1–H5, the blind circuit list, the baselines, β and b were committed and tagged
`v1.0-frozen` before the first blind-test job (PREREGISTRATION.md). All comparisons are paired per
circuit: Wilcoxon signed-rank tests with Holm–Bonferroni correction across six confirmatory tests;
10,000-resample circuit-level bootstrap CIs; effect sizes in decades of MSE. "Equal total QPU time"
credits baselines with Q-RACE's probe time through their measured standard errors (PREREGISTRATION.md
§7.2).

---

## Figures

| # | Content | Hypothesis | Source | Status |
|---|---|---|---|---|
| 1 | Architecture | – | `make_figures.py` (drawn) | **done** |
| 2 | Heatmap: oracle circuits × 24 arms on QPU A, oracle-best marked | H1 | `qpu/results/train/*oracle*` (ibm_kingston) | **done** (32 circuits; 48 after the batch-1 rerun is collected) |
| 3 | Regret CDF per policy on QPU A and QPU B | H2, H4, H5 | baselines on the oracle set now; blind test after P3 | **CP2 version done** (baselines B0–B5) |
| 4 | Predicted vs measured log-MSE, sim-only vs corrected | H3 | `docs/cp2/sim_vs_hw/sim_vs_hw_y.csv` (D2.1 × kingston) | **sim-only panel done**; Stage-1/2 panels at D2.5 |
| 5 | ISA-twin vs circuit arm ranking (Spearman ρ) | H3b | twin run (P2) | after D2.6 |
| 6 | Regret vs QPU-seconds as b grows | H4 | replay (D2.5), blind test | after D2.5 / P3 |
| 7 | SHAP summary: what drives the choice | – | Stage 1 | after D2.4 |
| 8 | Uncertainty calibration curve | – | Stage 1 | after D2.4 |

### What the CP2 figures already say [paper/figures/*.json]
* **Fig. 2 (H1, ibm_kingston, 32 circuits):** 13 distinct best arms; best fixed arm `L-std|S2|M2`, mean
  regret 0.44 [0.28, 0.55] decades (cross-fitted 0.32 [0.24, 0.41]); it is the oracle on 16 % of
  circuits. The simulation shows the same picture in all ten noise variants (23–24 distinct best arms;
  cross-fitted regret 0.27–0.45) [`DATA_CARD.md`].
* **Fig. 3:** among the simple policies, B1 (IBM default) and B4 (device calibration) are the strongest:
  mean regret 0.55 and 0.58, median 0.56 and 0.49; B3 0.65; B2 0.69; random 0.81; raw 1.07. These are
  the baselines Q-RACE must beat.
* **Fig. 4:** across 744 circuit × arm pairs (31 oracle circuits with simulation rows), simulated and
  measured y correlate (Spearman 0.76) but hardware is worse by 0.59 decades on average; per circuit,
  simulation ranks the 24 arms like hardware with median ρ 0.65–0.69 in most variants and 0.49–0.51 in
  the coherent regime B. A sizable, structured sim-to-real gap is what Stage 2 must remove (H3).
  `F4-qaoa-p1-n12-s0074` has no simulation rows (routed past 14 active qubits) and is absent from Fig. 4.

---

## CRediT (draft, agreed at CP2)

| Role | Arpitha Rajeev | Sumit Tapas Chongder |
|---|---|---|
| Conceptualization | supporting | lead |
| Methodology | equal | equal |
| Software | lead | supporting |
| Investigation (simulation, HPC) | supporting | lead |
| Investigation (QPU runs) | lead | supporting (review, approval) |
| Formal analysis | lead | supporting |
| Data curation | equal | equal |
| Writing – original draft | equal | equal |
| Writing – review & editing | equal | equal |
| Supervision, project administration | – | lead |
| Resources (QPU allocation) | lead | – |
| Resources (HPC) | – | lead |
