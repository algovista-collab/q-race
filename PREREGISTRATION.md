# Pre-registration

**Version:** v1.0-rc3, 2 January 2027 (D2.7). Replaces draft v0 (D1.8, 28 November 2026).
**Status:** final text except the items marked **[at freeze]**, which are filled in from D2.4–D2.5 in
the commit that carries the git tag `v1.0-frozen`. The tag date must be earlier than the first blind-test
QPU job (Deliverables v1.4, rule 3; enforced in code: `qrace-qpu submit` refuses held-out circuits
until the tag exists).
**Authors:** Arpitha Rajeev, Sumit Tapas Chongder.

After the freeze nothing in sections 2–7 may change; any deviation is listed in section 9 with its date
and reason, and reported in the paper.

## 1. Research question

Given a circuit and today's calibration of an IBM Heron processor, can a model trained mostly on
simulations and corrected with a small number of hardware probes choose a compilation, suppression
and mitigation strategy whose error is close to the best possible (the oracle), using far less QPU
time than trying every strategy?

## 2. Hypotheses and tests

All comparisons are **paired per circuit**. Outcome: `y = log10(MSE)` over the circuit's observables at
equal cost T0 (`qrace.data`). Regret of a policy on a circuit = `y(policy) − y(oracle)` in decades,
where the oracle is the best of the 24 measured arms.

| ID | Hypothesis | Primary test (one-sided unless stated) | Data |
|---|---|---|---|
| H1 | The oracle-best arm varies across circuits; the best *fixed* arm has positive regret | Cross-fitted regret of the best fixed arm (arm chosen on one pseudo-replicate drawn from the reported standard errors, scored on an independent one; `qrace.eval.h1_crossfit`); the 95 % circuit-level bootstrap CI must exclude 0. Plain regret reported alongside | 48 training oracle circuits (QPU A, before the freeze) and the 24 blind oracle circuits (QPU A) |
| H2 | A simulation-trained selector (Stage 1 = B6) beats the best fixed arm on held-out families | Wilcoxon signed-rank on per-circuit regret, B6 vs the best fixed arm, where the best fixed arm is chosen on the 48 training oracle circuits | Primary: 24 blind oracle circuits (QPU A). Secondary: the sealed F7/F8 simulation rows, per noise variant (best fixed arm chosen on the training simulation rows of that variant) |
| H3 | Stage-2 hardware correction reduces hardware regret compared with sim-only | Wilcoxon signed-rank on per-circuit regret, Q-RACE full vs B6 | 24 blind oracle circuits (QPU A) |
| H3b | ISA-twin arm rankings correlate with the circuits' own arm rankings | Spearman ρ over the 24 arms, per circuit; Wilcoxon on ρ (median ρ > 0), median ρ with bootstrap CI | 12 training oracle circuits, each circuit and its ISA twins measured in the same session before the freeze (section 5.3); descriptive gate |
| H4 | At equal *total* QPU time (probes included), Q-RACE achieves lower `y` than B1 and B4 | Two Wilcoxon signed-rank tests on per-circuit `y` difference (equal-time adjusted, section 7.2): Q-RACE vs B1, Q-RACE vs B4 | 48 blind circuits, QPU A |
| H5 | Adapted on QPU A, Q-RACE (twin probes on QPU B only) keeps lower `y` than B1 and B4 on QPU B | Two Wilcoxon signed-rank tests as in H4 | 32 blind circuits, QPU B. Research track: cut first if the budget runs short (section 6) |

Significance level α = 0.05. **Holm–Bonferroni across the six confirmatory tests** {H2, H3, H4 vs B1,
H4 vs B4, H5 vs B1, H5 vs B4}. H1 and H3b are descriptive gates reported with CIs. Effect sizes in
decades of MSE with 10,000-resample circuit-level bootstrap 95 % CIs, for every test, significant or not.
Regret on the oracle subsets is reported for H4 and H5 as a secondary measure.

If a hypothesis fails we report it as planned (Project Guide §11.1): H1 → "a fixed policy is near-optimal
on Heron"; H2 → which features or families break prediction; H3 → size and structure of the sim-to-real
gap; H3b → fall back to model-only selection (b = 0) and analyse which circuit traits break the proxy;
H4 → when probing does not pay for itself; H5 → how device-specific the learned policy is.

## 3. What is frozen

* **Code:** the commit tagged `v1.0-frozen` (package version 1.0.0). The git tag is the timestamp.
* **Data used for training and tuning:** QRD v1 training rows (D2.1: 74,988 rows, 315 circuits, F1–F6;
  archive SHA-256 `3d8ba6b0…d757ab`, see `DATA_CARD.md`) and the hardware rows of the 48 training
  oracle circuits, the B4 calibration, the drift repeats and the twin runs on ibm_kingston.
* **Model:** Stage-1 ensemble (LightGBM, 5 members, each trained on its own bootstrap sample of
  circuits, `qrace.models`) and Stage-2 correction (ridge on the 8 inputs of
  `qrace.select.STAGE2_FEATURES`, fitted on the 48-circuit hardware oracle set). Their files and
  SHA-256 are listed here. **[at freeze]**
* **Uncertainty used by Stage 3:** one constant prior σ for every arm: the standard deviation of the
  arm-to-arm Stage-2 errors on hardware (leave-one-circuit-out, each circuit's mean error removed), so
  that ≈ 68 % fall within μ ± σ. A probe updates only the probed arm (normal–normal update with the
  twin-vs-circuit variance from the twin session), and each arm is probed at most once. The Stage-1
  ensemble spread is reported but not used, because it does not follow the error (D2.4 v2: Spearman
  ρ(σ, |error|) = 0.04 overall and −0.14 within a circuit). **[at freeze: σ = …]**
* **Selector settings:** confidence width β and probe budget b, chosen by the rule of section 5.3.
  **[at freeze: β = …, b = …]**
* **Arms:** the 24 arms of `qrace.arms`: layouts L-std / L-na (K = 10 candidates, ESP × T2 idle score);
  S0 none, S1 DD (XY4), S2 gate + measurement twirling, S3 DD + twirling; M0 none, M1 TREX, M2 TREX + ZNE
  (noise factors 1, 3, 5; exponential fit, linear fallback). Equal cost: `T0_SHOTS = 4096` per
  measurement basis, TREX calibration shots counted inside the budget (decided 30 Nov 2026).
  Fractional gates off.
* **Baselines (each picks one arm per circuit; `qrace.baselines`):**
  B0 raw `L-std|S0|M0`; B1 IBM default `L-std|S0|M1`; B2 maximum mitigation `L-na|S3|M2`;
  **B3 physics rule** = the arm with the lowest predicted bias² + variance from the circuit's ESP, idle
  and readout features (`qrace.baselines.b3_pick`; candidates: twirling exactly when ZNE is used, 12 arms;
  one constant, `B3_SINGLE_QUBIT_ERROR_RATIO = 0.1`; nothing fitted to data);
  **B4 device-level calibration** = the arm with the lowest mean `y` on the 6 B4 calibration circuits
  × 24 arms measured on the same QPU (QPU A: `L-std|S1|M2`, measured 22 Dec 2026; QPU B: measured in P3
  before its blind circuits); B5 random arm (expected value: mean `y` over the 24 arms);
  B6 Q-RACE sim-only (Stage 1, no probes). Optional B7 (LTM AI-QEM) only with Qiskit Functions access;
  exploratory, not in the Holm family.

## 4. Blind circuits

* **Families:** F7 (Trotterized Ising: weak, near-Clifford, chaotic tilted-field regimes and the
  transverse-field regime) and F8 (quantum phase estimation, exact and inexact phases). Neither has been
  run on hardware or used for training or tuning (enforced in `qrace.data` and `qrace.qpu`). Their
  simulation rows (35,760) are sealed and were counted from file metadata only.
* **Width:** at most 12 qubits (`BLIND_MAX_QUBITS`), the width range of every hardware row used for
  training, so a blind result cannot be blamed on width extrapolation.
* **Selection rule (fixed before anyone has seen a held-out result):** `qrace.qpu.blind_order(seed=2026)`.
  Pool: held-out circuits of the `full` suite with ≤ 12 qubits, one per distinct circuit content
  (58 F7, 78 F8). Two-level stratified round-robin with seeded shuffles: inside each primary stratum
  (F7 field regime; F8 exact or inexact phase) the widths are visited in turn, then the primary strata
  are interleaved. Every prefix is balanced over the primary strata. Uses only circuit ids, widths and
  parameters, never a simulated or measured value.
* **Sets (all prefixes of the same order, per family):**

| Set | Per family | Circuits | QPU | Use |
|---|---|---|---|---|
| Blind set A | first 24 | 48 | A | H4 (all), Q-RACE and baselines run on each |
| Blind oracle subset A | first 12 | 24 | A | all 24 arms measured: H1, H2, H3, regret |
| Blind set B | first 16 | 32 | B | H5 |
| Blind oracle subset B | first 8 | 16 | B | all 24 arms measured: regret on QPU B |

* **The list** (reproduced by `qrace.qpu.select_blind_circuits()`; test `test_blind_selection_is_fixed_balanced_and_heldout_only`):

| # | F7 circuit (regime, qubits, Trotter steps) | Subsets | F8 circuit (phase, qubits) | Subsets |
|---|---|---|---|---|
| 1 | `F7-ising-weak-n08-t8-s0044` (weak, 8, 8) | A-oracle, B-oracle, B | `F8-qpe-inexact-n06-s0046` (inexact, 6) | A-oracle, B-oracle, B |
| 2 | `F7-ising-transverse-n08-t6-s0023` (transverse, 8, 6) | A-oracle, B-oracle, B | `F8-qpe-exact-n04-s0060` (exact, 4) | A-oracle, B-oracle, B |
| 3 | `F7-ising-chaotic-n12-t6-s0018` (chaotic, 12, 6) | A-oracle, B-oracle, B | `F8-qpe-inexact-n08-s0057` (inexact, 8) | A-oracle, B-oracle, B |
| 4 | `F7-ising-near-clifford-n10-t1-s0045` (near-clifford, 10, 1) | A-oracle, B-oracle, B | `F8-qpe-exact-n10-s0063` (exact, 10) | A-oracle, B-oracle, B |
| 5 | `F7-ising-weak-n12-t8-s0004` (weak, 12, 8) | A-oracle, B-oracle, B | `F8-qpe-inexact-n12-s0069` (inexact, 12) | A-oracle, B-oracle, B |
| 6 | `F7-ising-transverse-n04-t4-s0007` (transverse, 4, 4) | A-oracle, B-oracle, B | `F8-qpe-exact-n08-s0032` (exact, 8) | A-oracle, B-oracle, B |
| 7 | `F7-ising-chaotic-n10-t1-s0010` (chaotic, 10, 1) | A-oracle, B-oracle, B | `F8-qpe-inexact-n10-s0028` (inexact, 10) | A-oracle, B-oracle, B |
| 8 | `F7-ising-near-clifford-n06-t2-s0001` (near-clifford, 6, 2) | A-oracle, B-oracle, B | `F8-qpe-exact-n12-s0004` (exact, 12) | A-oracle, B-oracle, B |
| 9 | `F7-ising-weak-n04-t2-s0056` (weak, 4, 2) | A-oracle, B | `F8-qpe-inexact-n04-s0025` (inexact, 4) | A-oracle, B |
| 10 | `F7-ising-transverse-n06-t1-s0015` (transverse, 6, 1) | A-oracle, B | `F8-qpe-exact-n06-s0001` (exact, 6) | A-oracle, B |
| 11 | `F7-ising-chaotic-n04-t4-s0042` (chaotic, 4, 4) | A-oracle, B | `F8-qpe-inexact-n06-s0026` (inexact, 6) | A-oracle, B |
| 12 | `F7-ising-near-clifford-n12-t6-s0053` (near-clifford, 12, 6) | A-oracle, B | `F8-qpe-exact-n04-s0030` (exact, 4) | A-oracle, B |
| 13 | `F7-ising-weak-n10-t4-s0052` (weak, 10, 4) | B | `F8-qpe-inexact-n08-s0017` (inexact, 8) | B |
| 14 | `F7-ising-transverse-n12-t2-s0011` (transverse, 12, 2) | B | `F8-qpe-exact-n10-s0073` (exact, 10) | B |
| 15 | `F7-ising-chaotic-n08-t6-s0058` (chaotic, 8, 6) | B | `F8-qpe-inexact-n12-s0009` (inexact, 12) | B |
| 16 | `F7-ising-near-clifford-n08-t4-s0037` (near-clifford, 8, 4) | B | `F8-qpe-exact-n08-s0022` (exact, 8) | B |
| 17 | `F7-ising-weak-n06-t8-s0064` (weak, 6, 8) | – | `F8-qpe-inexact-n10-s0038` (inexact, 10) | – |
| 18 | `F7-ising-transverse-n10-t2-s0031` (transverse, 10, 2) | – | `F8-qpe-exact-n12-s0034` (exact, 12) | – |
| 19 | `F7-ising-chaotic-n06-t1-s0050` (chaotic, 6, 1) | – | `F8-qpe-inexact-n04-s0035` (inexact, 4) | – |
| 20 | `F7-ising-near-clifford-n04-t8-s0049` (near-clifford, 4, 8) | – | `F8-qpe-exact-n06-s0071` (exact, 6) | – |
| 21 | `F7-ising-weak-n08-t4-s0072` (weak, 8, 4) | – | `F8-qpe-inexact-n06-s0076` (inexact, 6) | – |
| 22 | `F7-ising-transverse-n08-t2-s0051` (transverse, 8, 2) | – | `F8-qpe-exact-n04-s0010` (exact, 4) | – |
| 23 | `F7-ising-chaotic-n12-t2-s0046` (chaotic, 12, 2) | – | `F8-qpe-inexact-n08-s0027` (inexact, 8) | – |
| 24 | `F7-ising-near-clifford-n10-t4-s0017` (near-clifford, 10, 4) | – | `F8-qpe-exact-n10-s0033` (exact, 10) | – |

SHA-256 of the 48 ids (one per line, this order): 986be7366db9f5e2be10a4e55abfea7a0dee177efe40c2799eae628263dbc38b

  Balance of the 48: F7 6 per field regime, widths 4–12 (4, 4, 6, 5, 5 at 4, 6, 8, 10, 12 qubits);
  F8 12 exact and 12 inexact, widths 4–12 (5, 5, 5, 5, 4).

## 5. Procedure on hardware

### 5.1 Every run

1. Every QPU run is a manifest built from a clean commit and approved by the lead (`qrace-qpu approve`,
   content SHA-256); usage is logged in `qpu/QPU_LOG.csv`.
2. Every manifest first runs end-to-end on a fake backend (`qrace-qpu dry-run`).
3. Arms of one circuit are submitted together, in a seeded random order.
4. A calibration snapshot is saved with every submission; rows without a snapshot are not used.
5. On each QPU, Q-RACE (probes and final run), the baselines and the oracle arms for a circuit run in
   the same session window (same day).

### 5.2 QPUs

* **QPU A: `ibm_kingston`** (IBM Heron r2). ibm_marrakesh, the original QPU A, was retired by IBM on
  15 Dec 2026; its Phase-1 data (pilot, 16-circuit oracle) is kept as a second-device sample.
* **QPU B: `ibm_fez`** (IBM Heron r2), the other Heron QPU on our instance. If it is unavailable in P3,
  H5 is reported as not run.

### 5.3 Before the freeze (Phase 2, training circuits only)

* **Oracle set:** 48 training circuits × 24 arms on QPU A (batch 2: 32 circuits, 22 Dec; batch 1 rerun:
  16 circuits, 23 Dec). B4 calibration: 6 circuits × 24 arms (22 Dec).
* **Drift repeats:** `select_drift_circuits()` (F1-ghz-n12-s0004, F4-qaoa-p2-n10-s0010,
  F5-hea-r2-n04-s0007) × 24 arms on two other days (≈ 29–30 Dec and ≈ 5 Jan); day 0 = 23 Dec.
* **Twin session (H3b and β, b tuning):** the 12 circuits of `select_twin_circuits()` (4 each of F3,
  F4, F5, picked by a fixed rule from the oracle set). For each circuit and arm, the transpiled (ISA)
  circuit is made once with QPU A's calibration on the planning day and stored in the manifest (QPY),
  together with its ISA twin; **the circuits and their twins run in the same session**, so every
  twin is compared with exactly the circuit it was made from, measured on the same day. 12 × 24 twins
  + 10 × 24 circuits = 528 evaluations; the two drift circuits among the 12 (F4-qaoa-p2-n10-s0010,
  F5-hea-r2-n04-s0007) are measured by drift repeat #2, submitted in the same session. Reason: drift
  repeat #1 (29 Dec) changed the 24-arm ranking of the same circuits beyond shot noise within six
  days (Spearman ρ 0.39–0.76 vs 0.78–0.96 from shot noise alone), so twins measured on another day
  than the circuit would mix twin fidelity with drift. F1, F2 and F6 are Clifford, so their twin is
  the circuit itself. From now on every submission stores its transpiled circuits (QPY).
* **Tuning rule for β and b (D2.5):** Stage 3 is replayed offline on the training oracle circuits with
  twin measurements (the 12 twin-session circuits, with circuit and twin from the same session, plus
  the 24 Clifford oracle circuits whose probe value is a pseudo-replicate drawn from the measured
  estimate and standard error), with the Stage-2 model refitted
  leave-one-circuit-out. Grid: β ∈ {0, 0.5, 1, 1.5, 2, 3}, b ∈ {0, 1, 2, 3}. Chosen: the (β, b) with the
  largest mean equal-time-adjusted gain over B1 (section 7.2), the H4 objective; ties go to the smaller b,
  then the smaller β. The validation plot (gain and regret vs b, per β) is committed with the freeze.

### 5.4 After the freeze (Phase 3)

| Block | QPU | Evaluations (b ≤ 3) | Minutes at 2.2 s/eval |
|---|---|---|---|
| Blind oracle subset A: 24 × 24 arms | A | 576 | 21.1 |
| Q-RACE probes on 48 blind circuits (≤ b each) | A | ≤ 144 | ≤ 5.3 |
| Q-RACE final + B0, B1, B2, B4 on the 24 non-oracle blind circuits (distinct picks only) | A | ≤ 120 | ≤ 4.4 |
| B4 calibration on QPU B: 6 × 24 | B | 144 | 5.3 |
| Blind oracle subset B: 16 × 24 | B | 384 | 14.1 |
| Q-RACE probes on 32 circuits (≤ b each) | B | ≤ 96 | ≤ 3.5 |
| Q-RACE final + B1, B4 on the 16 non-oracle circuits | B | ≤ 48 | ≤ 1.8 |
| **Total** | | **≤ 1,512** | **≤ 55.5** |

On oracle subsets the baselines' and Q-RACE's final arms are looked up among the measured arms (same
session); only Q-RACE's probes are extra runs. On QPU B, Q-RACE uses the QPU-A model (Stages 1 + 2) and
probes only ISA twins on QPU B.

## 6. Budget, exclusion and stopping rules

* **Allocation:** 170 QPU minutes. Used before P2: 17.97 (P1, ibm_marrakesh). **P2 cap 80 min** (plan
  ≈ 78: 54.0 used by 29 Dec (oracle batches, B4, drift #1) + 4.4 drift #2 + 19.4 twin session).
  **P3 cap 60 min** (plan ≤ 55.5, an upper bound with b = 3 and no repeated picks;
  `PHASE_CAPS_MINUTES` in `qrace.qpu`). Planned total ≈ 151 min; reserve ≈ 19 min (≈ 11 %), 14 min if
  P3 uses its full cap; the first cut below frees ≈ 7 min more.
* **If the budget runs short,** cut in this order: (1) QPU-B oracle subset 16 → 8 circuits; (2) all
  QPU-B blocks (H5 becomes not run); never the QPU-A blind set or its oracle subset. Unused reserve after
  P3 may enlarge the oracle subsets with the next circuits of the blind order (reported as exploratory).
* A job that fails or returns no data is re-submitted once from the reserve; if it fails again the
  affected circuits are excluded from every policy alike, and the exclusion is reported.
* No circuit is excluded because of its result. Non-finite estimates (e.g. a diverging ZNE fit) are kept:
  their MSE is `inf` and `y` is clipped at log10(4), the worst possible value.

## 7. Analysis

### 7.1 Outputs

Results tables (median regret [95 % CI], gain vs B1, top-1 / top-3 accuracy, QPU-seconds per circuit) for
every policy on QPU A and QPU B; the 8 paper figures (Project Guide §14.2); everything regenerated by
script from stored rows (`qrace-eval`, `paper/`). Hardware results are always reported with backend
names, calibration timestamps and job IDs.

### 7.2 Equal total QPU time (H4, H5)

Q-RACE spends probe time that B1 and B4 do not. Instead of extra baseline runs, each baseline is credited
with Q-RACE's total QPU time on that circuit through its measured standard errors: with
r = (QPU-seconds of Q-RACE's probes and final run) / (QPU-seconds of the baseline's run), the baseline's
squared error per observable at r × T0 is estimated as (estimate − ideal)² − (1 − 1/r) · std_err²
(bias unchanged, variance divided by r), then averaged and clipped exactly as `y`. Unadjusted results are
reported alongside.

### 7.3 Ablations (exploratory)

No hardware features; no timing features; no physics features; greedy selection (β = 0); b ∈ {0, 1, 2, 3};
leave-one-regime-out; model class (ridge / random forest / LightGBM); Stage 3 with the rescaled
Stage-1 ensemble spread instead of the constant σ. Not in the Holm family.

## 8. Changes from draft v0 (before the freeze)

| Date | Change | Reason |
|---|---|---|
| 22 Dec 2026 | QPU A: ibm_marrakesh → ibm_kingston | ibm_marrakesh retired by IBM (15 Dec) |
| 22–23 Dec 2026 | Allocation 120 → 170 min; P1 cap 20, P2 cap 32.4 → 70 min | Measured cost 2.2–2.5 s per evaluation (plan 1.5 s); see `LOG.md` |
| 25 Dec 2026 | Blind circuits fixed: ≤ 12 qubits, two-level stratified order, list in section 4 | [fix at CP2] item |
| 25 Dec 2026 | B3 rule written (`qrace.baselines`); B4 on QPU B measured on QPU B | [fix at CP2] item |
| 25 Dec 2026 | H3b data: 12 twin-run circuits; β, b tuned by offline replay (section 5.3) instead of 60 adaptive QPU circuits | Same information for less QPU time; every probe outcome measured, so any (β, b) can be evaluated |
| 25 Dec 2026 | H4/H5 equal-time adjustment defined (section 7.2); H5 tests `y` on 32 circuits | Makes "equal total QPU time" computable without extra baseline runs |
| 25 Dec 2026 | P3 cap 40 → 60 min; QPU B = ibm_fez | Measured cost; second Heron QPU on our instance |
| 31 Dec 2026 | Twin run → twin session: circuits and twins transpiled once, stored in the manifest, run in the same session (528 evaluations + drift #2); P2 cap 70 → 80 min | Drift #1 showed the arm ranking moves within days; the oracle runs did not store their transpiled circuits |
| 2 Jan 2027 | Stage 1 members trained on circuit bootstrap samples; Stage 3 uses one constant hardware σ instead of the rescaled ensemble spread | D2.4 v2: bagging lowered regret (0.602 → 0.572) but the spread still does not follow the error (ρ 0.04 overall, −0.14 within a circuit) |

## 9. Deviations (after the freeze)

Any deviation from this document after the freeze is listed here with its date and reason, and is
reported in the paper.

| Date | Deviation | Reason |
|---|---|---|
| — | — | — |

## 10. Freeze checklist (D2.7, before the first P3 job)

- [ ] D2.4 Stage 1 trained on QRD v1 training rows; results with CIs committed.
- [ ] D2.5 Stage 2 fitted on the 48-circuit oracle set; β and b chosen by section 5.3; plot committed.
- [ ] Model files and their SHA-256 listed in section 3; β and b filled in.
- [ ] Version 1.0.0; CI green; `qrace-qpu` P3 manifests generated from the tagged commit.
- [ ] Tag `v1.0-frozen` pushed (annotated, message = this file's SHA-256); date earlier than the first
      P3 job.
