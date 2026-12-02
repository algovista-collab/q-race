# Pre-registration (draft). Finalised and tagged v1.0-frozen at Checkpoint 2, before any blind-test QPU job.

**Version:** draft v0 (deliverable D1.8), 28 November 2026, for Checkpoint 1.
**Final version:** D2.7, committed together with the git tag `v1.0-frozen` at Checkpoint 2. The tag date
must be earlier than the first blind-test QPU job (Deliverables v1.4, rule 3).
**Authors:** Arpitha Rajeev, Sumit Tapas Chongder.

Items marked **[fix at CP2]** are decided with the Phase-2 data and written down before the freeze.
After the freeze nothing in sections 2–6 may change; any deviation is reported in section 8.

## 1. Research question

Given a circuit and today's calibration of an IBM Heron processor, can a model trained mostly on
simulations and corrected with a small number of hardware probes choose a compilation, suppression
and mitigation strategy whose error is close to the best possible (the oracle), using far less QPU
time than trying every strategy?

## 2. Hypotheses and tests

All comparisons are **paired per circuit**. Outcome: `y = log10(MSE)` over the circuit's observables at
equal cost T0 (Project Guide §6). Regret of a policy on a circuit = `y(policy) − y(oracle)` in decades.

| ID | Hypothesis | Test (one-sided unless stated) | Data |
|---|---|---|---|
| H1 | The oracle-best arm varies across circuits; the best *fixed* arm has positive regret | Cross-fitted regret: the oracle and the best fixed arm are chosen on one replicate and scored on an independent one (real repeats where available, otherwise pseudo-replicates from the reported standard errors), so shot noise alone gives ≈ 0; the 95 % circuit-level bootstrap CI must exclude 0. The plain (same-data) regret is reported alongside | Hardware oracle set (48 training circuits) and blind oracle subset (24) |
| H2 | A simulation-trained selector (Stage 1, B6) beats the best fixed policy on held-out families | Wilcoxon signed-rank on per-circuit regret, Q-RACE (sim-only) vs best fixed arm chosen on training data | Simulation, then the 24 blind oracle circuits |
| H3 | Stage-2 hardware correction reduces hardware regret compared with sim-only | Wilcoxon signed-rank, Q-RACE full vs B6 | 24 blind oracle circuits |
| H3b | ISA-twin arm rankings correlate with the circuits' own arm rankings | Spearman ρ per circuit; median ρ > 0 (Wilcoxon on ρ), report CI | Oracle circuits measured both ways |
| H4 | At equal *total* QPU time (probes included), Q-RACE achieves lower mean y than B1 and B4 | Wilcoxon signed-rank, Q-RACE vs B1 and vs B4 | 48 blind circuits on QPU A |
| H5 | Adapted on QPU A, Q-RACE (twin probes only) keeps lower regret than B1 and B4 on QPU B | Wilcoxon signed-rank | QPU B circuits (only if a second Heron QPU is available) |

Significance level α = 0.05. Holm–Bonferroni correction across the family {H2, H3, H4, H5}
(H1 and H3b are descriptive gates and are reported with CIs). Effect sizes are reported in decades
of MSE with 95 % bootstrap CIs, for every test, significant or not.

## 3. What is frozen

* **Code:** the git commit tagged `v1.0-frozen` (package version 1.0.0).
* **Model:** Stage-1 ensemble weights, Stage-2 correction model, the uncertainty rescaling factor.
* **Selector settings:** confidence width β and probe budget b. **[fix at CP2]** (tuned on the 60
  adaptive training circuits, D2.5)
* **Arms:** the 24 arms of `qrace.arms` (layouts L-std / L-na with K = 10 candidates; S0–S3; M0–M2),
  the equal-cost shot plan (`T0_SHOTS = 4096` per measurement basis, TREX calibration counted inside the
  budget) **[T0 confirmed after the P1 pilot]**.
* **Baselines:** B0 raw (`L-std|S0|M0`), B1 IBM default (`L-std|S0|M1`), B2 maximum mitigation
  (`L-na|S3|M2`), B3 physics heuristic (rule written at CP2) **[fix at CP2]**, B4 device-level calibration
  (best single arm on 6 benchmark circuits × 24 arms, D2.3), B5 random arm (expected value on the oracle
  subset), B6 Q-RACE sim-only; optional B7 LTM AI-QEM (only with Functions access).

## 4. Blind circuits

* **Families:** F7 (Trotterized Ising: three tilted-field regimes and the transverse-field regime) and
  F8 (quantum phase estimation). Neither has been run on hardware or used for training or tuning before
  the freeze (enforced in `qrace.data` and `qrace.qpu`).
* **Selection rule:** 48 circuits from the `full` suite, 24 per family, stratified over regime / step
  count / width (F7) and exact / inexact phase / width (F8), drawn with the fixed seed 2026. The exact
  list (circuit IDs) is committed in this file at the freeze. **[fix at CP2: list]**
* **Oracle subset:** 24 of the 48 (12 per family), every arm measured.

## 5. Procedure on hardware

1. Every QPU run is a manifest reviewed and approved by the lead (`qrace-qpu approve`).
2. Every job first runs on a fake backend (`qrace-qpu dry-run`).
3. Arms of one circuit are submitted together, in a seeded random order.
4. A calibration snapshot is saved with every submission; rows without a snapshot are not used.
5. Q-RACE, the baselines and the oracle for a circuit run in the same session window (same day).

## 6. Exclusion and stopping rules

* A job that fails, or returns no data, is re-submitted once from the reserve; if it fails again the
  affected circuits are excluded from every policy alike, and the exclusion is reported.
* No circuit is excluded because of its result.
* If the QPU budget runs short, the QPU-B blocks are cut first (H5 becomes exploratory); the QPU-A blind
  test is never cut.

## 7. Analysis outputs

Results tables (median regret [95 % CI], gain vs B1, top-1 accuracy, QPU-seconds per circuit) for every
policy; the 8 paper figures (Project Guide §14.2); everything regenerated by script from stored rows.

## 8. Deviations

Any deviation from this document after the freeze is listed here with its date and reason, and is
reported in the paper.

| Date | Deviation | Reason |
|---|---|---|
| — | — | — |
