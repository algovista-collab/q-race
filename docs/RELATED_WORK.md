# Related work: table v1 (deliverable D1.8)

Status: **v1, 28 November 2026**, for Checkpoint 1. Owner: Arpitha (reads and verifies), Sumit (reviews).
Re-verify every row in the submission week (Project Guide §14.3).

**The question every reviewer asks:** *how is Q-RACE different from X?* Each ingredient of Q-RACE
exists somewhere. What we have not found is a system that makes the **whole cross-layer decision**
(layout + suppression + mitigation) **per circuit**, compares strategies at **equal cost**, works
under an **explicit QPU budget**, and is evaluated against an **exhaustive oracle on real
hardware**. We write "to our knowledge, no prior work jointly…", never "first".

## Comparison table

Legend: ● addressed · ◐ partly / in a limited setting · ○ not addressed.
"Real-HW eval." = evaluated on real quantum hardware. "Budget" = an explicit QPU-time budget in the decision.

| Work | Compile | Suppress | Mitigate | Per circuit | Real-HW eval. | Budget | Open | What it does | How Q-RACE differs |
|---|---|---|---|---|---|---|---|---|---|
| MQT Predictor [2, 3] | ● | ○ | ○ | ● | ◐ | ○ | ● | ML picks device and compiler passes from calibration-based figures of merit | Q-RACE also chooses suppression and mitigation, and scores them by measured equal-cost error |
| Mapomatic [6] | ● | ○ | ○ | ● | ● | ○ | ● | Scores candidate layouts with calibration data | Layout is one of three layers in Q-RACE; our L-na arm is a Mapomatic-style baseline inside the arm space |
| Mitiq Calibrator [4] | ○ | ○ | ● | ◐ | ◐ | ○ | ● | Tries mitigation settings on benchmark circuits; picks one per device | Device-level choice = our baseline **B4**; Q-RACE chooses per circuit |
| QuEst [5] | ○ | ○ | ○ | ● | ◐ | ○ | ● | Graph transformer predicts circuit fidelity | Predicts reliability but chooses no strategy |
| Learned DD, GADD [7] | ○ | ◐ | ○ | ● | ● | ◐ | ? | Genetic search for DD sequences in dynamic circuits | One technique (DD) searched in depth; Q-RACE selects across layers |
| CMAB-ZNE [8] | ○ | ○ | ◐ | ◐ | ◐ | ● | ? | Contextual bandit picks ZNE fold sets; mostly simulation | Only ZNE settings; no equal-cost comparison with other layers |
| GSC-QEMit [9] | ○ | ○ | ◐ | ◐ | ○ | ◐ | ? | Bandit picks an abstract mitigation "intensity"; simulation only | No hardware oracle; no layout or suppression |
| ML-QEM, Liao et al. [10] | ○ | ○ | ◐ | ● | ● | ○ | ◐ | ML *is* the mitigator (predicts ideal values) | Does not select among techniques; could be an arm |
| LTM AI-QEM [24] | ○ | ○ | ◐ | ● | ● | ○ | ○ | Deep network predicts a correction factor per Pauli term; no extra QPU time; Heron only | One mitigation technique, closed-source; optional baseline **B7** |
| **Q-RACE (ours)** | ● | ● | ● | ● | ● | ● | ● | Joint per-circuit selection of 24 arms at equal cost, budgeted probing with ISA twins, oracle regret on IBM Heron | |

### Commercial Qiskit Functions (circuit functions), catalogue read on 28 November 2026

These automate suppression or mitigation as closed services, available on Premium or Flex plans.
They cannot be studied or reproduced, so they are discussed, not re-implemented. Any of them can be an
additional *arm* or *baseline* if the allocation includes Functions access (Kick-off item K4).

| Function (vendor) | Catalogue description (paraphrased) | Layer | Relation to Q-RACE |
|---|---|---|---|
| AI-QEM (LTM) [24] | AI model mitigates errors with no additional QPU runtime | Mitigate | Optional baseline B7 |
| Orbit (Quantum Elements) | Low-overhead dynamical decoupling | Suppress | A stronger S1 candidate; future arm |
| Performance Management (Q-CTRL) [23] | Automated, AI-driven error suppression without sampling overhead | Suppress (+ compile, per vendor docs) | A fixed vendor policy; comparable to "always suppress" |
| QESEM (Qedma) [23] | Characterisation, transpilation and unbiased mitigation | Compile + mitigate | Heavy characterisation; outside our equal-cost budget |
| Tensor-Network Error Mitigation (Algorithmiq) | Tensor-network mitigation with low shot overhead | Mitigate | Candidate mitigation arm for future work |

None of these chooses, per circuit and under a QPU budget, *which* combination of layers to use;
each is one strategy. Q-RACE is the layer above: a selector that could include them as arms.

### IBM's own primitives

The client-side Estimator (qiskit-ibm-runtime ≥ 0.50) lets users **set** layout, DD, twirling,
TREX and ZNE options [20, 21]. It does not choose them per circuit. Its default (resilience level 1,
TREX) is our baseline **B1**.

## Claims we make, and where they are tested

| Claim (paper) | Evidence | Hypothesis |
|---|---|---|
| The best arm differs between circuits on hardware | 48-circuit hardware oracle (D1.6/D2.2), heatmap (D1.7) | H1 |
| A simulation-trained selector beats the best fixed policy on unseen families | Blind test on F7/F8 (D3.1) | H2 |
| A small hardware correction closes the sim-to-real gap; ISA twins rank arms faithfully | Stage 2 (D2.5), twin fidelity (D2.6) | H3, H3b |
| At equal total QPU time, Q-RACE beats IBM's default (B1) and device-level calibration (B4) | Blind test (D3.1) | H4 |
| The advantage transfers to a second QPU | QPU B (D3.2), if available | H5 |

## Wording rules

* "To our knowledge, no prior work jointly selects…" — never "first".
* Contribution C2 (Clifford-twin probing) must be positioned against Clifford data regression
  (Czarnik et al. [17]) and learning-based mitigation [10]: CDR *corrects* expectation values with
  near-Clifford training circuits; we *rank execution strategies* with a post-transpile twin.
* Every row is our reading of the paper; Arpitha re-checks each one against the paper itself.

## References

Numbering follows the Project Guide v1.7 (§15.3).

* [2] N. Quetschlich, L. Burgholzer, R. Wille, "MQT Predictor," ACM Trans. Quantum Comput.; arXiv:2310.06889.
* [3] N. Quetschlich, L. Burgholzer, R. Wille, "Predicting good quantum circuit compilation options," IEEE QSW 2023; arXiv:2210.08027.
* [4] R. LaRose et al., "Mitiq," Quantum 6, 774 (2022); Mitiq Calibrator documentation.
* [5] H. Wang et al., "QuEst," arXiv:2210.16724 (2022).
* [6] P. D. Nation, M. Treinish, "Suppressing quantum circuit errors due to system variability," PRX Quantum 4, 010327 (2023).
* [7] C. Tong et al., "Learning error suppression strategies for dynamic quantum circuits," arXiv:2604.18734 (2026).
* [8] R. Rahman, D. C. Nguyen, "Adaptive zero-noise extrapolation: a contextual multi-armed bandits approach," arXiv:2608.06426 (2026).
* [9] S. Szachara et al., "GSC-QEMit," arXiv:2604.24551 (2026).
* [10] H. Liao et al., "Machine learning for practical quantum error mitigation," Nat. Mach. Intell. 6, 1478 (2024).
* [17] P. Czarnik et al., "Error mitigation with Clifford quantum-circuit data," Quantum 5, 592 (2021).
* [20] IBM Quantum documentation: execution modes; error mitigation and suppression techniques; qiskit-ibm-runtime release notes.
* [21] IBM Quantum blog, "Directed execution: same performance, more control" (Oct 2026).
* [23] IBM Qiskit Functions catalog, quantum.cloud.ibm.com/functions (read 28 Nov 2026).
* [24] LTM, "AI-QEM by LTM," IBM Quantum Documentation (accessed 12 Nov 2026).
