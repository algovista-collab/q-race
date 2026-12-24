# Roadmap

Deliverables follow the project's *Deliverables & Checkpoints* plan (QAMP 2026, v1.4).
Each module is added in its own pull request with tests and documentation.

| ID | Deliverable | Module | Status |
|---|---|---|---|
| D1.1 | Repository, CI, pinned environment (laptop + HPC) | repository | **done** |
| D1.2 | Benchmark suite F1–F8, Clifford twins, exact ideal values | `qrace.bench` | **done** |
| D1.3 | 24-arm execution adapter with equal-cost shot accounting; ISA twins | `qrace.arms`, `qrace.run`, `qrace.probes` | **done** |
| D1.4 | Feature extractor v1 (circuit, timing, hardware, physics) | `qrace.features` | **done** (Arpitha, 30 Nov) |
| D1.5 | Noise regimes A–E and pilot simulation dataset | `qrace.noise`, `qrace.data`, `qrace.pipeline` | **done**: HPC pilot 16,080 rows, 109.4 s/row (30 Nov) |
| D1.6 | QPU pilot and first hardware oracle batch | `qrace.qpu`, `qpu/` | **code done**; manifests to review, then submit |
| D1.7 | Hardware heatmap (circuits × arms) | `qrace.eval` | **code done**; figure after D1.6 |
| D1.8 | Related-work table v1 and pre-registration draft v0 | `docs/RELATED_WORK.md`, `PREREGISTRATION.md` | **done** (lead review pending) |
| D2.1 | Full simulation dataset QRD v1 and data card | `qrace.pipeline`, `DATA_CARD.md` | **done**: 110,748 rows (74,988 training + 35,760 sealed), 24 Dec |
| D2.2 | 48-circuit hardware oracle and drift repeats | `qrace.qpu` | 32 + 16 circuits on ibm_kingston (23 Dec); drift repeats ~29–30 Dec, ~5 Jan |
| D2.3 | Baselines B0–B5 incl. B4 | `qrace.baselines` | **done** on ibm_kingston (22 Dec) |
| D2.4 | Stage 1 with CIs | `qrace.models` | code done; run on QRD v1 |
| D2.5 | Stages 2–3, β and b | `qrace.select` | rule pre-registered (replay tuning) |
| D2.6 | ISA-twin fidelity (H3b) | `qrace.qpu.select_twin_circuits` | circuits fixed; twin run to do |
| D2.7 | Freeze tag + pre-registration | `PREREGISTRATION.md` | **v1.0-rc1** (25 Dec); model, β, b at the freeze |
| D2.8 | Passport v1 + paper skeleton | `paper/` | skeleton and figures 1–4 done (25 Dec); passports to do |
| D3.x | Blind test, release v1.0, tutorials, showcase | all | Phase 3 |

## Conventions carried into later modules

* Benchmark instances are consumed through `qrace.bench.load_suite` / `build_suite` and identified
  by `circuit_id`; every dataset row keys on it.
* Held-out families (F7, F8) are filtered by `instance.split == "heldout"`. Their simulation rows are
  written only to `sealed_heldout/` and their QPU runs are refused before the freeze tag exists.
* **Hardware probes use ISA twins** (`qrace.run.isa_twin`, with observables and ideal values from
  `qrace.probes.make_isa_probe`): made after transpilation, never re-transpiled. The abstract twins of
  `qrace.bench.twin_instance` are used in simulation and as family F6.
* One dataset row = one evaluation (circuit, arm, noise variant or QPU job); schema in `qrace.data`.
