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
| D2.x | Full dataset, Stages 1–3, freeze and pre-registration | `qrace.models`, `qrace.select` | Phase 2 |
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
