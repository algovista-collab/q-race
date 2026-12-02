# Q-RACE: Quantum Reliability-Aware Compilation & Execution

[![CI](https://github.com/algovista-collab/q-race/actions/workflows/ci.yml/badge.svg)](https://github.com/algovista-collab/q-race/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

No single way of running a quantum circuit is best for every circuit. Q-RACE learns which
combination of qubit layout, error suppression and error mitigation gives a specific circuit
the lowest error on an IBM Quantum processor, under a strict QPU-time budget.

Part of the Qiskit Advocate Mentorship Program (QAMP) 2026.

Mentee: Arpitha Rajeev.

Project lead and mentor: Sumit Tapas Chongder (QIC Centre, IIT Jodhpur).

> **Status (Checkpoint 1, presentation on 16 December 2026):** D1.1–D1.5, D1.7 tooling and D1.8 are done;
> the QPU pilot and first oracle batch (D1.6) are ready to submit after review. See
> [`docs/cp1/ACCEPTANCE.md`](docs/cp1/ACCEPTANCE.md) and the [roadmap](docs/ROADMAP.md).

## How it works

Every circuit can be run with **24 arms** = 2 layouts × 4 suppression × 3 mitigation settings:

| Layout | Suppression | Mitigation |
|---|---|---|
| L-std: IBM preset, optimisation level 3 | S0 none · S1 DD (XY4) · S2 gate + measurement twirling · S3 DD + twirling | M0 none · M1 TREX · M2 TREX + ZNE (1, 3, 5; exponential) |

All arms of a circuit get the **same shot budget** (`qrace.arms.shot_plan`), and each is scored by
`y = log10(MSE)` over observables whose ideal values are known exactly. Q-RACE predicts `y` for every
arm from simulation (five noise regimes), corrects the prediction with a few hardware probes on the
circuit's **ISA twin** (its transpiled form with `rz` angles snapped to Clifford values), and picks an arm.

## Install

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/algovista-collab/q-race.git
cd q-race
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock   # exact pinned versions (laptop, HPC and CI alike)
pip install -e . --no-deps
pytest -q
```

`requirements.lock` is a universal lock made with
`uv pip compile pyproject.toml --extra dev --extra data --extra plot --universal --python-version 3.11`.
Package extras: `data` (pandas, pyarrow), `plot` (matplotlib), `dev` (pytest, pytest-cov, ruff).

## Command-line tools

| Command | Deliverable | What it does |
|---|---|---|
| `qrace-bench build / verify / summary` | D1.2 | build the benchmark suites (F1–F8) and re-check every ideal value |
| `qrace-data plan / run / validate / summary` | D1.5 | simulate (circuit × noise variant × 24 arms) and write QRD rows |
| `qrace-qpu plan / approve / dry-run / submit / collect / status` | D1.6 | QPU runs behind a review gate, with a QPU-minutes log |
| `qrace-eval heatmap` | D1.7 | circuits × arms regret heatmap and H1 statistics |

## Quick start (Python)

```python
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
from qrace.arms import Arm
from qrace.bench import make_instance
from qrace.features import extract_features
from qrace.pipeline import evaluate_task
from qrace.run import transpile_for_arm

inst = make_instance("F4", n=6, index=0, p=1)                  # QAOA, exact ideal values
arm = Arm.from_id("L-na|S2|M1")                                 # noise-aware layout, twirling, TREX
isa = transpile_for_arm(inst.circuit, arm, FakeMarrakesh())
print(extract_features(inst.circuit, list(inst.observables), arm, FakeMarrakesh(), isa=isa)["f_esp"])

rows, skipped = evaluate_task(inst, "B", drift=False, arms=[arm])   # regime B: coherent errors
print(rows[0]["arm_id"], rows[0]["y"])
```

## Repository layout

```
src/qrace/
  bench/       D1.2  benchmark families F1–F8, Clifford twins, exact ideal values
  arms.py      D1.3  the 24 arms and the equal-cost shot plan
  run.py       D1.3  layouts L-std / L-na (ESP x idle decay), ISA twins, simulation on the active qubits
  probes.py    D1.3  observables and ideal values of ISA-twin probes
  features.py  D1.4  feature extractor v1
  noise.py     D1.5  noise regimes A–E and drift variants
  data.py      D1.5  QRD row contract, Parquet storage, sealed held-out split
  pipeline.py  D1.5  simulation dataset pipeline (qrace-data)
  qpu.py       D1.6  QPU manifests, review gate, submission, collection (qrace-qpu)
  eval.py      D1.7  oracle table, H1 statistics, heatmap (qrace-eval)
  models.py, select.py   Phase 2 (Stages 1–3)
tests/         pytest; nothing merges without a test
docs/          benchmark specification, simulation notes, related work, CP1 evidence
docs/project/  Project Guide and Deliverables (PDF, current versions)
qpu/           manifests, submissions, snapshots, hardware results, QPU log (never deleted)
slurm/         HPC job scripts (slurm/iitj/: IIT Jodhpur HPC, offline)
notebooks/     QRACE_D1.6_D1.7_QPU.ipynb: Phase-1 QPU runs and heatmap
experiments/   one folder per experiment
PREREGISTRATION.md, DATA_CARD.md, LOG.md
```

## Reproducibility

* Pinned environment (`requirements.lock`), the same on laptops, the HPC cluster and CI.
* Deterministic benchmarks and noise regimes (SHA-256-derived seeds).
* Every dataset row carries its commit, run ID, seed, calibration snapshot and, on hardware, job ID.
* Held-out families (F7, F8) are sealed until the pre-registered freeze (`v1.0-frozen`).

## Citing, licence, AI assistance

Cite with the metadata in [`CITATION.cff`](CITATION.cff). Licence: Apache-2.0.

**AI-assistance statement.** Parts of the code, tests and documentation were drafted with an AI assistant
(Anthropic's Claude) and reviewed, run and validated by the authors, who take responsibility for the content.

This work is part of QAMP 2026 and uses [Qiskit](https://github.com/Qiskit/qiskit) and IBM Quantum services.
