# Q-RACE: Quantum Reliability-Aware Compilation & Execution

[![CI](https://github.com/algovista-collab/q-race/actions/workflows/ci.yml/badge.svg)](https://github.com/algovista-collab/q-race/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

**Which execution strategy gives *this* circuit the lowest error on an IBM Quantum processor, and can we find out without running all of them?**

`qrace` scores 24 execution strategies ("arms") for a circuit: a qubit layout × an error-suppression method × an error-mitigation method. It learns from simulation and from a small number of real-hardware probes, under a strict QPU-time budget. It is built on Qiskit and the client-side `Estimator` from `qiskit-ibm-runtime`, so **the same code runs on a simulator and on a QPU**. Only the backend changes.

> Status: research code under active development (QAMP 2026). APIs may change before 1.0.

## The 24 arms

| Layout | Suppression | Mitigation |
| --- | --- | --- |
| `L-std` Qiskit preset (opt. level 3) | `S0` none | `M0` none |
| `L-na` noise-aware: best of K layouts on the current calibration (gate, readout, T1/T2) | `S1` dynamical decoupling (XY4) | `M1` TREX (readout) |
| | `S2` Pauli twirling (gates + measurements) | `M2` TREX + ZNE (factors 1, 3, 5) |
| | `S3` DD + twirling | |

All arms are compared at **equal cost**: the same number of shots per circuit (4096 per measurement basis), with twirling randomizations, TREX calibration and ZNE noise factors counted inside that budget. More mitigation is never "free".

## Install

```bash
git clone https://github.com/algovista-collab/q-race
cd q-race
pip install -r requirements.lock      # pinned, identical on laptop, HPC and CI
pip install -e . --no-deps
pytest -q                             # check the install
```

Python 3.11 or 3.12. Main dependencies: `qiskit`, `qiskit-ibm-runtime` (≥ 0.50, client-side primitives), `qiskit-aer`.

## Quick start

```python
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from qrace.arms import ARMS, Arm
from qrace.bench import make_instance
from qrace.features import extract_features
from qrace.run import run_arm

backend = FakeMarrakesh()  # a simulator with a real Heron calibration snapshot
inst = make_instance("F1", n=4, index=0, variant="ghz")  # GHZ-4 with exact ideal values

arm = Arm.from_id("L-na|S3|M1")  # noise-aware layout, DD + twirling, TREX
result = run_arm(inst.circuit, inst.observables, arm, backend)
print("estimates:", result.evs.round(3))  # e.g. [0.985 0.995 0.995 0.959 0.016]
print("ideal:    ", inst.ideal)           # [1. 1. 1. 1. 0.]

features = extract_features(inst.circuit, inst.observables, arm, backend, isa=result.isa)
print(len(features), "features, e.g. ESP =", round(features["f_esp"], 3))
```

On real hardware, use `QiskitRuntimeService().backend(name, use_fractional_gates=False)` as the backend. **Never put your API token in code or in the repository.** Save it once with `QiskitRuntimeService.save_account(...)` on your own machine.

## What is in the package

| Module | What it does |
| --- | --- |
| `qrace.bench` | Benchmark families F1–F8 (GHZ/graph states, Clifford brickwork, mirror circuits, QAOA, hardware-efficient ansatz, Clifford twins, Ising dynamics, …), each with observables whose ideal value is computed exactly. CLI: `qrace-bench`. |
| `qrace.arms` | The 24 arms and `configure(estimator, arm)`, which sets the equal-cost Estimator options. |
| `qrace.run` | `transpile_for_arm` (L-std / L-na), `isa_twin` (the Clifford twin of a transpiled circuit, for hardware probes) and `run_arm` (one evaluation, returning an `ArmResult`). |
| `qrace.timing` | ALAP schedule and idle times, shared by the layout picker and the features. |
| `qrace.features` | 37 features per (circuit, arm): arm, circuit, timing, hardware-region and physics-informed groups. |

Coming next: noise regimes and the simulation dataset, the learning engine, budgeted selection and the per-circuit **Reliability Passport**.

## Reproducibility

- `requirements.lock` pins every package; CI installs exactly this on Linux and Windows.
- Transpilation and simulation take explicit seeds.
- A weekly CI job also tests against the latest Qiskit releases, so breaking upstream changes show up early.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

If you use `qrace` or its dataset, please cite it. See [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

## Acknowledgements

Developed in the Qiskit Advocate Mentorship Program (QAMP) 2026 by Arpitha Rajeev (mentee), mentored by Sumit Tapas Chongder (IIT Jodhpur).

## License

[Apache License 2.0](LICENSE).
