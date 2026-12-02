"""Q-RACE: Quantum Reliability-Aware Compilation and Execution.

Learns which combination of qubit layout, error suppression and error mitigation
gives a quantum circuit the lowest error on IBM Quantum hardware, under a fixed
QPU-time budget.

Modules
-------
bench
    Benchmark families F1-F8, Clifford twins and exact ideal values (D1.2).
arms, run
    The 24 arms, the equal-cost shot plan, layouts L-std / L-na, ISA twins (D1.3).
probes
    Observables and exact ideal values of ISA-twin probes (D1.3, D1.6).
features
    Feature extractor v1: circuit, timing, hardware and physics features (D1.4).
noise, data, pipeline
    Noise regimes A-E, the QRD row contract and the simulation dataset pipeline (D1.5).
qpu
    QPU manifests, review gate, dry runs, submission and collection (D1.6).
eval
    Oracle table, H1 statistics and the circuits x arms heatmap (D1.7).

Stage 1-3 models (``models``, ``select``) follow in Phase 2; see ``docs/ROADMAP.md``.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
