"""Q-RACE: Quantum Reliability-Aware Compilation and Execution.

Learns which combination of qubit layout, error suppression and error mitigation
gives a quantum circuit the lowest error on IBM Quantum hardware, under a fixed
QPU-time budget.

Modules
-------
bench
    Benchmark families F1-F8, Clifford twins and exact ideal values (D1.2).
arms
    The 24 execution strategies ("arms") and equal-cost Estimator settings (D1.3).
run
    Layouts (L-std, L-na), ISA twins and ``run_arm``: one evaluation on a simulator or QPU (D1.3).
timing
    ALAP schedule and idle times, shared by the layout picker and the features.
features
    The circuit "fingerprint" the model learns from (D1.4).

Noise regimes, the dataset, models and evaluation follow in later deliverables.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
