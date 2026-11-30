"""Feature extractor: the circuit "fingerprint" (D1.4, Project Guide §7.3).

For one (circuit, arm, backend), compute the numbers the model learns from.
Every feature name starts with "f_" (data contract, §13.3).

Groups:
    Arm       one-hot layout / suppression / mitigation; shots per circuit   (step 1)
    Circuit   width, depth, gate counts, SWAP overhead, Clifford fraction,
              observable weight, light cone                                  (steps 2, 6)
    Hardware  2q and readout errors, T1 and T2 on the qubits used             (step 3)
    Timing    duration, idle fraction, idle windows, DD-able windows         (step 4)
    Physics   ESP, idle decay, readout loss, ZNE variance amplification      (steps 5, 6)
"""

from __future__ import annotations

from qrace.arms import LAYOUTS, MITIGATIONS, SUPPRESSIONS, Arm, shot_plan


def _name(value: str) -> str:
    """Make a label safe for a column name: "L-std" -> "L_std"."""
    return value.replace("-", "_")


def arm_features(arm: Arm, n_bases: int = 1) -> dict[str, float]:
    """One-hot encoding of the arm's three choices, plus its shots per circuit.

    Args:
        arm: one of the 24 arms.
        n_bases: number of measurement bases of the circuit (affects the shot plan).

    Returns:
        e.g. {"f_layout_L_na": 1.0, "f_layout_L_std": 0.0, ..., "f_shots_per_circuit": 1024.0}
    """
    feats: dict[str, float] = {}
    for layout in LAYOUTS:
        feats[f"f_layout_{_name(layout)}"] = 1.0 if arm.layout == layout else 0.0
    for supp in SUPPRESSIONS:
        feats[f"f_supp_{supp}"] = 1.0 if arm.supp == supp else 0.0
    for mitig in MITIGATIONS:
        feats[f"f_mitig_{mitig}"] = 1.0 if arm.mitig == mitig else 0.0
    feats["f_shots_per_circuit"] = float(shot_plan(arm, n_bases).default_shots)
    return feats