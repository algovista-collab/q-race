"""Feature extractor: the circuit "fingerprint" (D1.4, Project Guide §7.3).

For one (circuit, arm, backend), compute the numbers the model learns from. Every feature
name starts with "f_" (data contract, §13.3). Features are computed AFTER transpiling with
the arm's layout, because the layout decides which qubits, how many gates and which
calibration apply.

Main entry points:
    extract_features(circuit, labels, arm, backend)   features of one circuit-arm pair
    features_for_all_arms(circuit, labels, backend)   all 24 arms at once (only 2 transpilations)

Groups (one function each):
    arm_features        one-hot layout / suppression / mitigation; shots per circuit
    circuit_features    width, depth, gate counts, SWAP overhead, Clifford fraction,
                        observable weight, light cone
    timing_features     duration, idle fraction, longest idle window, DD-able windows
    hardware_features   2q and readout errors, T1 and T2 on the qubits used
    physics_features    ESP, idle decay, readout loss, ZNE variance amplification

Why only 2 transpilations for 24 arms: DD, twirling, TREX and ZNE are added by the Estimator
at run time; only the layout (L-std or L-na) changes the transpiled circuit. So the 12 arms
that share a layout share every circuit, timing and hardware feature.

``backend`` must be the backend the run uses. In D1.5 that is the noise regime's backend,
so the hardware features (errors, T1, T2) describe the noise actually simulated.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from qiskit import QuantumCircuit
from qiskit.providers import BackendV2
from qiskit.transpiler import Target

from qrace.arms import ARMS, LAYOUTS, MITIGATIONS, SUPPRESSIONS, ZNE_NOISE_FACTORS, Arm, shot_plan
from qrace.run import active_qubits, count_bases, esp, idle_decay_cost, transpile_for_arm

#: Gates that are always Clifford in a transpiled Heron circuit.
_CLIFFORD_GATES = {"cz", "sx", "x", "id"}
#: Instructions that are not gates; ignored when counting gates.
_NOT_GATES = {"barrier", "delay", "measure", "reset"}
#: Pulses in one XY4 DD sequence (X, Y, X, Y), used for "long enough for DD".
_DD_PULSES = 4


# --------------------------------------------------------------------------- small helpers


def _name(value: str) -> str:
    """Make a label safe for a column name: "L-std" -> "L_std"."""
    return value.replace("-", "_")


def _qubits(isa: QuantumCircuit, ins) -> tuple[int, ...]:
    """Physical qubit indices an instruction acts on."""
    return tuple(isa.find_bit(q).index for q in ins.qubits)


def _is_two_qubit(ins) -> bool:
    return len(ins.qubits) == 2 and ins.operation.name not in _NOT_GATES


def _is_pulse(ins) -> bool:
    """A physical gate: everything except virtual rz and non-gates."""
    return ins.operation.name not in _NOT_GATES and ins.operation.name != "rz"


def _is_clifford(ins) -> bool:
    """True for cz, sx, x, id, and rz with an angle that is a multiple of pi/2."""
    name = ins.operation.name
    if name in _CLIFFORD_GATES:
        return True
    if name == "rz":
        k = float(ins.operation.params[0]) / (np.pi / 2)
        return abs(k - round(k)) < 1e-9
    return False


def _weight(label: str) -> int:
    """Number of qubits an observable acts on: "IIZZ" -> 2, "XXXX" -> 4."""
    return sum(1 for ch in label if ch != "I")


def _observable_qubits(isa: QuantumCircuit, label: str) -> set[int]:
    """Physical qubits an observable acts on (Qiskit labels: right-most character = qubit 0)."""
    layout = isa.layout.final_index_layout()
    return {layout[v] for v, ch in enumerate(reversed(label)) if ch != "I"}


def _duration(target: Target, name: str, qargs: tuple[int, ...]) -> float:
    """Duration in seconds of one instruction on these qubits (0 if unknown or virtual)."""
    if name not in target.operation_names:
        return 0.0
    props = target[name].get(qargs)
    return float(props.duration) if props is not None and props.duration else 0.0


def _error(target: Target, name: str, qargs: tuple[int, ...]) -> float | None:
    if name not in target.operation_names:
        return None
    props = target[name].get(qargs)
    return props.error if props is not None else None


def _mean_max(values: list[float]) -> tuple[float, float]:
    return (float(np.mean(values)), float(np.max(values))) if values else (0.0, 0.0)


# --------------------------------------------------------------------------- arm


def arm_features(arm: Arm, n_bases: int = 1) -> dict[str, float]:
    """One-hot encoding of the arm's three choices, plus its shots per circuit.

    One-hot: one 0/1 column per option, so the model does not read "S2 > S1" as a quantity.

    Args:
        arm: one of the 24 arms.
        n_bases: number of measurement bases of the circuit (affects the shot plan).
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


# --------------------------------------------------------------------------- circuit


def light_cone_two_qubit_gates(isa: QuantumCircuit, label: str) -> int:
    """Number of two-qubit gates in the backward light cone of one observable.

    Walk the circuit backwards from the observable's qubits: a gate that touches the current
    set of qubits can influence the observable, so it is counted and its qubits join the set.
    Errors outside the light cone cannot change this observable.
    """
    reached = _observable_qubits(isa, label)
    count = 0
    for ins in reversed(isa.data):
        if ins.operation.name in _NOT_GATES:
            continue
        qargs = set(_qubits(isa, ins))
        if qargs & reached:
            reached |= qargs
            count += _is_two_qubit(ins)
    return count


def circuit_features(circuit: QuantumCircuit, isa: QuantumCircuit, labels: list[str]) -> dict[str, float]:
    """Size and complexity of the transpiled circuit (§7.3, "Circuit").

    Args:
        circuit: the abstract circuit (before transpiling).
        isa: the same circuit transpiled for one layout.
        labels: its observables as Pauli labels.

    Notes:
        rz is not counted in ``f_n_1q``: it is virtual on IBM hardware (no pulse, no error).
        ``f_swap_overhead`` = two-qubit gates after transpiling / before (1.0 = no routing cost).
    """
    gates = [ins for ins in isa.data if ins.operation.name not in _NOT_GATES]
    n_2q = sum(1 for ins in gates if _is_two_qubit(ins))
    n_1q = sum(1 for ins in gates if len(ins.qubits) == 1 and _is_pulse(ins))
    n_2q_before = sum(1 for ins in circuit.data if _is_two_qubit(ins))
    weights = [_weight(lab) for lab in labels]
    cones = [light_cone_two_qubit_gates(isa, lab) for lab in labels]
    weight_mean, weight_max = _mean_max(weights)
    cone_mean, cone_max = _mean_max(cones)

    return {
        "f_width": float(circuit.num_qubits),
        "f_depth": float(isa.depth(lambda ins: ins.operation.name not in _NOT_GATES)),
        "f_n_1q": float(n_1q),
        "f_n_2q": float(n_2q),
        "f_depth_2q": float(isa.depth(_is_two_qubit)),
        "f_swap_overhead": n_2q / n_2q_before if n_2q_before else 1.0,
        "f_clifford_fraction": sum(1 for ins in gates if _is_clifford(ins)) / len(gates) if gates else 1.0,
        "f_obs_weight_mean": weight_mean,
        "f_obs_weight_max": weight_max,
        "f_lightcone_2q_mean": cone_mean,
        "f_lightcone_2q_max": cone_max,
    }


# --------------------------------------------------------------------------- timing


def schedule(isa: QuantumCircuit, target: Target) -> tuple[float, dict[int, list[tuple[float, float]]]]:
    """As-soon-as-possible schedule of the transpiled circuit, using the target's gate durations.

    Each gate starts as soon as all its qubits are free. Virtual rz takes no time.

    Returns:
        ``(total_duration, busy)``: the circuit's duration in seconds, and for each physical
        qubit the list of (start, end) times when it is busy, in order.
    """
    free_at: dict[int, float] = {}
    busy: dict[int, list[tuple[float, float]]] = {}
    for ins in isa.data:
        name = ins.operation.name
        if name == "barrier":
            continue
        qargs = _qubits(isa, ins)
        start = max((free_at.get(q, 0.0) for q in qargs), default=0.0)
        end = start + _duration(target, name, qargs)
        for q in qargs:
            free_at[q] = end
            if end > start:
                busy.setdefault(q, []).append((start, end))
    total = max(free_at.values(), default=0.0)
    return total, busy


def idle_windows(isa: QuantumCircuit, target: Target) -> dict[int, list[float]]:
    """For each qubit the circuit uses, the lengths (seconds) of the stretches it waits.

    Counted from the qubit's first gate to the end of the circuit: gaps between its gates and
    the wait after its last gate. The time before the first gate is not counted, because a
    qubit still in |0> is not harmed by waiting.
    """
    total, busy = schedule(isa, target)
    windows: dict[int, list[float]] = {}
    for q in active_qubits(isa):
        intervals = busy.get(q, [])
        gaps = []
        for (_, end), (next_start, _) in pairwise(intervals):
            if next_start > end:
                gaps.append(next_start - end)
        if intervals and total > intervals[-1][1]:
            gaps.append(total - intervals[-1][1])
        windows[q] = gaps
    return windows


def timing_features(isa: QuantumCircuit, target: Target) -> dict[str, float]:
    """When qubits are busy and when they wait (§7.3, "Timing"). This governs whether DD helps.

    ``f_dd_windows`` counts idle stretches long enough for one XY4 sequence (4 pulses of the
    qubit's X duration).
    """
    total, _ = schedule(isa, target)
    windows = idle_windows(isa, target)
    all_gaps = [g for gaps in windows.values() for g in gaps]
    n_qubits = len(windows)
    dd_windows = 0
    for q, gaps in windows.items():
        dd_length = _DD_PULSES * _duration(target, "x", (q,))
        dd_windows += sum(1 for g in gaps if dd_length and g >= dd_length)

    return {
        "f_duration": total,
        "f_idle_fraction": sum(all_gaps) / (n_qubits * total) if n_qubits and total else 0.0,
        "f_longest_idle": max(all_gaps, default=0.0),
        "f_dd_windows": float(dd_windows),
    }


# --------------------------------------------------------------------------- hardware


def hardware_features(isa: QuantumCircuit, target: Target) -> dict[str, float]:
    """Quality of the qubits and links this layout uses, from the calibration (§7.3, "Hardware region").

    Two-qubit errors are taken over the distinct links (couplers) the circuit uses; readout
    errors over the measured qubits (those holding the circuit's virtual qubits); T1 and T2
    over every qubit the circuit uses. T1 and T2 are in seconds.
    """
    couplers = {tuple(sorted(_qubits(isa, ins))) for ins in isa.data if _is_two_qubit(ins)}
    cz_errors = []
    for a, b in couplers:
        err = _error(target, "cz", (a, b))
        if err is None:
            err = _error(target, "cz", (b, a))
        if err is not None:
            cz_errors.append(err)
    readout = [e for q in isa.layout.final_index_layout() if (e := _error(target, "measure", (q,))) is not None]
    props = [target.qubit_properties[q] for q in active_qubits(isa)] if target.qubit_properties else []
    t1 = [p.t1 for p in props if p is not None and p.t1]
    t2 = [p.t2 for p in props if p is not None and p.t2]

    cz_mean, cz_max = _mean_max(cz_errors)
    ro_mean, ro_max = _mean_max(readout)
    return {
        "f_err_2q_mean": cz_mean,
        "f_err_2q_max": cz_max,
        "f_err_readout_mean": ro_mean,
        "f_err_readout_max": ro_max,
        "f_t1_mean": float(np.mean(t1)) if t1 else 0.0,
        "f_t1_min": float(np.min(t1)) if t1 else 0.0,
        "f_t2_mean": float(np.mean(t2)) if t2 else 0.0,
        "f_t2_min": float(np.min(t2)) if t2 else 0.0,
    }


# --------------------------------------------------------------------------- physics


def zne_variance_amplification(noise_factors: tuple[int, ...] = ZNE_NOISE_FACTORS) -> float:
    """How much ZNE multiplies the variance of an estimate, at equal total shots.

    Uses Richardson (polynomial) extrapolation to zero noise as a stand-in for the exponential
    fit: the zero-noise value is sum_i c_i * E(lambda_i) with Lagrange coefficients c_i, so its
    variance is sum_i c_i^2 * Var_i. Each noise factor gets 1/len(factors) of the shots, which
    multiplies each Var_i by len(factors). For factors (1, 3, 5): 5.22 * 3 = 15.7.
    """
    lam = np.asarray(noise_factors, dtype=float)
    coeffs = [np.prod([lam[j] / (lam[j] - lam[i]) for j in range(len(lam)) if j != i]) for i in range(len(lam))]
    return float(np.sum(np.square(coeffs)) * len(lam))


def physics_features(isa: QuantumCircuit, target: Target, labels: list[str], arm: Arm) -> dict[str, float]:
    """Hand-made estimates from known physics (§7.3, "Physics-informed"); also the basis of baseline B3.

    f_esp             chance that no gate or readout fails (product of 1 - error)
    f_idle_decay      idle-decay proxy: sum over qubits of idle time / T2
    f_readout_loss    readout-loss proxy: mean observable weight x mean readout error
    f_zne_var_amp     variance amplification by ZNE at equal shots (1.0 for arms without ZNE)
    """
    readout = [e for q in isa.layout.final_index_layout() if (e := _error(target, "measure", (q,))) is not None]
    weight_mean = float(np.mean([_weight(lab) for lab in labels]))
    return {
        "f_esp": esp(isa, target),
        "f_idle_decay": idle_decay_cost(isa, target),
        "f_readout_loss": weight_mean * (float(np.mean(readout)) if readout else 0.0),
        "f_zne_var_amp": zne_variance_amplification() if arm.uses_zne else 1.0,
    }


# --------------------------------------------------------------------------- entry points


def layout_features(
    circuit: QuantumCircuit, isa: QuantumCircuit, labels: list[str], target: Target
) -> dict[str, float]:
    """Every feature that depends only on the transpiled circuit (shared by the 12 arms of a layout)."""
    return {
        **circuit_features(circuit, isa, labels),
        **timing_features(isa, target),
        **hardware_features(isa, target),
    }


def extract_features(
    circuit: QuantumCircuit, labels: list[str], arm: Arm, backend: BackendV2, isa: QuantumCircuit | None = None
) -> dict[str, float]:
    """The full fingerprint of one (circuit, arm) on one backend.

    Args:
        circuit: abstract benchmark circuit (before transpiling).
        labels: its observables as Pauli labels.
        arm: one of the 24 arms.
        backend: the backend the run uses (in D1.5: the noise regime's backend).
        isa: the circuit already transpiled for this arm's layout. Pass it when you have it
            (e.g. from the run), so the features describe exactly the transpiled circuit that
            was run; otherwise it is transpiled here.

    Returns:
        A dict of feature name ("f_...") -> float.
    """
    if isa is None:
        isa = transpile_for_arm(circuit, arm, backend)
    target = backend.target
    return {
        **arm_features(arm, count_bases(labels)),
        **layout_features(circuit, isa, labels, target),
        **physics_features(isa, target, labels, arm),
    }


def features_for_all_arms(
    circuit: QuantumCircuit, labels: list[str], backend: BackendV2
) -> dict[str, dict[str, float]]:
    """Features of all 24 arms for one circuit, with only 2 transpilations (one per layout).

    Returns:
        ``{arm_id: features}`` for every arm in ``ARMS``.
    """
    target = backend.target
    n_bases = count_bases(labels)
    out: dict[str, dict[str, float]] = {}
    for layout in LAYOUTS:
        arms = [a for a in ARMS if a.layout == layout]
        isa = transpile_for_arm(circuit, arms[0], backend)
        shared = layout_features(circuit, isa, labels, target)
        for arm in arms:
            out[arm.id] = {**arm_features(arm, n_bases), **shared, **physics_features(isa, target, labels, arm)}
    return out
