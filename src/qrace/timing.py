"""Timing of a transpiled circuit: when each qubit is busy and when it waits.

One schedule is shared by the layout picker (``run.layout_score``) and the timing and
physics features (``features``), so "idle time" means exactly the same thing everywhere.

Rules (chosen to match how IBM hardware runs a circuit):
    * ALAP ("as late as possible"): every gate starts as late as it can without delaying the
      end of the circuit. IBM schedules circuits this way, and the Estimator's dynamical
      decoupling pads the idle windows of an ALAP schedule.
    * Durations come from the backend's Target. ``rz`` is virtual and takes no time.
    * A barrier takes no time but makes its qubits wait for each other.
    * A qubit's idle time is the gaps between its own operations plus the wait after its
      last operation until the end (the Estimator measures all qubits together at the end).
      The wait before its first gate is not counted: a qubit still in |0> is not harmed by
      waiting. ALAP keeps the waits at the end short: only a qubit whose last gate is a CZ
      with a partner that still has work left waits there.

Functions:
    schedule(isa, target)          (total duration, busy intervals per qubit)
    idle_windows(isa, target)      idle gap lengths per active qubit
    idle_decay_cost(isa, target)   idle-decay proxy: sum over qubits of idle time / T2
"""

from __future__ import annotations

from itertools import pairwise

from qiskit import QuantumCircuit
from qiskit.transpiler import Target

__all__ = ["active_qubits", "duration", "idle_decay_cost", "idle_windows", "schedule"]


def active_qubits(isa: QuantumCircuit) -> list[int]:
    """Physical qubits a transpiled circuit uses, sorted.

    A transpiled circuit is written on the whole chip (e.g. 156 qubits), but only a few are
    touched by an instruction. Qubits holding the circuit's virtual qubits are always
    included, even if idle, so that every observable can be mapped.
    """
    used = {isa.find_bit(q).index for ins in isa.data for q in ins.qubits}
    if isa.layout is not None:
        used |= set(isa.layout.final_index_layout())
    return sorted(used)


def duration(target: Target, name: str, qargs: tuple[int, ...]) -> float:
    """Duration in seconds of one instruction on these qubits (0 if unknown or virtual)."""
    if name not in target.operation_names:
        return 0.0
    props = target[name].get(qargs)
    return float(props.duration) if props is not None and props.duration else 0.0


def schedule(isa: QuantumCircuit, target: Target) -> tuple[float, dict[int, list[tuple[float, float]]]]:
    """ALAP schedule of a transpiled circuit, using the Target's durations.

    Works backwards from the end of the circuit: each instruction ends when the earliest
    of its qubits' next instructions starts.

    Returns:
        ``(total, busy)``: the circuit's duration in seconds, and for each physical qubit
        its (start, end) busy intervals in time order. Zero-length operations (rz,
        barriers) are not listed as busy.
    """
    # Work in "time before the end" coordinates, then flip.
    free_from_end: dict[int, float] = {}
    busy_from_end: dict[int, list[tuple[float, float]]] = {}
    for ins in reversed(isa.data):
        qargs = tuple(isa.find_bit(q).index for q in ins.qubits)
        if not qargs:
            continue
        end = max(free_from_end.get(q, 0.0) for q in qargs)
        name = ins.operation.name
        length = 0.0 if name == "barrier" else duration(target, name, qargs)
        start = end + length
        for q in qargs:
            free_from_end[q] = start
            if length > 0:
                busy_from_end.setdefault(q, []).append((end, start))
    total = max(free_from_end.values(), default=0.0)
    busy = {q: [(total - s, total - e) for e, s in reversed(spans)] for q, spans in busy_from_end.items()}
    return total, busy


def idle_windows(isa: QuantumCircuit, target: Target) -> dict[int, list[float]]:
    """For each active qubit, the lengths (seconds) of its idle gaps: between its operations, and
    from its last operation to the end of the circuit."""
    total, busy = schedule(isa, target)
    windows: dict[int, list[float]] = {}
    for q in active_qubits(isa):
        spans = busy.get(q, [])
        gaps = [nxt - end for (_, end), (nxt, _) in pairwise(spans)]
        if spans:
            gaps.append(total - spans[-1][1])
        windows[q] = [g for g in gaps if g > 1e-15]
    return windows


def idle_decay_cost(isa: QuantumCircuit, target: Target) -> float:
    """Idle-decay proxy (Project Guide §7.3): sum over active qubits of idle time / T2.

    Gate errors already include decay *during* gates, so only waiting time is added.
    T2 is used because it covers both dephasing and relaxation (T2 <= 2 T1).
    exp(-cost) is roughly the chance that no qubit decays while waiting.
    """
    props = target.qubit_properties
    cost = 0.0
    for q, gaps in idle_windows(isa, target).items():
        t2 = props[q].t2 if props and props[q] is not None else None
        if t2:
            cost += sum(gaps) / t2
    return cost
