"""Tests for the shared ALAP schedule in qrace.timing (used by L-na and by the features)."""

from itertools import pairwise

import pytest
from qiskit import QuantumCircuit
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from qrace.arms import Arm
from qrace.bench import make_instance
from qrace.run import transpile_for_arm
from qrace.timing import duration, idle_decay_cost, idle_windows, schedule

BACKEND = FakeMarrakesh()
TARGET = BACKEND.target
ISAS = {
    name: transpile_for_arm(make_instance(fam, n=n, index=0, **kw).circuit, Arm.from_id("L-std|S0|M0"), BACKEND)
    for name, fam, n, kw in [("ghz", "F1", 4, {"variant": "ghz"}), ("qaoa", "F4", 6, {"p": 1})]
}


def test_alap_starts_later_than_asap():
    """A qubit with one early gate and nothing after: ALAP moves the gate to the end, so it never idles."""
    qc = QuantumCircuit(2)
    qc.x(1)
    for _ in range(3):
        qc.sx(0)
    total, busy = schedule(qc, TARGET)
    assert busy[1][-1][1] == pytest.approx(total)
    assert idle_windows(qc, TARGET).get(1, []) == []


@pytest.mark.parametrize("name", ISAS)
def test_total_matches_qiskit(name):
    """The schedule's length equals Qiskit's own estimate of the circuit's duration."""
    total, _ = schedule(ISAS[name], TARGET)
    assert total == pytest.approx(ISAS[name].estimate_duration(TARGET), rel=1e-9)


@pytest.mark.parametrize("name", ISAS)
def test_alap_is_valid_and_late(name):
    """Busy intervals are in order and never overlap, and the last gate of the circuit ends at the end."""
    total, busy = schedule(ISAS[name], TARGET)
    assert max(spans[-1][1] for spans in busy.values()) == pytest.approx(total)
    for spans in busy.values():
        assert all(s < e for s, e in spans)
        assert all(e1 <= s2 + 1e-15 for (_, e1), (s2, _) in pairwise(spans))


def test_leading_wait_is_not_idle():
    """A qubit that waits in |0> before its first gate has no idle time."""
    qc = QuantumCircuit(2)
    for _ in range(5):
        qc.sx(0)
    qc.x(1)  # under ALAP, qubit 1's only gate is at the end: a long leading wait
    isa = transpile_for_arm(qc, Arm.from_id("L-std|S0|M0"), BACKEND)
    windows = idle_windows(isa, TARGET)
    assert all(gaps == [] for gaps in windows.values())
    assert idle_decay_cost(isa, TARGET) == 0.0


def test_gap_between_gates_is_counted():
    """Qubit 0 waits while qubit 1 does four sx gates between two CZs: one gap of 4 sx durations."""
    qc = QuantumCircuit(2)
    qc.sx(0)
    qc.cz(0, 1)
    for _ in range(4):
        qc.sx(1)
    qc.cz(0, 1)
    gaps = idle_windows(qc, TARGET)[0]
    assert gaps == [pytest.approx(4 * duration(TARGET, "sx", (1,)))]


def test_barrier_synchronises_qubits():
    """A barrier makes the qubits wait for each other, as on hardware."""
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.x(0)
    qc.barrier()
    qc.x(1)
    _, busy = schedule(qc, TARGET)
    x_len = duration(TARGET, "x", (0,))
    assert busy[1][0][0] == pytest.approx(2 * x_len)


def test_idle_decay_matches_hand_sum():
    """idle_decay_cost is exactly the sum of idle gaps divided by each qubit's T2."""
    isa = ISAS["qaoa"]
    expected = sum(sum(g) / TARGET.qubit_properties[q].t2 for q, g in idle_windows(isa, TARGET).items())
    assert idle_decay_cost(isa, TARGET) == pytest.approx(expected)
