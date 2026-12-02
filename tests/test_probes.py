"""ISA-twin probes: observables and exact ideal values for hardware twins (Project Guide §4, step 3)."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime import Estimator
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from qrace.arms import Arm, configure
from qrace.bench import make_instance
from qrace.probes import make_isa_probe
from qrace.run import transpile_for_arm

BACKEND = FakeMarrakesh()


@pytest.mark.parametrize(
    "case", [("F4", 6, {"p": 1}), ("F5", 5, {"reps": 2}), ("F7", 6, {"regime": "chaotic", "steps": 2})]
)
@pytest.mark.parametrize("layout", ["L-std", "L-na"])
def test_probe_ideal_values_match_a_state_vector(case, layout):
    family, n, params = case
    inst = make_instance(family, n=n, index=0, **params)
    isa = transpile_for_arm(inst.circuit, Arm(layout, "S0", "M0"), BACKEND)
    probe = make_isa_probe(isa, list(inst.observables), BACKEND, source_id=inst.circuit_id)
    sv = Statevector(probe.compact_twin.remove_final_measurements(inplace=False))
    exact = [float(np.real(sv.expectation_value(op))) for op in probe.compact_observables()]
    assert np.allclose(exact, probe.ideal, atol=1e-9)
    assert probe.kinds.count("source") == len(inst.observables)
    signal = [v for v, k in zip(probe.ideal, probe.kinds, strict=True) if k == "signal"]
    assert all(abs(abs(v) - 1) < 1e-9 for v in signal)
    # Signal observables that coincide with a source observable are not repeated, but every probe
    # must carry at least one observable with ideal value +/-1.
    assert any(abs(abs(v) - 1) < 1e-9 for v in probe.ideal)
    assert probe.twin.layout.final_index_layout() == isa.layout.final_index_layout()


def test_chip_observables_land_on_the_physical_qubits():
    inst = make_instance("F1", n=4, index=0, variant="ghz")
    isa = transpile_for_arm(inst.circuit, Arm.from_id("L-na|S0|M0"), BACKEND)
    probe = make_isa_probe(isa, list(inst.observables), BACKEND)
    for label, op in zip(probe.compact_labels, probe.chip_observables(BACKEND.num_qubits), strict=True):
        chip = op.paulis[0].to_label()[::-1]  # index = physical qubit
        compact = label[::-1]
        for i, ch in enumerate(compact):
            assert chip[probe.physical_qubits[i]] == ch


def test_probe_runs_through_the_estimator():
    inst = make_instance("F4", n=6, index=0, p=1)
    arm = Arm.from_id("L-std|S2|M1")
    isa = transpile_for_arm(inst.circuit, arm, BACKEND)
    probe = make_isa_probe(isa, list(inst.observables), BACKEND)
    from qrace.run import SubsetBackend

    sub = SubsetBackend(BACKEND, list(probe.physical_qubits))
    est = configure(Estimator(mode=sub), arm, n_bases=2, seed_simulator=3)
    evs = est.run([(probe.compact_twin, probe.compact_observables())]).result()[0].data.evs
    signal = [abs(e - v) for e, v, k in zip(evs, probe.ideal, probe.kinds, strict=True) if k == "signal"]
    assert max(signal) < 0.3  # noisy but clearly tracking the +/-1 ideals
