"""D1.5: noise regimes A–E, drift variants and the idle-noise simulator (Project Guide §8)."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Delay
from qiskit.quantum_info import Choi, process_fidelity
from qiskit_aer.noise import pauli_error, thermal_relaxation_error
from qiskit_ibm_runtime import Estimator
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from qrace.arms import Arm, configure
from qrace.bench import make_instance
from qrace.noise import (
    MAX_STATEVECTOR_QUBITS,
    REGIME_SPECS,
    REGIMES,
    IdleNoisePass,
    SimulationTooLarge,
    _IdleParams,
    _pad_idle,
    build_noise_model,
    noise_variants,
    pauli_twirl,
    regime_backend,
    regime_simulator,
    variant_name,
)
from qrace.run import SubsetBackend, compact, transpile_for_arm

BASE = FakeMarrakesh()


def _readout(backend, q):
    return backend.target["measure"][(q,)].error


def test_ten_noise_variants():
    assert len(noise_variants()) == 10
    assert {variant_name(r, d) for r, d in noise_variants()} == {*REGIMES, *(f"{r}-drift" for r in REGIMES)}
    with pytest.raises(ValueError):
        variant_name("Z", False)


@pytest.mark.parametrize("regime", ["A", "B"])
def test_regimes_a_and_b_keep_the_calibration(regime):
    assert regime_backend(BASE, regime) is BASE


def test_regime_c_triples_readout_error():
    c = regime_backend(BASE, "C")
    for q in (0, 7, 50):
        assert _readout(c, q) == pytest.approx(min(0.5, 3 * _readout(BASE, q)))
    assert c.target["cz"][(0, 1)].error == BASE.target["cz"][(0, 1)].error
    assert BASE.target["measure"][(0,)].error == _readout(BASE, 0)  # the original is untouched


def test_regime_d_halves_coherence():
    d = regime_backend(BASE, "D")
    for q in (0, 7, 50):
        assert d.target.qubit_properties[q].t1 == pytest.approx(0.5 * BASE.target.qubit_properties[q].t1)
        assert d.target.qubit_properties[q].t2 <= 2 * d.target.qubit_properties[q].t1


def test_regime_e_is_heterogeneous_and_reproducible():
    e1 = regime_backend(BASE, "E", seed=11)
    e2 = regime_backend(BASE, "E", seed=11)
    e3 = regime_backend(BASE, "E", seed=12)
    ratios = np.array([_readout(e1, q) / _readout(BASE, q) for q in range(40)])
    assert ratios.std() > 0.2  # hot and cold spots
    assert [_readout(e1, q) for q in range(40)] == [_readout(e2, q) for q in range(40)]
    assert [_readout(e1, q) for q in range(40)] != [_readout(e3, q) for q in range(40)]
    # both directions of a coupler share one factor
    if (1, 0) in e1.target["cz"]:
        assert e1.target["cz"][(0, 1)].error / BASE.target["cz"][(0, 1)].error == pytest.approx(
            e1.target["cz"][(1, 0)].error / BASE.target["cz"][(1, 0)].error
        )


def test_drift_stays_within_twenty_percent():
    a = regime_backend(BASE, "A", drift=True)
    ratios = np.array([_readout(a, q) / _readout(BASE, q) for q in range(BASE.num_qubits) if _readout(BASE, q)])
    assert ratios.min() >= 0.8 - 1e-12 and ratios.max() <= 1.2 + 1e-12
    assert ratios.std() > 0.05


def test_pauli_twirl_keeps_pauli_channels_and_fidelity():
    p = pauli_error([("XZ", 0.1), ("IY", 0.05), ("II", 0.85)])
    assert np.allclose(Choi(p).data, Choi(pauli_twirl(p)).data)
    relax = thermal_relaxation_error(100e-6, 80e-6, 5e-6)
    assert process_fidelity(pauli_twirl(relax).to_quantumchannel()) == pytest.approx(
        process_fidelity(relax.to_quantumchannel())
    )


def _two_qubit_backend():
    inst = make_instance("F1", n=4, index=0, variant="ghz")
    isa = transpile_for_arm(inst.circuit, Arm.from_id("L-std|S0|M0"), BASE)
    return compact(isa, inst.observables, BASE)


def test_padding_makes_idle_time_explicit():
    small, _, sub = _two_qubit_backend()
    padded = _pad_idle(small, sub.target)
    assert any(isinstance(ins.operation, Delay) for ins in padded.data)
    assert _pad_idle(padded, sub.target) is padded  # already padded (e.g. by the Estimator's DD): unchanged


def test_idle_noise_pass_inserts_errors_after_delays():
    qc = QuantumCircuit(2)
    qc.delay(1000, 0, unit="ns")
    qc.delay(500, 1, unit="ns")
    params = _IdleParams(
        t1=(100e-6, 100e-6), t2=(80e-6, 80e-6), z_drift=(1e4, 0.0), zz=2e4, neighbours=((1,), (0,)), pauli=False
    )
    from qiskit.transpiler import PassManager

    out = PassManager([IdleNoisePass(params, dt=None)]).run(qc)
    errors = [ins for ins in out.data if ins.operation.name == "quantum_channel"]
    # qubit 0: relaxation + Z drift + ZZ; qubit 1: relaxation + ZZ
    assert len(errors) == 5


@pytest.mark.parametrize("regime", REGIMES)
def test_noise_model_builds_for_every_regime(regime):
    _, _, sub = _two_qubit_backend()
    nm = build_noise_model(sub, regime)
    assert "cz" in nm.noise_instructions
    assert "measure" in nm.noise_instructions
    assert REGIME_SPECS[regime].name == regime


def test_simulation_width_is_limited():
    fake = SubsetBackend(BASE, list(range(MAX_STATEVECTOR_QUBITS + 1)))
    with pytest.raises(SimulationTooLarge):
        regime_simulator(fake, "A")


def _idle_probe_circuit(n_cz: int = 200):
    """A probe qubit p idles in |+> while its partner c runs n_cz CZ gates with a third qubit;
    CZ(p, c) at both ends forces the idle window (data dependency through c). The two CZ(p, c)
    cancel and CZ(c, a) acts on a = |0>, so ideal <X_p> = 1.

    A data dependency is needed: the Estimator merges single-qubit gates into neighbouring
    layers and does not keep plain barriers, so a lone preparation would not idle.
    """
    cmap = BASE.coupling_map
    p, c, a = next(
        (p, c, a) for p, c in cmap.get_edges() for a in cmap.neighbors(c) if a != p and a not in cmap.neighbors(p)
    )
    sub = SubsetBackend(BASE, sorted([p, c, a]))
    m = sub.qubit_map
    qc = QuantumCircuit(3)
    for q in (m[p], m[c]):
        qc.rz(np.pi / 2, q)
        qc.sx(q)
        qc.rz(np.pi / 2, q)
    qc.cz(m[p], m[c])
    for _ in range(n_cz):
        qc.cz(m[c], m[a])
    qc.cz(m[p], m[c])
    label = ["I"] * 3
    label[2 - m[p]] = "X"
    return qc, sub, "".join(label)


def _estimate(probe, regime, arm_id, method="statevector", seed=5):
    from qiskit.quantum_info import SparsePauliOp

    qc, sub, label = probe
    arm = Arm.from_id(arm_id)
    sim = regime_simulator(sub, regime, method=method)
    est = configure(Estimator(mode=sim), arm, n_bases=1, seed_simulator=seed)
    return float(est.run([(qc, [SparsePauliOp(label)])]).result()[0].data.evs[0])


def test_idle_noise_hits_every_arm_and_dd_refocuses_drift():
    """Idle noise reaches arms without DD (thanks to padding), regime D's coherent drift costs
    extra coherence, and DD recovers it; under the Markovian regime A, DD cannot help."""
    probe = _idle_probe_circuit(200)
    a_no_dd = _estimate(probe, "A", "L-std|S0|M0")
    a_dd = _estimate(probe, "A", "L-std|S1|M0")
    d_no_dd = _estimate(probe, "D", "L-std|S0|M0")
    d_dd = _estimate(probe, "D", "L-std|S1|M0")
    assert a_no_dd < 0.8  # 13.6 us of idling is visible without DD
    assert d_no_dd < a_no_dd - 0.05  # regime D is idle-dominated
    assert d_dd > d_no_dd + 0.1  # DD refocuses the coherent idle drift
    assert abs(a_dd - a_no_dd) < 0.05  # ... but not Markovian decay


def test_statevector_trajectories_agree_with_the_exact_density_matrix():
    """Guards against biased simulation settings (e.g. Aer shot branching, which failed this check)."""
    probe = _idle_probe_circuit(40)
    sv = _estimate(probe, "D", "L-std|S0|M0", method="statevector")
    dm = _estimate(probe, "D", "L-std|S0|M0", method="density_matrix")
    assert abs(sv - dm) < 0.03  # 4,096 shots: statistical error about 0.016
