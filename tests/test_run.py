"""D1.3 checks on a fake Heron backend (Project Guide §13.5, item 2).

* All 24 arms run a 4-qubit GHZ circuit on FakeMarrakesh.
* TREX (M1) and TREX + ZNE (M2) change the estimates relative to no mitigation (M0).
* Equal cost: counting every shot the simulator actually runs, all arms spend the same
  budget (exactly, or less than one randomization per variant short).
* L-na never scores worse than L-std on its layout score (errors plus T1/T2 idle decay).
"""

import numpy as np
import pytest
import qiskit_aer.primitives as aer_primitives
from qiskit.primitives.containers.sampler_pub import SamplerPub
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from qrace.arms import ARMS, T0_SHOTS, ZNE_NOISE_FACTORS, Arm, shot_plan
from qrace.bench import make_instance
from qrace.run import check_native, count_bases, esp, idle_decay_cost, layout_score, run_arm, transpile_for_arm

BACKEND = FakeMarrakesh()
GHZ = make_instance("F1", n=4, index=0, variant="ghz")


@pytest.mark.parametrize("arm", ARMS, ids=lambda a: a.id)
def test_every_arm_runs(arm):
    """All 24 arms run and give one finite estimate per observable, close enough to show the mapping is right."""
    evs = run_arm(GHZ.circuit, GHZ.observables, arm, BACKEND).evs
    assert evs.shape == (len(GHZ.observables),)
    assert np.all(np.isfinite(evs))
    # GHZ ideals are [1, 1, 1, 1, 0]; a wrong qubit mapping would give values near 0.
    assert np.all(evs[:4] > 0.5), evs


def test_mitigation_changes_results():
    """M1 and M2 give different estimates from M0, so the options really take effect."""
    m0, m1, m2 = (
        run_arm(GHZ.circuit, GHZ.observables, Arm.from_id(f"L-std|S0|{m}"), BACKEND).evs for m in ("M0", "M1", "M2")
    )
    assert not np.allclose(m0, m1)
    assert not np.allclose(m0, m2)


@pytest.fixture
def shot_counter(monkeypatch):
    """Count every shot the local simulator executes (main circuits and TREX calibration)."""
    counted = []
    original = aer_primitives.SamplerV2.run

    def counting_run(self, pubs, shots=None, **kwargs):
        for pub in pubs:
            p = SamplerPub.coerce(pub, shots)
            n_bindings = int(np.prod(p.parameter_values.shape)) if p.parameter_values.shape else 1
            counted.append(p.shots * n_bindings)
        return original(self, pubs, shots=shots, **kwargs)

    monkeypatch.setattr(aer_primitives.SamplerV2, "run", counting_run)
    return counted


# F5 observables (3 Z, 3 ZZ, 1 X) need two measurement bases, GHZ's need one.
HEA = make_instance("F5", n=4, index=0, reps=1)
SHOT_CASES = [(GHZ, a) for a in ARMS if a.layout == "L-std"] + [
    (HEA, Arm.from_id(i)) for i in ("L-std|S0|M0", "L-std|S2|M1", "L-std|S3|M2")
]


@pytest.mark.parametrize("inst,arm", SHOT_CASES, ids=lambda x: getattr(x, "id", getattr(x, "circuit_id", "")))
def test_equal_cost_in_executed_shots(inst, arm, shot_counter):
    """The shots actually executed match the plan, and no arm exceeds the budget.

    With two bases this also checks that ``count_bases`` agrees with the Estimator's own grouping.
    """
    n_bases = count_bases(inst.observables)
    run_arm(inst.circuit, inst.observables, arm, BACKEND)
    executed = sum(shot_counter)
    plan = shot_plan(arm, n_bases)
    assert executed == plan.total_shots
    budget = n_bases * T0_SHOTS
    n_factors = len(ZNE_NOISE_FACTORS) if arm.uses_zne else 1
    assert budget - n_factors * n_bases * 64 < executed <= budget


@pytest.mark.parametrize("family,n,params", [("F1", 4, {"variant": "ghz"}), ("F4", 6, {"p": 1})])
def test_l_na_is_never_worse_than_l_std(family, n, params):
    """L-na's layout score (errors + idle decay) is at least L-std's."""
    inst = make_instance(family, n=n, index=0, **params)
    std = transpile_for_arm(inst.circuit, Arm.from_id("L-std|S0|M0"), BACKEND)
    na = transpile_for_arm(inst.circuit, Arm.from_id("L-na|S0|M0"), BACKEND)
    assert layout_score(na, BACKEND.target) >= layout_score(std, BACKEND.target)


def test_layout_score_includes_idle_decay():
    """T1/T2 enter the score: idle decay is positive, so the score is below plain ESP."""
    inst = make_instance("F4", n=6, index=0, p=1)
    isa = transpile_for_arm(inst.circuit, Arm.from_id("L-std|S0|M0"), BACKEND)
    assert idle_decay_cost(isa, BACKEND.target) > 0
    assert layout_score(isa, BACKEND.target) < esp(isa, BACKEND.target)


def test_result_records_what_ran():
    """The result carries the exact transpiled circuit, its qubits and the shot plan (for D1.5 rows)."""
    arm = Arm.from_id("L-na|S1|M1")
    res = run_arm(GHZ.circuit, GHZ.observables, arm, BACKEND)
    assert res.arm_id == arm.id
    assert res.isa.layout is not None
    assert res.physical_qubits == list(res.isa.layout.final_index_layout())
    assert res.shots == shot_plan(arm, res.n_bases)
    assert res.stds.shape == res.evs.shape and np.all(res.stds >= 0)
    assert res.job_id is None and res.backend_name == BACKEND.name


def test_given_isa_is_used_as_is():
    """Passing a transpiled circuit skips transpiling and runs exactly that circuit."""
    arm = Arm.from_id("L-std|S0|M0")
    isa = transpile_for_arm(GHZ.circuit, arm, BACKEND)
    assert run_arm(GHZ.circuit, GHZ.observables, arm, BACKEND, isa=isa).isa is isa


def test_fractional_gates_are_refused():
    """A circuit with a fractional gate (rzz) is refused before it runs."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2)
    qc.rzz(0.3, 0, 1)
    with pytest.raises(ValueError, match="non-native"):
        check_native(qc)


def test_zne_keeps_raw_noise_factor_values():
    """M2 results keep the raw estimates at each noise factor; other arms do not."""
    m2 = run_arm(GHZ.circuit, GHZ.observables, Arm.from_id("L-std|S0|M2"), BACKEND)
    assert m2.evs_noise_factors.shape == (len(GHZ.observables), len(ZNE_NOISE_FACTORS))
    assert run_arm(GHZ.circuit, GHZ.observables, Arm.from_id("L-std|S0|M1"), BACKEND).evs_noise_factors is None


def test_works_on_an_eagle_backend():
    """Nothing assumes Heron's cz: on an Eagle backend (ecr gates) L-na, the features and a run all work."""
    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

    from qrace.features import extract_features

    eagle = FakeSherbrooke()
    arm = Arm.from_id("L-na|S0|M0")
    res = run_arm(GHZ.circuit, GHZ.observables, arm, eagle)
    assert "ecr" in res.isa.count_ops()
    assert np.all(res.evs[:4] > 0.5), res.evs
    feats = extract_features(GHZ.circuit, GHZ.observables, arm, eagle, isa=res.isa)
    assert feats["f_err_2q_mean"] > 0
