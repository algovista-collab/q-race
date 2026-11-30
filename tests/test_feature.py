"""D1.4: unit tests for the feature extractor (Project Guide §7.3).

Done when (Deliverables p. 4): features computed for every circuit-arm pair; unit-tested.
"""

import math

import numpy as np
import pytest
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

from qrace.arms import ARMS, Arm
from qrace.bench import build_suite, make_instance
from qrace.features import (
    arm_features,
    circuit_features,
    extract_features,
    features_for_all_arms,
    hardware_features,
    idle_windows,
    light_cone_two_qubit_gates,
    physics_features,
    schedule,
    timing_features,
    zne_variance_amplification,
)
from qrace.run import transpile_for_arm

BACKEND = FakeMarrakesh()
TARGET = BACKEND.target


def _transpiled(family, n, layout="L-std", **params):
    inst = make_instance(family, n=n, index=0, **params)
    isa = transpile_for_arm(inst.circuit, Arm(layout, "S0", "M0"), BACKEND)
    return inst, isa


@pytest.fixture(scope="module")
def ghz():
    return _transpiled("F1", 4, variant="ghz")


@pytest.fixture(scope="module")
def qaoa():
    return _transpiled("F4", 6, p=1)


# --------------------------------------------------------------------------- arm


def test_arm_features_are_one_hot():
    """Each group has exactly one 1.0 and the rest 0.0."""
    for arm in ARMS:
        f = arm_features(arm)
        for prefix in ("f_layout_", "f_supp_", "f_mitig_"):
            group = [v for k, v in f.items() if k.startswith(prefix)]
            assert max(group) == 1.0
            assert sum(group) == 1.0


def test_arm_features_example():
    f = arm_features(Arm.from_id("L-na|S2|M1"))
    assert f["f_layout_L_na"] == 1.0 and f["f_layout_L_std"] == 0.0
    assert f["f_supp_S2"] == 1.0 and f["f_supp_S0"] == 0.0
    assert f["f_mitig_M1"] == 1.0


def test_zne_gets_fewer_shots_per_circuit():
    """ZNE splits its budget over 3 noise levels."""
    m0 = arm_features(Arm.from_id("L-std|S0|M0"))["f_shots_per_circuit"]
    m2 = arm_features(Arm.from_id("L-std|S0|M2"))["f_shots_per_circuit"]
    assert m2 < m0


# --------------------------------------------------------------------------- circuit


def test_circuit_features_ghz4(ghz):
    """Hand-checkable values for GHZ-4: 3 CZ in a chain, all Clifford, no routing overhead."""
    inst, isa = ghz
    f = circuit_features(inst.circuit, isa, inst.observables)
    assert f["f_width"] == 4
    assert f["f_n_2q"] == 3
    assert f["f_depth_2q"] == 3
    assert f["f_swap_overhead"] == 1.0
    assert f["f_clifford_fraction"] == 1.0
    assert f["f_obs_weight_max"] == 4  # XXXX
    assert f["f_lightcone_2q_max"] == 3  # an observable on the last qubit sees the whole chain


def test_non_clifford_circuit_has_lower_clifford_fraction(qaoa):
    inst, isa = qaoa
    assert 0.0 < circuit_features(inst.circuit, isa, inst.observables)["f_clifford_fraction"] < 1.0


def test_light_cone_never_exceeds_all_two_qubit_gates(qaoa):
    inst, isa = qaoa
    n_2q = circuit_features(inst.circuit, isa, inst.observables)["f_n_2q"]
    for label in inst.observables:
        assert 0 <= light_cone_two_qubit_gates(isa, label) <= n_2q


# --------------------------------------------------------------------------- timing


def test_schedule_matches_qiskit_duration(qaoa):
    """Our as-soon-as-possible schedule has the same total duration as Qiskit's estimate."""
    _, isa = qaoa
    total, _ = schedule(isa, TARGET)
    assert total == pytest.approx(isa.estimate_duration(TARGET), rel=1e-9)


def test_timing_features_ranges(qaoa):
    _, isa = qaoa
    f = timing_features(isa, TARGET)
    assert f["f_duration"] > 0
    assert 0.0 <= f["f_idle_fraction"] <= 1.0
    assert 0.0 <= f["f_longest_idle"] <= f["f_duration"]
    assert f["f_dd_windows"] >= 0


def test_idle_windows_are_positive(qaoa):
    _, isa = qaoa
    for gaps in idle_windows(isa, TARGET).values():
        assert all(g > 0 for g in gaps)


# --------------------------------------------------------------------------- hardware


def test_hardware_features_match_the_calibration(ghz):
    """Values come straight from the target: e.g. the max readout error is one of the measured qubits'."""
    _, isa = ghz
    f = hardware_features(isa, TARGET)
    measured = isa.layout.final_index_layout()
    readout = [TARGET["measure"][(q,)].error for q in measured]
    assert f["f_err_readout_max"] == pytest.approx(max(readout))
    assert f["f_err_readout_mean"] == pytest.approx(np.mean(readout))
    assert 0 < f["f_err_2q_mean"] <= f["f_err_2q_max"] < 1
    assert 0 < f["f_t1_min"] <= f["f_t1_mean"]
    assert 0 < f["f_t2_min"] <= f["f_t2_mean"]


# --------------------------------------------------------------------------- physics


def test_zne_variance_amplification_for_1_3_5():
    """Richardson coefficients for (1, 3, 5) are 15/8, -5/4, 3/8: sum of squares 5.21875, times 3 factors."""
    assert zne_variance_amplification((1, 3, 5)) == pytest.approx(5.21875 * 3)


def test_physics_features(ghz):
    inst, isa = ghz
    m0 = physics_features(isa, TARGET, inst.observables, Arm.from_id("L-std|S0|M0"))
    m2 = physics_features(isa, TARGET, inst.observables, Arm.from_id("L-std|S0|M2"))
    assert 0 < m0["f_esp"] <= 1
    assert m0["f_idle_decay"] >= 0
    assert m0["f_readout_loss"] > 0
    assert m0["f_zne_var_amp"] == 1.0 and m2["f_zne_var_amp"] > 1.0


# --------------------------------------------------------------------------- every circuit-arm pair


def test_extract_features_matches_all_arms(ghz):
    """The fast all-arms path gives the same numbers as computing one arm at a time."""
    inst, _ = ghz
    all_arms = features_for_all_arms(inst.circuit, inst.observables, BACKEND)
    for arm in (Arm.from_id("L-std|S1|M1"), Arm.from_id("L-na|S3|M2")):
        single = extract_features(inst.circuit, inst.observables, arm, BACKEND)
        assert single.keys() == all_arms[arm.id].keys()
        for name, value in single.items():
            assert all_arms[arm.id][name] == pytest.approx(value), name


def test_features_for_every_circuit_arm_pair():
    """Done-when of D1.4: features for every circuit of the smoke suite x all 24 arms.

    Every pair has the same feature names, all starting with "f_", all finite and non-negative.
    """
    suite = build_suite("smoke")
    names = None
    for inst in suite:
        per_arm = features_for_all_arms(inst.circuit, inst.observables, BACKEND)
        assert set(per_arm) == {a.id for a in ARMS}
        for feats in per_arm.values():
            if names is None:
                names = set(feats)
            assert set(feats) == names
            assert all(name.startswith("f_") for name in feats)
            assert all(math.isfinite(v) and v >= 0 for v in feats.values()), inst.circuit_id
