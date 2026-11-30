"""D1.4: unit tests for the feature extractor."""

from qrace.arms import ARMS, Arm
from qrace.features import arm_features


def test_arm_features_are_one_hot():
    """Each group has exactly one 1.0 and the rest 0.0."""
    for arm in ARMS:
        f = arm_features(arm)
        for prefix in ("f_layout_", "f_supp_", "f_mitig_"):
            group = [v for k, v in f.items() if k.startswith(prefix)]
            assert sorted(group)[-1] == 1.0
            assert sum(group) == 1.0


def test_arm_features_example():
    f = arm_features(Arm.from_id("L-na|S2|M1"))
    assert f["f_layout_L_na"] == 1.0 and f["f_layout_L_std"] == 0.0
    assert f["f_supp_S2"] == 1.0 and f["f_supp_S0"] == 0.0
    assert f["f_mitig_M1"] == 1.0


def test_all_feature_names_start_with_f():
    assert all(name.startswith("f_") for name in arm_features(ARMS[0]))


def test_zne_gets_fewer_shots_per_circuit():
    """ZNE splits its budget over 3 noise levels."""
    m0 = arm_features(Arm.from_id("L-std|S0|M0"))["f_shots_per_circuit"]
    m2 = arm_features(Arm.from_id("L-std|S0|M2"))["f_shots_per_circuit"]
    assert m2 < m0