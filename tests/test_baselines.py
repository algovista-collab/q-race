"""D2.3: every baseline's pick is computable for every circuit (Deliverables v1.2)."""

import json
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from qrace.arms import ARMS, Arm  # noqa: E402
from qrace.baselines import (  # noqa: E402
    B0_ARM,
    B1_ARM,
    B2_ARM,
    B3_CANDIDATES,
    BASELINES,
    b3_pick,
    b3_predicted_mse,
    b4_arm,
    baseline_picks,
    baseline_summary,
)
from qrace.eval import main  # noqa: E402

HW_ORACLE1 = Path(__file__).resolve().parents[1] / "qpu/results/train/P1-oracle1-20261204T152125Z-1092fd.parquet"


def _features(**over):
    """Features of a clean 4-qubit circuit with weight-2 observables (Heron-like numbers)."""
    f = {
        "f_esp": 0.9,
        "f_width": 4.0,
        "f_obs_weight_mean": 2.0,
        "f_err_readout_mean": 0.01,
        "f_err_2q_mean": 0.003,
        "f_idle_decay": 0.0,
        "f_t1_mean": 200e-6,
        "f_t2_mean": 150e-6,
        "f_dd_windows": 0.0,
        "f_shots_per_circuit": 4096.0,
        "f_zne_var_amp": 1.0,
    }
    f.update(over)
    return f


def _arm_features(arm_id, **over):
    arm = Arm.from_id(arm_id)
    shots = {"M0": 4096.0, "M1": 3072.0, "M2": 1024.0}[arm.mitig]
    amp = 15.68 if arm.uses_zne else 1.0
    return _features(f_shots_per_circuit=shots, f_zne_var_amp=amp, **over)


def _all_arms(**over):
    return {a.id: _arm_features(a.id, **over) for a in ARMS}


def _frame(y: np.ndarray, regime="hw", **feature_over):
    rows = []
    for c in range(y.shape[0]):
        for a, arm in enumerate(ARMS):
            rows.append(
                {
                    "circuit_id": f"F{1 + c % 6}-x-n04-s{c:04d}",
                    "family": f"F{1 + c % 6}",
                    "n_qubits": 4,
                    "arm_id": arm.id,
                    "regime": regime,
                    "y": y[c, a],
                    **_arm_features(arm.id, **feature_over),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B3 physics


def test_b3_candidates_pair_twirling_with_zne():
    assert len(B3_CANDIDATES) == 12
    for arm_id in B3_CANDIDATES:
        arm = Arm.from_id(arm_id)
        assert arm.uses_gate_twirling == arm.uses_zne


def test_b3_noise_free_circuit_needs_no_mitigation():
    feats = _all_arms(f_esp=1.0, f_err_readout_mean=0.0)
    assert b3_pick(feats) == "L-std|S0|M0"  # no bias, so the arm with the most shots wins


def test_b3_bad_readout_turns_on_trex():
    feats = _all_arms(f_esp=0.98, f_err_readout_mean=0.05)  # gates almost perfect, readout poor
    assert Arm.from_id(b3_pick(feats)).mitig == "M1"


def test_b3_noisy_gates_turn_on_zne_with_twirling():
    feats = _all_arms(f_esp=0.5)
    arm = Arm.from_id(b3_pick(feats))
    assert arm.uses_zne and arm.uses_gate_twirling


def test_b3_long_idle_turns_on_dd():
    feats = _all_arms(f_esp=0.995, f_err_readout_mean=0.0, f_idle_decay=0.5, f_dd_windows=4)
    assert Arm.from_id(b3_pick(feats)).uses_dd


def test_b3_no_idle_means_no_dd():
    feats = _all_arms(f_idle_decay=0.0, f_dd_windows=0)
    assert not Arm.from_id(b3_pick(feats)).uses_dd  # DD can only add pulse errors


def test_b3_prefers_the_better_layout():
    feats = _all_arms(f_esp=0.98, f_err_readout_mean=0.0)
    for arm_id in feats:
        if arm_id.startswith("L-na"):
            feats[arm_id]["f_esp"] = 0.999
    assert b3_pick(feats).startswith("L-na")


def test_b3_trex_variance_cost_is_counted():
    f = _features()
    m0 = b3_predicted_mse("L-std|S0|M0", {**f, "f_esp": 1.0, "f_err_readout_mean": 0.0})
    m1 = b3_predicted_mse("L-std|S0|M1", {**f, "f_esp": 1.0, "f_err_readout_mean": 0.0, "f_shots_per_circuit": 3072})
    assert m0 == pytest.approx(1 / 4096) and m1 == pytest.approx(1 / 3072)


def test_b3_needs_its_features():
    with pytest.raises(KeyError):
        b3_predicted_mse("L-std|S0|M0", {"f_esp": 0.9})


# --------------------------------------------------------------------------- picks and regret


def test_every_baseline_picks_an_arm_for_every_circuit():
    rng = np.random.default_rng(0)
    y = rng.normal(-2, 0.5, size=(12, 24))
    df = _frame(y)
    b4 = b4_arm(_frame(rng.normal(-2, 0.5, size=(6, 24))))
    picks = baseline_picks(df, "hw", b4=b4)
    assert len(picks) == 12
    arm_ids = {a.id for a in ARMS}
    for name in BASELINES:
        assert picks[f"{name}_arm"].isin(arm_ids).all(), name
        assert picks[f"{name}_y"].notna().all(), name
        assert (picks[f"{name}_regret"] >= -1e-12).all(), name
    assert (picks["B0_arm"] == B0_ARM).all() and (picks["B1_arm"] == B1_ARM).all() and (picks["B2_arm"] == B2_ARM).all()
    assert (picks["B4_arm"] == b4).all()


def test_regret_is_measured_against_the_oracle():
    y = np.full((2, 24), -2.0)
    i_b1 = [a.id for a in ARMS].index(B1_ARM)
    y[:, i_b1] = -3.0  # IBM default is the best arm on both circuits
    picks = baseline_picks(_frame(y), "hw")
    assert (picks["oracle_arm"] == B1_ARM).all()
    assert picks["B1_regret"].tolist() == [0.0, 0.0]
    assert picks["B0_regret"].tolist() == [1.0, 1.0]
    assert picks["B5_y"].tolist() == pytest.approx([-2 - 1 / 24] * 2)  # mean over 24 arms


def test_b4_is_the_lowest_mean_arm_on_the_calibration_circuits():
    y = np.full((6, 24), -2.0)
    y[:3, 7] = -3.0  # arm 7 wins on half, ...
    y[3:, 9] = -2.6  # ... arm 9 a little on the rest
    assert b4_arm(_frame(y)) == ARMS[7].id


def test_b4_left_empty_before_its_run():
    picks = baseline_picks(_frame(np.full((3, 24), -2.0)), "hw", b4=None)
    assert picks["B4_y"].isna().all()
    assert baseline_summary(picks, n_boot=200)["baselines"]["B4"] == {"available": False}


def test_b5_draw_is_repeatable():
    df = _frame(np.random.default_rng(1).normal(-2, 0.3, size=(8, 24)))
    a = baseline_picks(df, "hw", seed=5)["B5_arm"].tolist()
    assert a == baseline_picks(df, "hw", seed=5)["B5_arm"].tolist()


def test_summary_ci_brackets_the_mean():
    df = _frame(np.random.default_rng(2).normal(-2, 0.5, size=(10, 24)))
    s = baseline_summary(baseline_picks(df, "hw"), n_boot=2000)
    for name in ("B0", "B1", "B2", "B3", "B5"):
        e = s["baselines"][name]
        assert e["regret_ci95"][0] <= e["regret_mean"] <= e["regret_ci95"][1]
    assert s["baselines"]["B5"]["share_pick_is_oracle"] == pytest.approx(1 / 24)


# --------------------------------------------------------------------------- real data and CLI


@pytest.mark.skipif(not HW_ORACLE1.exists(), reason="oracle batch 1 not in this checkout")
def test_every_baseline_on_oracle_batch_1(tmp_path):
    out = tmp_path / "cp2"
    assert main(["baselines", "--data", str(HW_ORACLE1), "--out", str(out), "--n-boot", "500"]) == 0
    picks = pd.read_csv(out / "baselines_hw.csv", index_col=0)
    assert len(picks) == 16
    for name in ("B0", "B1", "B2", "B3", "B5"):
        assert picks[f"{name}_y"].notna().all()
    summary = json.loads((out / "baselines_hw.json").read_text())
    assert summary["b4_arm"] is None and summary["baselines"]["B4"]["available"] is False
    # B1's regret matches the D1.7 number in docs/cp1/h1_hw.json (same data, same definition)
    assert summary["baselines"]["B1"]["regret_mean"] == pytest.approx(0.751, abs=0.01)
    assert "| B3 Physics rule |" in (out / "baselines_hw.md").read_text()


@pytest.mark.skipif(not HW_ORACLE1.exists(), reason="oracle batch 1 not in this checkout")
def test_cli_with_b4_data(tmp_path):
    # Mechanics only: B4 "calibrated" on the same 16 circuits must equal the in-sample best fixed arm.
    args = ["baselines", "--data", str(HW_ORACLE1), "--b4-data", str(HW_ORACLE1), "--out", str(tmp_path)]
    assert main([*args, "--n-boot", "200"]) == 0
    summary = json.loads((tmp_path / "baselines_hw.json").read_text())
    assert summary["b4_arm"] == "L-na|S2|M2"  # best fixed arm of D1.7 (docs/cp1/h1_hw.json)
    assert summary["baselines"]["B4"]["available"] is True
    assert summary["baselines"]["B4"]["regret_mean"] == pytest.approx(0.48, abs=0.01)
