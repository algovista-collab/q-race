"""D2.5: Stage 2 (hardware correction), Stage 3 (budgeted selection) and the offline replay."""

import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")

from qrace.arms import ARMS  # noqa: E402
from qrace.eval import main  # noqa: E402
from qrace.models import Stage1  # noqa: E402
from qrace.select import (  # noqa: E402
    B1_ARM,
    Stage2,
    choose,
    fit_stage2,
    posterior,
    replay,
    select_arm,
    shortlist,
    y_equal_time,
    y_value,
)


def _features(rng, arm, esp, idle):
    f = {
        "f_esp": esp * (1.03 if arm.layout == "L-na" else 1.0),
        "f_idle_fraction": idle,
        "f_err_readout_mean": 0.02,
        "f_layout_L_std": float(arm.layout == "L-std"),
        "f_layout_L_na": float(arm.layout == "L-na"),
    }
    for s in ("S0", "S1", "S2", "S3"):
        f[f"f_supp_{s}"] = float(arm.supp == s)
    for m in ("M0", "M1", "M2"):
        f[f"f_mitig_{m}"] = float(arm.mitig == m)
    return f


def _truth(arm, esp, idle):
    """A made-up error law: mitigation helps, DD helps with idling, low ESP hurts."""
    y = -3.0 + 2.0 * (1 - esp) + 0.6 * idle
    y -= {"M0": 0.0, "M1": 0.4, "M2": 0.7}[arm.mitig]
    y -= 0.5 * idle * (arm.supp in ("S1", "S3"))
    return y


def _sim_rows(n=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        esp, idle = rng.uniform(0.5, 0.95), rng.uniform(0, 1)
        for arm in ARMS:
            rows.append(
                {
                    "circuit_id": f"S{i}",
                    "arm_id": arm.id,
                    "y": _truth(arm, esp, idle) + 0.05 * rng.standard_normal(),
                    **_features(rng, arm, esp, idle),
                }
            )
    return pd.DataFrame(rows)


def _hw_rows(families=("F1", "F2", "F3", "F4"), n_per=4, gap=0.6, seed=1, twin=False):
    """Hardware rows: the sim law plus a constant gap; estimates whose MSE matches 10**y."""
    rng = np.random.default_rng(seed)
    rows = []
    for fam in families:
        for i in range(n_per):
            cid = f"{fam}-x-n04-s{i:04d}"
            esp, idle = rng.uniform(0.5, 0.95), rng.uniform(0, 1)
            for arm in ARMS:
                y = _truth(arm, esp, idle) + gap + 0.1 * rng.standard_normal()
                err = np.sqrt(10**y)
                ideal = np.array([1.0, 0.0, -1.0])
                se = np.full(3, err / 4)
                est = ideal + err * np.array([1.0, -1.0, 1.0])
                ident = f"{cid}__isa" if twin else cid
                rows.append(
                    {
                        "circuit_id": ident,
                        "family": fam,
                        "arm_id": arm.id,
                        "backend": "fake",
                        "regime": "hw",
                        "timestamp": "2026-12-31T00:00:00Z",
                        "twin_of": cid if twin else "",
                        "twin_kind": "isa" if twin else "",
                        "estimate": est,
                        "std_err": se,
                        "ideal": ideal,
                        "y": y_value(est, se, ideal),
                        "qpu_seconds": 2.0 + (arm.mitig == "M2"),
                        **_features(rng, arm, esp, idle),
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def stage1():
    m = Stage1("lgbm", n_seeds=3, params={"n_estimators": 80, "learning_rate": 0.1, "verbose": -1})
    return m.fit(_sim_rows())


def test_y_equal_time_reduces_variance_only():
    est, se, ideal = np.array([0.5, 0.1]), np.array([0.2, 0.2]), np.array([0.4, 0.0])
    assert y_equal_time(est, se, ideal, 1.0) == pytest.approx(y_value(est, se, ideal))
    assert y_equal_time(est, se, ideal, 4.0) < y_value(est, se, ideal)
    assert y_equal_time(est, np.zeros(2), ideal, 4.0) == pytest.approx(y_value(est, se, ideal))


def test_shortlist_and_no_probe_rules():
    mu, sig = np.array([0.0, 0.1, 2.0]), np.array([0.1, 0.1, 0.1])
    assert list(shortlist(mu, sig, 0.0)) == [0]
    assert list(shortlist(mu, sig, 1.0)) == [0, 1]
    called = []
    sel = select_arm(["a", "b", "c"], mu, sig, 1.0, 0, lambda a, p: called.append(a))
    assert sel.arm == "a" and sel.probed == [] and not called


def test_probe_can_change_the_pick():
    mu, sig = np.array([0.0, 0.1]), np.array([0.5, 0.5])

    def probe(arm, probed):  # the twin says arm "a" is much worse than predicted
        m, s = posterior(0.0, 0.5, 2.0, 0.01)
        return np.array([m, 0.1]), np.array([s, 0.5])

    sel = select_arm(["a", "b"], mu, sig, 1.0, 3, probe)
    assert sel.probed[0] == "a" and sel.arm == "b"
    assert len(set(sel.probed)) == len(sel.probed)  # each twin probed at most once


def test_stage2_removes_the_gap(stage1):
    rows = Stage2.prepare(_hw_rows(gap=0.6), stage1)
    s2, mu_loco = fit_stage2(rows)
    raw = float(np.mean(rows["y"] - rows["mu_sim"]))
    assert raw > 0.4
    assert abs(float(np.mean(rows["y"] - mu_loco))) < 0.15
    assert s2.hw_sigma_scale > 0 and len(s2.coefficients()) == 9


def test_replay_with_isa_twins_and_choice(stage1):
    oracle = Stage2.prepare(_hw_rows(), stage1)
    twins = _hw_rows(families=("F3",), seed=1, twin=True)
    grid = replay(oracle, twins, grid_beta=(0.0, 1.0), grid_b=(0, 2), reps=3)
    kinds = grid.groupby("circuit_id")["probe_kind"].first()
    assert set(kinds[kinds == "isa"].index) == {f"F3-x-n04-s{i:04d}" for i in range(4)}
    assert (kinds == "clifford").sum() == 8  # F1 and F2; F4 has no twins
    assert grid.loc[grid["b"] == 0, "probes"].eq(0).all()
    assert grid["probes"].le(grid["b"]).all()
    ch = choose(grid, n_boot=200)
    assert ch["chosen"]["b"] in (0, 2)
    # beta = 0 never probes, so all its cells tie with b = 0: a tie goes to the smaller b
    b0 = [c for c in ch["grid"] if c["beta"] == 0.0]
    assert len({round(c["gain_mean"], 9) for c in b0}) == 1


def test_cli_select(tmp_path, stage1, monkeypatch):
    oracle, twins = _hw_rows(), _hw_rows(families=("F3",), seed=1, twin=True)
    oracle.to_parquet(tmp_path / "oracle.parquet")
    twins.to_parquet(tmp_path / "twins.parquet")
    stage1.save(tmp_path / "s1.pkl")
    out = tmp_path / "sel"
    assert (
        main(
            [
                "select",
                "--hw",
                str(tmp_path / "oracle.parquet"),
                "--twins",
                str(tmp_path / "twins.parquet"),
                "--stage1-model",
                str(tmp_path / "s1.pkl"),
                "--stage2-out",
                str(tmp_path / "s2.pkl"),
                "--reps",
                "2",
                "--n-boot",
                "200",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    res = json.loads((out / "select.json").read_text())
    assert res["n_replay_isa"] == 4 and res["choice"]["chosen"]["beta"] in (0, 0.5, 1, 1.5, 2, 3)
    assert (out / "validation_beta_b.png").exists() and (out / "select.md").exists()
    assert Stage2.load(tmp_path / "s2.pkl").hw_sigma_scale > 0
    assert B1_ARM in set(oracle["arm_id"])
