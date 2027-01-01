"""D2.4: Stage-1 model, grouped splits, cross-validated regret and uncertainty calibration."""

import json
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from qrace.arms import ARMS  # noqa: E402
from qrace.baselines import b3_predicted_mse  # noqa: E402
from qrace.eval import main  # noqa: E402
from qrace.models import (  # noqa: E402
    Stage1,
    calibration_curve,
    circuit_groups,
    cross_validate,
    evaluate,
    feature_columns,
    make_folds,
)

HW_ORACLE1 = Path(__file__).resolve().parents[1] / "qpu/results/train/P1-oracle1-20261204T152125Z-1092fd.parquet"
FAST = {"lgbm": {"n_estimators": 120, "learning_rate": 0.1}, "rf": {"n_estimators": 40}}


def _synthetic(n_per_family=8, regimes=("A", "A-drift", "B", "B-drift"), noise=0.05, seed=0):
    """Rows whose y follows the B3 physics plus noise, so the best arm depends on the features."""
    rng = np.random.default_rng(seed)
    rows = []
    for fam in ("F1", "F2", "F3", "F4", "F5", "F6"):
        for i in range(n_per_family):
            cid = f"{fam}-x-n06-s{i:04d}"
            twin_of = f"{'F4' if i % 2 else 'F5'}-x-n06-s{i:04d}" if fam == "F6" else ""
            base = {
                "esp": rng.uniform(0.4, 0.99),
                "ro": rng.uniform(0.002, 0.08),
                "idle": rng.uniform(0.0, 1.5),
                "dd": float(rng.integers(0, 12)),
                "w": float(rng.integers(1, 4)),
                "depth": float(rng.integers(5, 60)),
            }
            for regime in regimes:
                ro_scale = 2.0 if regime.startswith("B") else 1.0
                drift = rng.uniform(0.9, 1.1) if regime.endswith("drift") else 1.0
                for arm in ARMS:
                    better = 1.03 if arm.layout == "L-na" else 1.0
                    f = {
                        "f_esp": min(base["esp"] * better * drift, 0.999),
                        "f_width": 6.0,
                        "f_obs_weight_mean": base["w"],
                        "f_err_readout_mean": base["ro"] * ro_scale,
                        "f_err_2q_mean": 0.003,
                        "f_idle_decay": base["idle"] / better,
                        "f_t1_mean": 200e-6,
                        "f_t2_mean": 120e-6,
                        "f_dd_windows": base["dd"],
                        "f_shots_per_circuit": {"M0": 4096.0, "M1": 3072.0, "M2": 1024.0}[arm.mitig],
                        "f_zne_var_amp": 15.68 if arm.uses_zne else 1.0,
                        "f_depth": base["depth"],
                        "f_layout_L_na": float(arm.layout == "L-na"),
                        "f_layout_L_std": float(arm.layout == "L-std"),
                        **{f"f_supp_{s}": float(arm.supp == s) for s in ("S0", "S1", "S2", "S3")},
                        **{f"f_mitig_{m}": float(arm.mitig == m) for m in ("M0", "M1", "M2")},
                    }
                    y = np.log10(b3_predicted_mse(arm.id, f)) + rng.normal(0, noise)
                    rows.append(
                        {
                            "circuit_id": cid,
                            "family": fam,
                            "twin_of": twin_of,
                            "regime": regime,
                            "arm_id": arm.id,
                            "y": y,
                            **f,
                        }
                    )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synth():
    return _synthetic()


# --------------------------------------------------------------------------- grouping and folds


def test_twins_are_grouped_with_their_source(synth):
    groups = circuit_groups(synth)
    assert groups["F6-x-n06-s0001"] == groups["F4-x-n06-s0001"]
    assert groups["F6-x-n06-s0002"] == groups["F5-x-n06-s0002"]


def test_identical_structures_are_grouped():
    df = _synthetic(n_per_family=3, regimes=("A",))
    # Make two F1 circuits identical except for their observables.
    a, b = "F1-x-n06-s0000", "F1-x-n06-s0001"
    cols = [c for c in feature_columns(df) if "obs" not in c and "shots" not in c]
    for arm in ARMS:
        src = df[(df.circuit_id == a) & (df.arm_id == arm.id)][cols].to_numpy()
        df.loc[(df.circuit_id == b) & (df.arm_id == arm.id), cols] = src
    df.loc[df.circuit_id == b, "f_obs_weight_mean"] = 3.0
    groups = circuit_groups(df)
    assert groups[a] == groups[b]
    assert groups["F1-x-n06-s0002"] != groups[a]


@pytest.mark.parametrize("scheme", ["lofo", "loro", "kfold"])
def test_no_circuit_group_is_on_both_sides(synth, scheme):
    groups = synth["circuit_id"].map(circuit_groups(synth)).to_numpy()
    folds = make_folds(synth, scheme)
    assert folds
    for fold in folds:
        assert not (fold.train & fold.test).any()
        assert not set(groups[fold.train]) & set(groups[fold.test]), fold.name


def test_lofo_has_one_fold_per_family(synth):
    assert [f.name for f in make_folds(synth, "lofo")] == [f"lofo-F{i}" for i in range(1, 7)]


def test_loro_keeps_a_regime_with_its_drift_twin(synth):
    for fold in make_folds(synth, "loro"):
        test_bases = set(synth.loc[fold.test, "regime"].str.split("-").str[0])
        train_bases = set(synth.loc[fold.train, "regime"].str.split("-").str[0])
        assert len(test_bases) == 1 and not test_bases & train_bases


def test_every_row_is_predicted_once_in_lofo(synth):
    pred = cross_validate(synth, "lofo", kinds=("lgbm",), n_seeds=2, params=FAST)
    assert len(pred) == len(synth)
    assert pred.index.is_unique


# --------------------------------------------------------------------------- the model


def test_stage1_learns_which_arm_is_best(synth):
    pred = cross_validate(synth, "lofo", kinds=("lgbm", "ridge", "rf"), n_seeds=3, params=FAST)
    res = evaluate(pred, kinds=("lgbm", "ridge", "rf"), n_boot=1000)
    p = res["policies"]
    assert res["n_cases"] == 48 * 4
    # y follows features, so a learned selector must beat one arm for everything.
    assert p["lgbm"]["regret_mean"] < p["best_fixed"]["regret_mean"]
    assert res["stage1_vs_best_fixed"]["stage1_better"]
    assert p["B3"]["available"]  # these rows carry B3's features
    for name, s in p.items():
        lo, hi = s["regret_ci95"]
        assert lo <= s["regret_mean"] + 1e-9 and s["regret_mean"] <= hi + 1e-9, name
        assert s["regret_median"] >= 0


def test_calibration_rescaling_reaches_about_68_percent(synth):
    pred = cross_validate(synth, "kfold", kinds=("lgbm",), n_seeds=5, params=FAST)
    cal = evaluate(pred, kinds=("lgbm",), n_boot=200)["calibration"]
    assert 0.6 <= cal["coverage_1sigma_rescaled"] <= 0.76
    assert cal["sigma_scale_all_folds"] > 0
    nominal = [p["nominal"] for p in cal["curve_rescaled"]]
    observed = [p["observed"] for p in cal["curve_rescaled"]]
    assert nominal == sorted(nominal) and observed == sorted(observed)


def test_calibration_curve_of_a_perfect_normal():
    z = np.abs(np.random.default_rng(0).standard_normal(200_000))
    for point in calibration_curve(z):
        assert point["observed"] == pytest.approx(point["nominal"], abs=0.01)


def test_save_load_gives_the_same_predictions(synth, tmp_path):
    model = Stage1(n_seeds=2, params=FAST["lgbm"]).fit(synth)
    model.sigma_scale = 3.0
    model.save(tmp_path / "stage1.pkl")
    again = Stage1.load(tmp_path / "stage1.pkl")
    mu1, s1 = model.predict(synth.head(48))
    mu2, s2 = again.predict(synth.head(48))
    assert np.allclose(mu1, mu2) and np.allclose(s1, s2)
    assert model.pick(synth[(synth.circuit_id == "F1-x-n06-s0000") & (synth.regime == "A")]) in {a.id for a in ARMS}


def test_rows_without_arm_columns_get_them():
    df = _synthetic(n_per_family=2, regimes=("A",))
    df = df.drop(columns=[c for c in df.columns if c.startswith(("f_layout", "f_supp", "f_mitig"))])
    mu, _ = Stage1(n_seeds=1, params=FAST["lgbm"]).fit(df).predict(df)
    assert len(mu) == len(df) and np.isfinite(mu).all()


def test_ridge_and_rf_have_no_sigma(synth):
    for kind in ("ridge", "rf"):
        mu, sigma = Stage1(kind=kind, params=FAST.get(kind, {})).fit(synth.head(480)).predict(synth.head(48))
        assert np.isfinite(mu).all() and np.isnan(sigma).all()


# --------------------------------------------------------------------------- CLI on real data


@pytest.mark.skipif(not HW_ORACLE1.exists(), reason="oracle batch 1 not in this checkout")
def test_cli_on_oracle_batch_1(tmp_path):
    args = ["stage1", "--data", str(HW_ORACLE1), "--scheme", "lofo", "--n-seeds", "2", "--n-boot", "300"]
    assert main([*args, "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "stage1_lofo.json").read_text())
    assert res["n_cases"] == 16 and res["regimes"] == ["hw"]
    assert len(res["folds"]) == 6
    # B1's regret is the same number as in D1.7 and D2.3.
    assert res["policies"]["B1"]["regret_mean"] == pytest.approx(0.751, abs=0.01)
    assert (tmp_path / "stage1_lofo.md").exists()
    assert (tmp_path / "calibration_lofo.png").exists()
    assert len(pd.read_parquet(tmp_path / "stage1_lofo_predictions.parquet")) == 384


@pytest.mark.skipif(not HW_ORACLE1.exists(), reason="oracle batch 1 not in this checkout")
def test_baselines_with_b4_circuits_inside_the_data(tmp_path):
    ids = [
        "F1-ghz-n10-s0003",
        "F1-ghz-n12-s0004",
        "F2-clifford-n08-d2-s0002",
        "F2-clifford-n08-d4-s0011",
        "F3-mirror-n04-d2-s0000",
        "F3-mirror-n10-d4-s0012",
    ]
    args = ["baselines", "--data", str(HW_ORACLE1), "--b4-circuits", ",".join(ids), "--n-boot", "200"]
    assert main([*args, "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "baselines_hw.json").read_text())
    assert res["n_circuits"] == 10  # the 6 calibration circuits are not scored
    assert res["b4_arm"] and res["baselines"]["B4"]["available"]
    picks = pd.read_csv(tmp_path / "baselines_hw.csv", index_col=0)
    assert not set(ids) & set(picks.index)


def test_circuit_bagging_and_sigma_comparison(tmp_path):
    base = ["stage1", "--data", str(HW_ORACLE1), "--scheme", "lofo", "--models", "lgbm", "--n-seeds", "3"]
    old = tmp_path / "old"
    assert main([*base, "--n-boot", "200", "--no-circuit-bagging", "--out", str(old)]) == 0
    new = tmp_path / "new"
    compare = str(old / "stage1_lofo_predictions.parquet")
    assert main([*base, "--n-boot", "200", "--compare", compare, "--out", str(new)]) == 0
    res = json.loads((new / "stage1_lofo.json").read_text())
    assert res["circuit_bagging"] is True and "comparison" in res
    q = res["calibration"]["quality"]
    assert -1 <= q["spearman_within_case_mean"] <= 1 and 0 <= q["shared_shift_share"] <= 1
    assert "Before vs after" in (new / "stage1_lofo.md").read_text()
    # bagged members see different circuits, so their predictions differ more than seed-only members
    df = _synthetic(n_per_family=5, regimes=("A", "B"))
    a = Stage1("lgbm", n_seeds=3, params={"n_estimators": 60}).fit(df)
    b = Stage1("lgbm", n_seeds=3, params={"n_estimators": 60}, circuit_bagging=False).fit(df)
    assert np.mean(a.predict(df)[1]) > np.mean(b.predict(df)[1])
