"""D2.8: Reliability Passport JSON v1 for every oracle circuit."""

import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")

from test_select import _hw_rows, _sim_rows  # noqa: E402

from qrace.eval import main  # noqa: E402
from qrace.passport import PASSPORT_VERSION, make_passport  # noqa: E402


def test_passports_cli(tmp_path):
    from qrace.models import Stage1

    Stage1("lgbm", n_seeds=3, params={"n_estimators": 60, "verbose": -1}).fit(_sim_rows()).save(tmp_path / "s1.pkl")
    hw = _hw_rows()
    hw.to_parquet(tmp_path / "hw.parquet")
    sel = tmp_path / "sel"
    common = ["--stage1-model", str(tmp_path / "s1.pkl")]
    assert (
        main(
            [
                "select",
                "--hw",
                str(tmp_path / "hw.parquet"),
                "--twins",
                *common,
                "--stage2-out",
                str(tmp_path / "s2.pkl"),
                "--reps",
                "2",
                "--n-boot",
                "100",
                "--out",
                str(sel),
            ]
        )
        == 0
    )
    out = tmp_path / "passports"
    assert (
        main(
            [
                "passports",
                "--pred",
                str(sel / "stage2_loco_predictions.parquet"),
                "--hw",
                str(tmp_path / "hw.parquet"),
                "--select-json",
                str(sel / "select.json"),
                *common,
                "--out",
                str(out),
            ]
        )
        == 0
    )
    files = sorted(out.glob("*.json"))
    assert len(files) == hw["circuit_id"].nunique()
    p = json.loads(files[0].read_text())
    assert p["passport_version"] == PASSPORT_VERSION
    assert p["recommended"]["arm"] != p["runner_up"]["arm"]
    assert p["recommendation"] == f"EXECUTE with {p['recommended']['arm']}"
    assert p["measured"]["regret"] >= 0 and p["probes"]["used"] == 0
    assert len(p["drivers"]) == 2 and not any(
        d["feature"].startswith(("f_mitig_", "f_supp_", "f_layout_")) for d in p["drivers"]
    )
    assert "Mean measured regret" in (out / "index.md").read_text()


def test_passport_without_model_or_default():
    hw = _hw_rows(families=("F1",), n_per=1)
    hw = hw[hw["arm_id"] != "L-std|S0|M1"].assign(mu_stage2_loco=lambda d: d["y"], sigma_sim=0.1)
    p = make_passport(hw, 2.0)
    assert p["default"] is None and p["drivers"] == [] and p["measured"]["regret"] == 0
    assert p["recommended"]["sigma"] == pytest.approx(0.2)
