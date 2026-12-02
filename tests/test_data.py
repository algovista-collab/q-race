"""D1.5: the QRD row contract, Parquet storage and the sealed held-out split (Project Guide §8.2, §13.3)."""

import math
import subprocess

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from qrace.arms import Arm  # noqa: E402
from qrace.bench import make_instance  # noqa: E402
from qrace.data import MSE_CAP, MSE_FLOOR, SchemaError, load_dataset, make_target, validate, write_rows  # noqa: E402
from qrace.pipeline import make_row  # noqa: E402


def _row(family="F1", n=4, arm="L-std|S0|M1", regime="A", estimate=None, **kw):
    params = {"F1": {"variant": "ghz"}, "F7": {"regime": "weak", "steps": 1}}[family]
    inst = make_instance(family, n=n, index=0, **params)
    est = estimate if estimate is not None else [v * 0.9 for v in inst.ideal]
    return make_row(
        inst=inst,
        arm=Arm.from_id(arm),
        estimate=est,
        std_err=[0.01] * len(est),
        regime=regime,
        backend_name="fake_marrakesh",
        sim_method="statevector",
        calib_snapshot_id="fake:A",
        run_id="test",
        sha="abc",
        seed=1,
        n_bases=2,
        features={"f_width": float(n)},
        wall_seconds=0.1,
        **kw,
    )


def test_make_target_averages_first_and_floors():
    mse, y = make_target([0.9, 0.1], [1.0, 0.0])
    assert mse == pytest.approx(0.01)
    assert y == pytest.approx(-2.0)
    assert make_target([1.0], [1.0]) == (0.0, math.log10(MSE_FLOOR))
    with pytest.raises(SchemaError):
        make_target([], [])


def test_unphysical_estimates_are_capped():
    """A diverging extrapolation (inf) or a far-off estimate gets the finite cap y = log10(4)."""
    assert make_target([float("inf"), 0.0], [0.0, 0.0]) == (math.inf, math.log10(MSE_CAP))
    assert make_target([float("nan")], [1.0])[1] == math.log10(MSE_CAP)
    assert make_target([10.0], [0.0]) == (100.0, math.log10(MSE_CAP))
    row = _row(estimate=[float("inf")] + [0.0] * 4)
    assert row["n_nonfinite"] == 1 and math.isinf(row["mse"])
    validate(pd.DataFrame([row]))


def test_valid_rows_pass():
    validate(pd.DataFrame([_row(), _row(arm="L-na|S3|M2")]))


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r.pop("y"), "missing columns"),
        (lambda r: r.update(mse=r["mse"] * 2), "mse does not equal"),
        (lambda r: r.update(regime="Q"), "regime"),
        (lambda r: r.update(arm_id="L-std|S9|M0"), "arm_id"),
        (lambda r: r.update(layout="L-na"), "do not match arm_id"),
        (lambda r: r.update(estimate=r["estimate"][:-1]), "equal length"),
        (lambda r: r.update(regime="hw", sim_method="hardware", job_id=""), "job_id"),
    ],
)
def test_contract_violations_are_reported(mutate, message):
    r = _row()
    mutate(r)
    with pytest.raises(SchemaError, match=message):
        validate(pd.DataFrame([r]))


def test_held_out_rows_are_sealed(tmp_path):
    rows = [_row(), _row(family="F7", n=4)]
    paths = write_rows(rows, tmp_path, "shard-0")
    assert set(paths) == {"train", "sealed_heldout"}
    df = load_dataset(tmp_path)
    assert set(df["family"]) == {"F1"}  # the sealed directory is not read
    assert list(df["estimate"].iloc[0]) == rows[0]["estimate"]
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    with pytest.raises(PermissionError):
        load_dataset(tmp_path, unseal=True, repo=tmp_path)


def test_held_out_rows_outside_the_sealed_directory_are_refused(tmp_path):
    df = pd.DataFrame([_row(), _row(family="F7", n=4)])
    path = tmp_path / "leak.parquet"
    df.to_parquet(path)
    with pytest.raises(SchemaError, match="held-out"):
        load_dataset(path)
