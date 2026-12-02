"""D1.7: oracle table, H1 statistics and the heatmap figure."""

import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from qrace.arms import ARMS  # noqa: E402
from qrace.bench import build_suite  # noqa: E402
from qrace.data import write_rows  # noqa: E402
from qrace.eval import B1_ARM, h1_crossfit, h1_statistics, main, oracle_table, plot_heatmap  # noqa: E402
from qrace.pipeline import make_row  # noqa: E402


def _frame(y: np.ndarray):
    rows = []
    for c in range(y.shape[0]):
        for a in range(y.shape[1]):
            rows.append(
                {
                    "circuit_id": f"F1-x-n04-s{c:04d}",
                    "family": "F1",
                    "n_qubits": 4,
                    "arm_id": ARMS[a].id,
                    "regime": "hw",
                    "y": y[c, a],
                }
            )
    return pd.DataFrame(rows)


def test_h1_statistics_on_a_known_table():
    y = np.full((4, 24), -2.0)
    y[0, 0] = y[1, 0] = -3.0  # arm 0 best on two circuits
    y[2, 5] = y[3, 5] = -3.0  # arm 5 best on the other two
    table = oracle_table(_frame(y), "hw")
    stats = h1_statistics(table, n_boot=2000)
    assert stats["n_distinct_winners"] == 2
    assert stats["best_fixed_regret_mean"] == pytest.approx(0.5)  # wrong on half the circuits by 1 decade
    assert stats["best_fixed_regret_ci95"][0] >= 0
    assert stats["b1_regret_mean"] == pytest.approx(1.0)  # B1 is never best here
    assert B1_ARM in table.columns


def test_no_heterogeneity_means_no_h1_signal():
    y = np.tile(np.linspace(-3, -1, 24), (6, 1))  # the same arm wins everywhere
    stats = h1_statistics(oracle_table(_frame(y), "hw"), n_boot=500)
    assert stats["n_distinct_winners"] == 1
    assert stats["best_fixed_regret_mean"] == 0.0
    assert stats["h1_signal"] is False


def test_incomplete_circuits_are_dropped():
    y = np.full((3, 24), -2.0)
    df = _frame(y)
    df = df[~((df["circuit_id"] == "F1-x-n04-s0002") & (df["arm_id"] == ARMS[3].id))]
    assert len(oracle_table(df, "hw")) == 2
    with pytest.raises(ValueError):
        oracle_table(df, "A")


def test_plot_and_cli(tmp_path):
    rng = np.random.default_rng(1)
    insts = [i for i in build_suite("smoke") if i.split == "train"][:5]
    rows = []
    for inst in insts:
        for arm in ARMS:
            scale = 1 - 10 ** rng.uniform(-3, -1)
            rows.append(
                make_row(
                    inst=inst,
                    arm=arm,
                    estimate=[v * scale for v in inst.ideal],
                    std_err=[0.01] * len(inst.ideal),
                    regime="A",
                    backend_name="fake",
                    sim_method="statevector",
                    calib_snapshot_id="fake:A",
                    run_id="t",
                    sha="x",
                    seed=1,
                    n_bases=1,
                    features={"f_width": 4.0},
                    wall_seconds=0.1,
                )
            )
    write_rows(rows, tmp_path / "qrd", "t")
    out = tmp_path / "fig"
    assert (
        main(["heatmap", "--data", str(tmp_path / "qrd"), "--regime", "A", "--out", str(out), "--n-boot", "200"]) == 0
    )
    assert (out / "heatmap_A.png").stat().st_size > 10_000
    assert (out / "heatmap_A.pdf").exists()
    stats = json.loads((out / "h1_A.json").read_text())
    assert stats["n_circuits"] == 5
    assert "crossfit_regret_mean" in stats
    assert "H1 early signal" in (out / "h1_A.md").read_text()
    table = oracle_table(
        pd.read_csv(out / "heatmap_A_y.csv")
        .melt(id_vars="circuit_id", var_name="arm_id", value_name="y")
        .assign(regime="A", family="F1", n_qubits=4),
        "A",
    )
    assert plot_heatmap(table, tmp_path / "again", "t").exists()


def _rows_with_noise(gap: float, se: float = 0.02):
    """5 circuits x 24 arms; arm 'L-std|S0|M0' is better by `gap` on circuits 0-1, 'L-na|S1|M1' on 2-4."""
    insts = [i for i in build_suite("smoke") if i.split == "train"][:5]
    rows = []
    for c, inst in enumerate(insts):
        for arm in ARMS:
            good = (c < 2 and arm.id == "L-std|S0|M0") or (c >= 2 and arm.id == "L-na|S1|M1")
            err = 0.02 if good else 0.02 + gap
            rows.append(
                make_row(
                    inst=inst,
                    arm=arm,
                    estimate=[v - err if v > 0 else v + err for v in inst.ideal],
                    std_err=[se] * len(inst.ideal),
                    regime="A",
                    backend_name="fake",
                    sim_method="statevector",
                    calib_snapshot_id="fake:A",
                    run_id="t",
                    sha="x",
                    seed=1,
                    n_bases=1,
                    features={"f_width": 4.0},
                    wall_seconds=0.1,
                )
            )
    return pd.DataFrame(rows)


def test_crossfit_separates_real_heterogeneity_from_shot_noise():
    real = h1_crossfit(_rows_with_noise(gap=0.2, se=0.005), "A", n_boot=40)
    assert real["crossfit_signal"] and real["crossfit_regret_mean"] > 0.3
    noise_only = h1_crossfit(_rows_with_noise(gap=0.0, se=0.02), "A", n_boot=40)
    assert not noise_only["crossfit_signal"]
