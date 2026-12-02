"""D1.5: the simulation pipeline (task planning, evaluation and the qrace-data CLI)."""

import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from qrace.arms import Arm  # noqa: E402
from qrace.bench import build_suite, make_instance  # noqa: E402
from qrace.data import load_dataset, validate  # noqa: E402
from qrace.features import extract_features  # noqa: E402
from qrace.pipeline import _variants, evaluate_task, main, plan_tasks  # noqa: E402


def test_variant_parsing():
    assert len(_variants("all")) == 10
    assert _variants("base") == [(r, False) for r in "ABCDE"]
    assert _variants("A,B-drift") == [("A", False), ("B", True)]


def test_plan_excludes_held_out_by_default():
    suite = build_suite("smoke")
    tasks = plan_tasks(suite, _variants("base"))
    assert all(suite[t.circuit_index].split == "train" for t in tasks)
    with_heldout = plan_tasks(suite, _variants("base"), include_heldout=True)
    assert len(with_heldout) > len(tasks)


def test_evaluate_task_produces_valid_rows():
    import pandas as pd

    inst = make_instance("F1", n=4, index=0, variant="ghz")
    arms = [Arm.from_id(a) for a in ("L-std|S0|M0", "L-std|S2|M1", "L-na|S1|M2")]
    rows, skipped = evaluate_task(inst, "C", True, arms=arms, run_id="t", sha="x")
    assert skipped == []
    assert [r["arm_id"] for r in rows] == [a.id for a in arms]
    assert {r["regime"] for r in rows} == {"C-drift"}
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    names = set(extract_features(inst.circuit, list(inst.observables), arms[0], FakeMarrakesh()))
    assert all(names <= set(r) for r in rows)  # every row carries the full D1.4 feature set
    validate(pd.DataFrame(rows))


def test_too_wide_circuits_are_skipped():
    inst = make_instance("F1", n=6, index=0, variant="ghz")
    rows, skipped = evaluate_task(inst, "A", False, arms=[Arm.from_id("L-std|S0|M0")], max_active_qubits=4)
    assert rows == [] and skipped[0]["active_qubits"] == 6


def test_cli_run_validate_summary(tmp_path, capsys):
    out = tmp_path / "qrd"
    args = [
        "run",
        "--suite",
        "smoke",
        "--variants",
        "A",
        "--limit",
        "1",
        "--out",
        str(out),
        "--arms",
        "L-std|S0|M0,L-na|S0|M1",
    ]
    assert main(args) == 0
    assert main(["validate", str(out)]) == 0
    assert main(["summary", str(out)]) == 0
    assert "Total: 2 rows" in capsys.readouterr().out
    log = json.loads(next((out / "logs").glob("*.json")).read_text())
    assert log["rows"] == 2 and log["seconds_per_row"] > 0
    assert main(args) == 0  # second call: the shard log exists, nothing is redone
    assert len(load_dataset(out)) == 2
