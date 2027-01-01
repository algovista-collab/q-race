"""D1.6: QPU manifests, the review gate, budget checks, dry runs and result collection."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pandas")

from qrace import qpu  # noqa: E402
from qrace.arms import ARMS, Arm  # noqa: E402
from qrace.bench import build_suite, make_instance  # noqa: E402
from qrace.data import load_dataset, validate  # noqa: E402


def test_phase1_selection_matches_the_deliverables():
    pilot = qpu.select_pilot_circuits()
    oracle = qpu.select_oracle_circuits(exclude=[i.circuit_id for i in pilot])
    assert len(pilot) == 10 and len(oracle) == 16
    assert len(qpu.PILOT_ARMS) == 8
    assert not {i.circuit_id for i in pilot} & {i.circuit_id for i in oracle}
    assert all(i.split == "train" for i in pilot + oracle)
    assert {i.family for i in oracle} == {"F1", "F2", "F3", "F4", "F5", "F6"}
    assert [i.circuit_id for i in qpu.select_pilot_circuits()] == [i.circuit_id for i in pilot]  # deterministic
    m1 = qpu.build_manifest(pilot, qpu.PILOT_ARMS, backend_name="ibm_test", phase="P1", purpose="pilot")
    m2 = qpu.build_manifest(oracle, ARMS, backend_name="ibm_test", phase="P1", purpose="oracle1")
    assert (m1["evaluations"], m2["evaluations"]) == (80, 384)
    assert m1["est_minutes"] + m2["est_minutes"] == pytest.approx(11.6)
    assert sum(len(j["circuit_ids"]) for j in m2["jobs"]) == 384


def _manifest(tmp_path, n=2, phase="P1"):
    insts = [make_instance("F1", n=4, index=i, variant="ghz") for i in range(n)]
    # build_manifest only needs circuit ids from the suite for execution; use smoke-suite circuits
    insts = [i for i in build_suite("smoke") if i.split == "train"][:n]
    m = qpu.build_manifest(
        insts,
        [Arm.from_id("L-std|S0|M0"), Arm.from_id("L-na|S2|M1")],
        backend_name="fake_marrakesh",
        phase=phase,
        purpose="test",
        suite="smoke",
    )
    return qpu.save_manifest(m, tmp_path / "manifests" / f"{m['manifest_id']}.json")


def test_review_gate(tmp_path):
    path = _manifest(tmp_path)
    with pytest.raises(qpu.ReviewError, match="not approved"):
        qpu.verify_approval(qpu.load_manifest(path))
    qpu.approve(path, "Sumit Tapas Chongder")
    qpu.verify_approval(qpu.load_manifest(path))
    m = qpu.load_manifest(path)
    m["jobs"][0]["default_shots"] += 1  # an edit after approval
    qpu.save_manifest(m, path)
    with pytest.raises(qpu.ReviewError, match="changed after approval"):
        qpu.verify_approval(qpu.load_manifest(path))


def test_submit_guards(tmp_path):
    path = _manifest(tmp_path)
    fake = SimpleNamespace(name="fake_marrakesh")
    with pytest.raises(qpu.ReviewError):
        qpu.submit(path, fake, confirm=True, qpu_dir=tmp_path)  # unapproved
    qpu.approve(path, "lead")
    with pytest.raises(qpu.ReviewError, match="confirm"):
        qpu.submit(path, fake, confirm=False, qpu_dir=tmp_path)
    with pytest.raises(qpu.ReviewError, match="not ibm_other"):
        qpu.submit(path, SimpleNamespace(name="ibm_other"), confirm=True, qpu_dir=tmp_path)


def test_held_out_circuits_are_refused_before_the_freeze():
    f7 = make_instance("F7", n=4, index=0, regime="weak", steps=1)
    with pytest.raises(PermissionError):
        qpu.build_manifest([f7], [ARMS[0]], backend_name="x", phase="P1", purpose="t")


def test_budget(tmp_path):
    m = qpu.load_manifest(_manifest(tmp_path))
    qpu.check_budget(m, tmp_path / "log.csv", phase_used=0.0)
    with pytest.raises(qpu.BudgetError):
        qpu.check_budget(m, tmp_path / "log.csv", qpu.PHASE_CAPS_MINUTES["P1"])


def test_dry_run_and_collect(tmp_path, monkeypatch):
    path = _manifest(tmp_path, n=1)
    manifest = qpu.load_manifest(path)
    rows = qpu.dry_run(manifest)
    # collect writes QPU_LOG.csv while it runs; the code version must be read once, before that
    shas = iter(["abc123", "abc123+dirty", "abc123+dirty", "abc123+dirty"])
    monkeypatch.setattr(qpu, "git_sha", lambda: next(shas))
    assert len(rows) == manifest["evaluations"] == 2
    import pandas as pd

    validate(pd.DataFrame(rows))

    # collect() on a fake service whose jobs return the dry-run estimates
    run_dir = tmp_path / "runs" / manifest["manifest_id"]
    run_dir.mkdir(parents=True)
    jobs, results = [], {}
    for k, job in enumerate(manifest["jobs"]):
        row = rows[k]
        jobs.append(
            {
                "job_key": job["job_key"],
                "job_id": f"job{k}",
                "arm_id": job["arm_id"],
                "n_bases": job["n_bases"],
                "pubs": [
                    {"circuit_id": cid, "features": {kk: v for kk, v in row.items() if kk.startswith("f_")}}
                    for cid in job["circuit_ids"]
                ],
            }
        )
        data = SimpleNamespace(evs=np.array(row["estimate"]), stds=np.array(row["std_err"]))
        results[f"job{k}"] = SimpleNamespace(result=lambda d=data: [SimpleNamespace(data=d)], usage=lambda: 3.0)
    (run_dir / "submission.json").write_text(
        json.dumps(
            {
                "manifest_id": manifest["manifest_id"],
                "phase": "P1",
                "backend": "ibm_test",
                "calib_snapshot_id": "snap1",
                "jobs": jobs,
            }
        )
    )
    service = SimpleNamespace(job=lambda jid: results[jid])
    written = qpu.collect(run_dir, service, out_dir=tmp_path / "hw", qpu_dir=tmp_path)
    df = load_dataset(written["train"])
    assert set(df["git_sha"]) == {"abc123"}
    assert set(df["regime"]) == {"hw"} and set(df["job_id"]) == {"job0", "job1"}
    assert np.allclose(df["qpu_seconds"], 3.0)
    with (tmp_path / "QPU_LOG.csv").open() as fh:
        log = list(csv.DictReader(fh))
    assert len(log) == 2 and float(log[-1]["minutes_left"]) == pytest.approx(qpu.ALLOCATION_MINUTES - 6 / 60)
    assert qpu.minutes_used(tmp_path / "QPU_LOG.csv") == pytest.approx(0.1)


def test_calibration_snapshot_has_what_features_need():
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    snap = qpu.calibration_snapshot(FakeMarrakesh())
    assert len(snap["qubits"]) == 156
    assert {"cz", "sx", "x", "measure"} <= set(snap["gates"])


def test_cli_plan_writes_two_manifests(tmp_path, capsys):
    assert qpu.main(["plan", "--backend", "ibm_test", "--out", str(tmp_path)]) == 0
    files = sorted(tmp_path.glob("*.json"))
    assert len(files) == 2
    assert "P1 total: 11.6 min" in capsys.readouterr().out


# --------------------------------------------------------------------------- Phase 2 (D2.2, D2.3)


def test_phase2_selection_matches_the_deliverables():
    used = set(qpu.used_circuit_ids())
    oracle2 = qpu.select_oracle2_circuits()
    b4 = qpu.select_b4_circuits(exclude=[i.circuit_id for i in oracle2])
    drift = qpu.select_drift_circuits()
    ids2, ids_b4 = {i.circuit_id for i in oracle2}, {i.circuit_id for i in b4}
    assert len(used) == 26 and len(oracle2) == 32 and len(b4) == 6 and len(drift) == 3
    assert not ids2 & used and not ids_b4 & used and not ids2 & ids_b4  # nothing runs twice
    full_by_id = {i.circuit_id: i for i in build_suite("full")}
    prints = [qpu.circuit_fingerprint(full_by_id[c]) for c in sorted(used)] + [
        qpu.circuit_fingerprint(i) for i in oracle2 + b4
    ]
    assert len(set(prints[26:])) == 38 and not set(prints[26:]) & set(prints[:26])  # no identical circuit either
    assert all(i.split == "train" and i.n_qubits <= 12 for i in oracle2 + b4)  # never F7/F8 before the freeze
    assert {i.family for i in oracle2} == {"F1", "F2", "F3", "F4", "F5", "F6"}
    assert {i.family for i in b4} == {"F1", "F2", "F3"}
    assert {i.circuit_id for i in drift} <= used  # drift repeats re-run batch-1 circuits
    assert [i.circuit_id for i in qpu.select_oracle2_circuits()] == [i.circuit_id for i in oracle2]  # deterministic
    full = {i.circuit_id for i in build_suite("full")}
    assert used | ids2 | ids_b4 <= full  # D2.1 simulates every hardware circuit too
    spe = qpu.MEASURED_SECONDS_PER_EVALUATION
    m2 = qpu.build_manifest(
        oracle2, ARMS, backend_name="ibm_test", phase="P2", purpose="oracle2", suite="full", seconds_per_evaluation=spe
    )
    mb4 = qpu.build_manifest(
        b4, ARMS, backend_name="ibm_test", phase="P2", purpose="b4", suite="full", seconds_per_evaluation=spe
    )
    assert (m2["evaluations"], mb4["evaluations"]) == (768, 144)
    assert sum(len(j["circuit_ids"]) for j in m2["jobs"]) == 768
    assert m2["est_minutes"] + mb4["est_minutes"] == pytest.approx(912 * 2.52 / 60, abs=0.02)
    assert set(qpu._instances(m2)) == ids2  # the manifest can be executed from its suite


def test_plan_p2_and_drift_cli(tmp_path, capsys):
    out = tmp_path / "manifests"
    assert qpu.main(["plan-p2", "--backend", "ibm_test", "--out", str(out), "--qpu-dir", str(tmp_path)]) == 0
    assert qpu.main(["plan-drift", "--backend", "ibm_test", "--out", str(out), "--qpu-dir", str(tmp_path)]) == 0
    files = sorted(p.name for p in out.glob("*.json"))
    assert [f.split("-")[1] for f in files] == ["b4", "drift", "oracle2"]
    text = capsys.readouterr().out
    assert "768 evaluations" in text and "144 evaluations" in text and "72 evaluations" in text
    assert "of 80.0 min (cap)" in text and "WARNING" not in text  # P2 cap 80 min (1 Jan 2027)
    for p in out.glob("*.json"):
        m = qpu.load_manifest(p)
        assert m["phase"] == "P2" and m["seconds_per_evaluation"] == 2.52
        with pytest.raises(qpu.ReviewError, match="not approved"):
            qpu.verify_approval(m)


def test_oracle1k_reruns_batch_1_on_qpu_a(tmp_path, capsys):
    # The same 16 circuits as oracle batch 1 (P1): ibm_marrakesh was retired, ibm_kingston is QPU A.
    pilot = {i.circuit_id for i in qpu.select_pilot_circuits()}
    batch1 = set(qpu.used_circuit_ids()) - pilot
    rerun = qpu.select_oracle1k_circuits()
    assert {i.circuit_id for i in rerun} == batch1 and len(rerun) == 16
    drift = [i.circuit_id for i in qpu.select_drift_circuits()]
    assert drift == ["F1-ghz-n12-s0004", "F4-qaoa-p2-n10-s0010", "F5-hea-r2-n04-s0007"]
    assert set(drift) <= batch1  # the re-run is the drift circuits' day 0 on ibm_kingston
    out = tmp_path / "manifests"
    args = ["plan-oracle1k", "--backend", "ibm_kingston", "--out", str(out), "--qpu-dir", str(tmp_path)]
    assert qpu.main([*args, "--seconds-per-eval", "2.16"]) == 0
    (path,) = out.glob("P2-oracle1k-*.json")
    m = qpu.load_manifest(path)
    assert (m["phase"], m["purpose"], m["backend"], m["suite"]) == ("P2", "oracle1k", "ibm_kingston", "pilot")
    assert m["evaluations"] == 384 and m["est_minutes"] == pytest.approx(384 * 2.16 / 60, abs=0.01)
    assert set(qpu._instances(m)) == batch1
    assert "of 80.0 min (cap)" in capsys.readouterr().out


def test_blind_selection_is_fixed_balanced_and_heldout_only():
    # D2.7: the blind circuits are fixed by rule before the freeze (PREREGISTRATION.md section 4)
    from collections import Counter

    order = qpu.blind_order()
    blind = qpu.select_blind_circuits()
    ids = [i.circuit_id for i in blind]
    assert len(blind) == 48 and len(set(ids)) == 48
    assert all(i.split == "heldout" and i.family in ("F7", "F8") for i in blind)
    assert all(i.n_qubits <= qpu.BLIND_MAX_QUBITS for i in blind)
    assert len({qpu.circuit_fingerprint(i) for i in blind}) == 48  # no identical circuits
    assert ids == [i.circuit_id for i in qpu.select_blind_circuits()]  # deterministic
    assert ids == [i.circuit_id for i in order["F7"][:24] + order["F8"][:24]]
    # the oracle subsets are prefixes of the same order (A: 12 + 12, B: 8 + 8)
    for k in (12, 8):
        sub = [i.circuit_id for i in qpu.select_blind_oracle_circuits(per_family=k)]
        assert sub == [i.circuit_id for i in order["F7"][:k] + order["F8"][:k]]
    # balanced over the primary strata for every subset size used
    for k in (8, 12, 16, 24):
        f7 = Counter(i.params["regime"] for i in order["F7"][:k])
        f8 = Counter(bool(i.params["exact"]) for i in order["F8"][:k])
        assert len(f7) == 4 and max(f7.values()) - min(f7.values()) <= 1
        assert len(f8) == 2 and max(f8.values()) - min(f8.values()) <= 1
    # never overlaps the circuits run on hardware before the freeze
    assert not set(ids) & set(qpu.used_circuit_ids())


def test_twin_circuits_are_non_clifford_oracle_circuits():
    # D2.6 / H3b: 4 each of F3, F4, F5, chosen by a fixed rule from the 48 oracle circuits
    twins = qpu.select_twin_circuits()
    oracle = {i.circuit_id for i in qpu.select_oracle1k_circuits() + qpu.select_oracle2_circuits()}
    assert len(twins) == 12 and {i.circuit_id for i in twins} <= oracle
    assert sorted(i.family for i in twins) == ["F3"] * 4 + ["F4"] * 4 + ["F5"] * 4
