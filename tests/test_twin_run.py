"""D2.6: the twin-run manifest (stored transpiled circuits and ISA twins), dry run and collection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pandas")

from qrace import qpu  # noqa: E402
from qrace.data import load_dataset  # noqa: E402

SMALL = ("F3-mirror-n04-d2-s0000", "F5-hea-r2-n04-s0007")  # the second is a drift circuit


@pytest.fixture(scope="module")
def manifest():
    from qiskit_ibm_runtime.fake_provider import FakeKingston

    insts = [i for i in qpu.select_twin_circuits() if i.circuit_id in SMALL]
    return qpu.build_twin_manifest(FakeKingston(), instances=insts, snapshot_id="snap-test")


def test_twin_selection_and_cap():
    ids = [i.circuit_id for i in qpu.select_twin_circuits()]
    drift = {i.circuit_id for i in qpu.select_drift_circuits()}
    assert len(ids) == 12 and len(set(ids) - drift) == 10  # 12 x 24 twins + 10 x 24 circuits = 528
    assert qpu.PHASE_CAPS_MINUTES["P2"] == 80.0


def test_twin_manifest_contents(manifest):
    assert manifest["kind"] == "twins" and manifest["phase"] == "P2"
    assert manifest["circuits_rerun"] == ["F3-mirror-n04-d2-s0000"]
    assert manifest["circuits_skipped"] == ["F5-hea-r2-n04-s0007"]  # measured by drift #2
    items = [i for j in manifest["jobs"] for i in j["items"]]
    assert manifest["evaluations"] == len(items) == 2 * 24 + 1 * 24
    assert sum(i["kind"] == "isa" for i in items) == 48
    assert set(manifest["transpiled"]) == {f"{c}|{lay}" for c in SMALL for lay in ("L-std", "L-na")}
    circuits = qpu.twin_circuits(manifest)
    for key, c in circuits.items():
        twin, isa = c["twin"], c["circuit"]
        assert twin.count_ops().get("cz", 0) == isa.count_ops().get("cz", 0)  # same two-qubit gates
        meta = c["twin_meta"]
        assert len(meta["labels"]) == len(meta["ideal"]) and all(abs(v) <= 1 for v in meta["ideal"])
        assert key.split("|")[0] in SMALL
    for job in manifest["jobs"]:  # every item of a job has the job's number of bases
        lay = job["arm_id"].split("|")[0]
        for it in job["items"]:
            store = manifest["twins"] if it["kind"] == "isa" else manifest["transpiled"]
            assert store[f"{it['circuit_id']}|{lay}"]["n_bases"] == job["n_bases"]


def test_stored_circuits_are_hash_checked(manifest, tmp_path):
    path = qpu.save_manifest(manifest, tmp_path / "m.json")
    qpu.approve(path, "lead")
    m = qpu.load_manifest(path)
    qpu.verify_approval(m)
    key = next(iter(m["transpiled"]))
    m["transpiled"][key]["sha256"] = "0" * 64
    with pytest.raises(qpu.ReviewError):
        qpu.twin_circuits(m)


def test_chip_observables_fit_the_backend(manifest):
    from qiskit_ibm_runtime.fake_provider import FakeKingston

    backend = FakeKingston()
    job = manifest["jobs"][0]
    pubs = qpu._twin_pubs(manifest, job, qpu.twin_circuits(manifest), qpu._twin_instances(manifest), backend, True)
    for circ, obs, meta in pubs:
        assert circ.num_qubits == backend.num_qubits
        assert all(o.num_qubits == backend.num_qubits for o in obs)
        assert meta["kind"] in ("isa", "circuit") and "features" in meta


def test_dry_run_and_collect_twin_rows(manifest, tmp_path):
    rows = qpu.dry_run(manifest, max_jobs=3)
    n_items = sum(len(j["items"]) for j in manifest["jobs"][:3])
    assert len(rows) == n_items
    twin_rows = [r for r in rows if r["twin_kind"] == "isa"]
    assert twin_rows and all(r["circuit_id"] == r["twin_of"] + "__isa" for r in twin_rows)

    run_dir = tmp_path / "runs" / manifest["manifest_id"]
    run_dir.mkdir(parents=True)
    qpu.save_manifest(manifest, tmp_path / "manifests" / f"{manifest['manifest_id']}.json")
    jobs, results, k = [], {}, 0
    for j, job in enumerate(manifest["jobs"][:3]):
        pubs, datas = [], []
        for it in job["items"]:
            r = rows[k]
            k += 1
            meta = {
                "circuit_id": it["circuit_id"],
                "kind": it["kind"],
                "features": {kk: v for kk, v in r.items() if kk.startswith("f_")},
            }
            if it["kind"] == "isa":
                meta.update({"observables": r["observables"], "ideal": r["ideal"]})
            pubs.append(meta)
            datas.append(
                SimpleNamespace(data=SimpleNamespace(evs=np.array(r["estimate"]), stds=np.array(r["std_err"])))
            )
        jobs.append(
            {
                "job_key": job["job_key"],
                "job_id": f"job{j}",
                "arm_id": job["arm_id"],
                "n_bases": job["n_bases"],
                "pubs": pubs,
            }
        )
        results[f"job{j}"] = SimpleNamespace(result=lambda d=datas: d, usage=lambda: 6.0)
    (run_dir / "submission.json").write_text(
        json.dumps(
            {
                "manifest_id": manifest["manifest_id"],
                "phase": "P2",
                "backend": "ibm_kingston",
                "calib_snapshot_id": "snap1",
                "jobs": jobs,
            }
        )
    )
    written = qpu.collect(
        run_dir, SimpleNamespace(job=lambda jid: results[jid]), out_dir=tmp_path / "hw", qpu_dir=tmp_path
    )
    df = load_dataset(written["train"])
    isa = df[df["twin_kind"] == "isa"]
    assert len(df) == n_items and len(isa) == len(twin_rows)
    assert set(isa["twin_of"]) <= set(SMALL)
    assert np.allclose(df["y"].to_numpy(), [r["y"] for r in rows])


def test_job_qpy_is_saved(manifest, tmp_path):
    circ = qpu.twin_circuits(manifest)[f"{SMALL[0]}|L-std"]["circuit"]
    rec = qpu._save_job_qpy(tmp_path, 0, [circ, circ])
    from qiskit import qpy

    with (tmp_path / rec["qpy_file"]).open("rb") as fh:
        assert len(qpy.load(fh)) == 2
    assert len(rec["qpy_sha256"]) == 64
