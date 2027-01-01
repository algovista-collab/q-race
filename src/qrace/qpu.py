"""QPU runs with a review gate: manifest -> review -> dry run -> submit -> collect (D1.6).

The QPU rules of the Project Guide (§10) are enforced in code, not only in prose:

1. **Every QPU run starts as a manifest** (JSON): which circuits, which arms, how the jobs are
   grouped, the shot plan, and the estimated QPU minutes against the phase budget.
2. **The lead reviews it** and records approval with ``qrace-qpu approve`` (a SHA-256 of the
   manifest content is stored; any later edit invalidates the approval).
3. **Dry run first:** ``qrace-qpu dry-run`` executes the same job code on a fake backend.
4. **Submit** (Arpitha's account) refuses manifests that are unapproved, changed after approval,
   over budget, aimed at a different backend, or that contain held-out circuits (F7/F8) before
   the freeze tag exists.
5. **Collect** turns finished jobs into QRD rows (``regime = "hw"``) with job IDs, the
   calibration snapshot taken at submission, and QPU seconds from ``job.usage()``. Every job is
   appended to the QPU log (``qpu/QPU_LOG.csv``: minutes used and minutes left).

Job grouping and equal cost: the client-side Estimator applies one set of options (and one
``default_shots``) per job, and an arm's equal-cost shot plan depends on the number of
measurement bases of the circuit (:func:`qrace.arms.shot_plan`). Jobs are therefore grouped by
*(arm, number of bases)*; every circuit in a job gets exactly its planned main-circuit shots.
TREX calibration circuits run once per job and are shared by its circuits, so their cost is
apportioned in ``shots_total``. Jobs are submitted in a seeded random order, which interleaves
arms so that calibration drift affects all arms alike.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import time
import uuid
import warnings
import zlib
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from qrace import __version__
from qrace.arms import (
    ARMS,
    LAYOUTS,
    SHOTS_PER_RANDOMIZATION,
    TREX_CALIBRATION_RANDOMIZATIONS,
    Arm,
    configure,
    shot_plan,
)
from qrace.bench import BenchmarkInstance, build_suite
from qrace.bench.core import derive_rng
from qrace.data import git_sha
from qrace.features import arm_features, layout_features, physics_features
from qrace.run import compact, count_bases, transpile_for_arm

__all__ = [
    "ALLOCATION_MINUTES",
    "MEASURED_SECONDS_PER_EVALUATION",
    "PHASE_CAPS_MINUTES",
    "SECONDS_PER_EVALUATION",
    "BudgetError",
    "ReviewError",
    "approve",
    "build_manifest",
    "calibration_snapshot",
    "circuit_fingerprint",
    "collect",
    "dry_run",
    "load_manifest",
    "main",
    "minutes_used",
    "save_manifest",
    "BLIND_MAX_QUBITS",
    "blind_order",
    "select_b4_circuits",
    "select_blind_circuits",
    "select_blind_oracle_circuits",
    "select_drift_circuits",
    "select_oracle1k_circuits",
    "select_oracle2_circuits",
    "select_oracle_circuits",
    "select_twin_circuits",
    "build_twin_manifest",
    "twin_circuits",
    "select_pilot_circuits",
    "used_circuit_ids",
    "submit",
    "verify_approval",
]

ALLOCATION_MINUTES = 170.0
#: QPU minutes per phase. Planned (Deliverables v1.4): P2 32.4, P3 40. P1 raised from 12 to 20 min
#: on 4 Dec 2026 with lead approval, after the pilot measured 2.52 s per evaluation (plan 1.5 s).
#: P3 40 -> 60 min on 25 Dec 2026 (lead decision, PREREGISTRATION.md section 6): the pre-registered
#: P3 plan is at most 1,512 evaluations, 55.5 min at the measured 2.2 s per evaluation.
#: P2 70 -> 80 min on 1 Jan 2027 (lead decision, PREREGISTRATION.md rc2 sections 5.3 and 6): the twin run
#: also re-runs 10 of its 12 circuits in the same session (528 evaluations instead of 288).
PHASE_CAPS_MINUTES = {"P1": 20.0, "P2": 80.0, "P3": 60.0}
#: Planning assumption (Project Guide §10); replaced by the measured value after the P1 pilot.
SECONDS_PER_EVALUATION = 1.5
#: Measured by the P1 pilot on ibm_marrakesh (4 Dec 2026: 80 evaluations in 202 s). Used for every P2 plan.
MEASURED_SECONDS_PER_EVALUATION = 2.52
#: Arms of the cost-calibration pilot: both layouts x {none, DD+TREX, twirl+TREX, DD+twirl+ZNE}.
PILOT_ARMS = tuple(Arm.from_id(f"{lay}|{rest}") for lay in LAYOUTS for rest in ("S0|M0", "S1|M1", "S2|M1", "S3|M2"))
QPU_DIR = Path("qpu")
LOG_FIELDS = [
    "timestamp",
    "manifest_id",
    "phase",
    "job_key",
    "job_id",
    "arm_id",
    "circuits",
    "est_seconds",
    "usage_seconds",
    "minutes_used_total",
    "minutes_left",
]


class ReviewError(PermissionError):
    """The manifest is not approved, or it changed after approval."""


class BudgetError(ValueError):
    """The manifest would exceed its phase budget or the allocation."""


# --------------------------------------------------------------------------- circuit selection


def _stratified(instances: Sequence[BenchmarkInstance], quota: dict[str, int], max_qubits: int, seed: int, tag: str):
    rng = derive_rng(seed, "qpu-selection", tag)
    chosen = []
    for family, k in quota.items():
        pool = [i for i in instances if i.family == family and i.split == "train" and i.n_qubits <= max_qubits]
        pool.sort(key=lambda i: i.circuit_id)
        idx = rng.permutation(len(pool))[:k]
        chosen += [pool[j] for j in sorted(idx)]
    return chosen


def select_pilot_circuits(seed: int = 2026) -> list[BenchmarkInstance]:
    """10 small training circuits for the cost-calibration pilot (10 x 8 arms = 80 evaluations)."""
    quota = {"F1": 2, "F2": 2, "F3": 1, "F4": 2, "F5": 2, "F6": 1}
    return _stratified(build_suite("pilot"), quota, max_qubits=8, seed=seed, tag="pilot")


def select_oracle_circuits(seed: int = 2026, exclude: Iterable[str] = ()) -> list[BenchmarkInstance]:
    """16 training circuits for the first hardware oracle batch (16 x 24 = 384 evaluations)."""
    skip = set(exclude)
    pool = [i for i in build_suite("pilot") if i.circuit_id not in skip]
    quota = {"F1": 3, "F2": 3, "F3": 2, "F4": 3, "F5": 3, "F6": 2}
    return _stratified(pool, quota, max_qubits=12, seed=seed, tag="oracle-1")


def circuit_fingerprint(inst: BenchmarkInstance) -> str:
    """Hash of the circuit's gates, qubits and angles (not its observables or id).

    Some instances share an identical circuit and differ only in their observables (for example every
    n-qubit GHZ state). On hardware such a copy adds little new information, so Phase-2 selections skip it.
    """
    c = inst.circuit
    body = [
        (
            ins.operation.name,
            tuple(c.find_bit(q).index for q in ins.qubits),
            tuple(f"{float(p):.12g}" for p in ins.operation.params),
        )
        for ins in c.data
    ]
    return hashlib.sha256(repr((c.num_qubits, body)).encode()).hexdigest()


def _new_circuits(exclude: Iterable[str], seed: int) -> list[BenchmarkInstance]:
    """``full``-suite instances whose circuit differs from every excluded or already-run circuit, one per circuit."""
    suite = build_suite("full")
    skip_ids = set(used_circuit_ids(seed)) | set(exclude)
    seen = {circuit_fingerprint(i) for i in suite if i.circuit_id in skip_ids}
    pool = []
    for inst in sorted(suite, key=lambda i: i.circuit_id):
        fp = circuit_fingerprint(inst)
        if inst.circuit_id not in skip_ids and fp not in seen:
            seen.add(fp)
            pool.append(inst)
    return pool


def used_circuit_ids(seed: int = 2026) -> list[str]:
    """Circuits already run on hardware in P1 (pilot and oracle batch 1), in a fixed order."""
    pilot = select_pilot_circuits(seed)
    oracle = select_oracle_circuits(seed, exclude=[i.circuit_id for i in pilot])
    return [i.circuit_id for i in pilot + oracle]


def select_oracle2_circuits(seed: int = 2026, exclude: Iterable[str] = ()) -> list[BenchmarkInstance]:
    """32 more training circuits for the second oracle batch (32 x 24 = 768 evaluations, D2.2).

    Drawn from the ``full`` suite (the pilot suite has too few unused circuits per family), training
    families F1-F6 only, at most 12 qubits like batch 1, and never a circuit already run on hardware.
    The full suite contains every pilot-suite circuit, so D2.1 has simulation rows for all 48.
    A circuit identical to one already run (same gates, different observables) is skipped.
    """
    pool = _new_circuits(exclude, seed)
    quota = {"F1": 6, "F2": 6, "F3": 4, "F4": 6, "F5": 6, "F6": 4}
    return _stratified(pool, quota, max_qubits=12, seed=seed, tag="oracle-2")


def select_b4_circuits(seed: int = 2026, exclude: Iterable[str] = ()) -> list[BenchmarkInstance]:
    """6 benchmark circuits for baseline B4, device-level calibration (6 x 24 = 144 evaluations, D2.3).

    Mitiq-Calibrator style: generic benchmarks with known answers (GHZ/graph states, random Clifford,
    mirror circuits), two of each, separate from every oracle circuit (also by content).
    """
    pool = _new_circuits(exclude, seed)
    quota = {"F1": 2, "F2": 2, "F3": 2}
    return _stratified(pool, quota, max_qubits=12, seed=seed, tag="b4")


def select_oracle1k_circuits(seed: int = 2026) -> list[BenchmarkInstance]:
    """The 16 circuits of oracle batch 1 (P1, ibm_marrakesh), re-run with all 24 arms on QPU A.

    ibm_marrakesh was retired on 15 Dec 2026 and ibm_kingston became QPU A. Re-running batch 1
    there gives all 48 oracle circuits on one device, 16 circuits measured on two devices (H5),
    and the day-0 data of the drift circuits (a subset of batch 1). Same rule as in P1, so the
    same 16 circuits.
    """
    pilot = select_pilot_circuits(seed)
    return select_oracle_circuits(seed, exclude=[i.circuit_id for i in pilot])


def select_drift_circuits(seed: int = 2026) -> list[BenchmarkInstance]:
    """3 circuits of oracle batch 1, re-run with all 24 arms on two other days (2 x 72 = 144 evaluations, D2.2).

    One GHZ/graph state, one QAOA and one hardware-efficient ansatz circuit, so both Clifford and
    non-Clifford structures are covered. They come from batch 1 because it already has day-0 data.
    """
    return _stratified(
        select_oracle1k_circuits(seed), {"F1": 1, "F4": 1, "F5": 1}, max_qubits=12, seed=seed, tag="drift"
    )


def select_twin_circuits(seed: int = 2026) -> list[BenchmarkInstance]:
    """12 oracle circuits whose ISA twins run with all 24 arms on QPU A (D2.6 / H3b; D2.5 tuning).

    Four each of F3, F4 and F5: the oracle families whose ISA twin differs from the circuit (F1, F2
    and F6 are Clifford, so their twin is the circuit itself). Picked by this fixed rule from the 48
    oracle circuits, never by results (PREREGISTRATION.md section 5).
    """
    pool = select_oracle1k_circuits(seed) + select_oracle2_circuits(seed)
    return _stratified(pool, {"F3": 4, "F4": 4, "F5": 4}, max_qubits=12, seed=seed, tag="twins")


#: Widest blind circuit. Every hardware row used to train or correct the model has at most 12 qubits,
#: so a blind result cannot be blamed on width extrapolation (PREREGISTRATION.md section 4).
BLIND_MAX_QUBITS = 12


def _blind_strata(inst: BenchmarkInstance) -> tuple:
    """(primary, secondary) stratum: F7 (field regime, width); F8 (exact phase or not, width)."""
    if inst.family == "F7":
        return str(inst.params["regime"]), inst.n_qubits
    return bool(inst.params["exact"]), inst.n_qubits


def _round_robin(groups: list[list], rng) -> list:
    """Visit the groups in a shuffled order, one item of each per round, until all are used."""
    groups = [groups[j] for j in rng.permutation(len(groups))]
    out: list = []
    for depth in range(max(len(g) for g in groups)):
        out += [g[depth] for g in groups if depth < len(g)]
    return out


def blind_order(seed: int = 2026) -> dict[str, list[BenchmarkInstance]]:
    """Held-out F7 and F8 circuits in the pre-registered selection order, per family (D2.7).

    Uses only the suite definition (ids, widths, parameters), never a simulated or measured value,
    so it does not open the sealed rows. One circuit per content (``circuit_fingerprint``), at most
    :data:`BLIND_MAX_QUBITS` qubits. Two-level stratified round-robin with seeded shuffles: inside
    each primary stratum (F7 field regime; F8 exact or inexact phase) the widths are visited
    round-robin, then the primary strata are interleaved round-robin. Every prefix of the order is
    therefore balanced over the primary strata (counts differ by at most one) and spread over widths,
    so the blind set, the blind oracle subset and the QPU-B subsets are all prefixes of one order.
    """
    rng = derive_rng(seed, "qpu-selection", "blind")
    seen: set[str] = set()
    pool = []
    for inst in sorted(build_suite("full"), key=lambda i: i.circuit_id):
        if inst.split != "heldout" or inst.n_qubits > BLIND_MAX_QUBITS:
            continue
        fp = circuit_fingerprint(inst)
        if fp not in seen:
            seen.add(fp)
            pool.append(inst)
    order: dict[str, list[BenchmarkInstance]] = {}
    for family in ("F7", "F8"):
        tree: dict = {}
        for inst in pool:
            if inst.family == family:
                primary, secondary = _blind_strata(inst)
                tree.setdefault(primary, {}).setdefault(secondary, []).append(inst)
        primaries = []
        for primary in sorted(tree, key=repr):
            cells = [tree[primary][k] for k in sorted(tree[primary])]
            cells = [[c[j] for j in rng.permutation(len(c))] for c in cells]
            primaries.append(_round_robin(cells, rng))
        order[family] = _round_robin(primaries, rng)
    return order


def select_blind_circuits(seed: int = 2026, per_family: int = 24) -> list[BenchmarkInstance]:
    """The 48 blind-test circuits on QPU A (24 F7 + 24 F8), listed in PREREGISTRATION.md (D2.7).

    Held-out families only, at most :data:`BLIND_MAX_QUBITS` qubits, stratified over field regime x
    width (F7) and exact/inexact phase x width (F8). They run on hardware only after the
    ``v1.0-frozen`` tag (``submit`` refuses held-out circuits before that).
    """
    order = blind_order(seed)
    return order["F7"][:per_family] + order["F8"][:per_family]


def select_blind_oracle_circuits(seed: int = 2026, per_family: int = 12) -> list[BenchmarkInstance]:
    """Blind oracle subset: the first 12 blind circuits of each family, every arm measured.

    With ``per_family=8`` it gives the QPU-B oracle subset (16 circuits); ``select_blind_circuits``
    with ``per_family=16`` gives the 32 QPU-B blind circuits. All are prefixes of :func:`blind_order`.
    """
    order = blind_order(seed)
    return order["F7"][:per_family] + order["F8"][:per_family]


# --------------------------------------------------------------------------- manifests


def _canonical(manifest: dict[str, Any]) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "review"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def content_sha256(manifest: dict[str, Any]) -> str:
    """SHA-256 of everything in the manifest except its review block."""
    return hashlib.sha256(_canonical(manifest)).hexdigest()


def build_manifest(
    instances: Sequence[BenchmarkInstance],
    arms: Sequence[Arm],
    *,
    backend_name: str,
    phase: str,
    purpose: str,
    suite: str = "pilot",
    seed: int = 2026,
    seconds_per_evaluation: float = SECONDS_PER_EVALUATION,
    allow_heldout: bool = False,
) -> dict[str, Any]:
    """Plan a QPU run. Nothing is submitted; the result is reviewed by the lead first."""
    if phase not in PHASE_CAPS_MINUTES:
        raise ValueError(f"phase must be one of {sorted(PHASE_CAPS_MINUTES)}")
    heldout = [i.circuit_id for i in instances if i.split == "heldout"]
    if heldout and not allow_heldout:
        raise PermissionError(f"held-out circuits {heldout[:3]} may only run in the frozen blind test (P3)")
    groups: dict[tuple[str, int], list[str]] = {}
    for arm in arms:
        for inst in instances:
            groups.setdefault((arm.id, count_bases(list(inst.observables))), []).append(inst.circuit_id)
    jobs = []
    for (arm_id, n_bases), ids in sorted(groups.items()):
        plan = shot_plan(Arm.from_id(arm_id), n_bases)
        jobs.append(
            {
                "job_key": f"{arm_id}|b{n_bases}",
                "arm_id": arm_id,
                "n_bases": n_bases,
                "circuit_ids": ids,
                "default_shots": plan.default_shots,
                "num_randomizations": plan.num_randomizations,
                "shots_per_randomization": plan.shots_per_randomization,
                "trex_randomizations": plan.trex_randomizations,
            }
        )
    order = derive_rng(seed, "job-order", purpose).permutation(len(jobs)).tolist()
    jobs = [jobs[i] for i in order]
    evaluations = len(instances) * len(arms)
    est_seconds = evaluations * seconds_per_evaluation
    manifest = {
        "manifest_id": f"{phase}-{purpose}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "qrace_version": __version__,
        "phase": phase,
        "purpose": purpose,
        "backend": backend_name,
        "suite": suite,
        "seed": seed,
        "circuits": [
            {"circuit_id": i.circuit_id, "family": i.family, "n_qubits": i.n_qubits, "split": i.split}
            for i in instances
        ],
        "arms": [a.id for a in arms],
        "jobs": jobs,
        "evaluations": evaluations,
        "seconds_per_evaluation": seconds_per_evaluation,
        "est_qpu_seconds": est_seconds,
        "est_minutes": round(est_seconds / 60, 2),
        "phase_cap_minutes": PHASE_CAPS_MINUTES[phase],
        "review": {"reviewed_by": None, "reviewed_utc": None, "content_sha256": None},
    }
    return manifest


# --------------------------------------------------------------------------- twin run (D2.6)


def _qpy_encode(circuit) -> tuple[str, str]:
    """Circuit -> (base64 of zlib-compressed QPY, SHA-256 of the QPY bytes)."""
    from qiskit import qpy

    buf = io.BytesIO()
    qpy.dump(circuit, buf)
    raw = buf.getvalue()
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii"), hashlib.sha256(raw).hexdigest()


def _qpy_decode(blob: str, sha256: str):
    """Inverse of :func:`_qpy_encode`; refuses a circuit whose bytes do not match its SHA-256."""
    from qiskit import qpy

    raw = zlib.decompress(base64.b64decode(blob))
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ReviewError("a stored circuit does not match its SHA-256; rebuild the manifest")
    return qpy.load(io.BytesIO(raw))[0]


def build_twin_manifest(
    backend,
    *,
    instances: Sequence[BenchmarkInstance] | None = None,
    skip_circuits: Iterable[str] | None = None,
    seed: int = 2026,
    seconds_per_evaluation: float = MEASURED_SECONDS_PER_EVALUATION,
    snapshot_id: str = "",
) -> dict[str, Any]:
    """Plan the twin run (D2.6 / H3b; D2.5 tuning; PREREGISTRATION rc2 section 5.3).

    Every circuit of :func:`select_twin_circuits` is transpiled now, with ``backend``'s current
    calibration, once per layout (L-std, L-na). From each transpiled circuit its ISA twin is made
    (:func:`qrace.probes.make_isa_probe`). The manifest stores both (QPY, with SHA-256), the twins'
    observables and exact ideal values, so the lead approves exactly what will run and submit runs
    these stored circuits without transpiling again.

    Jobs: every twin x 24 arms, plus the circuits themselves x 24 arms in the same session, except
    ``skip_circuits`` (default: the drift circuits, which drift #2 measures on the same day).
    """
    from qrace.probes import make_isa_probe

    sha = git_sha()  # before anything is written
    instances = list(instances if instances is not None else select_twin_circuits(seed))
    skip = set(skip_circuits if skip_circuits is not None else [i.circuit_id for i in select_drift_circuits(seed)])
    heldout = [i.circuit_id for i in instances if i.split == "heldout"]
    if heldout:
        raise PermissionError(f"held-out circuits {heldout[:3]} may only run in the frozen blind test (P3)")
    transpiled: dict[str, dict[str, Any]] = {}
    twins: dict[str, dict[str, Any]] = {}
    for inst in instances:
        for layout in LAYOUTS:
            key = f"{inst.circuit_id}|{layout}"
            isa = transpile_for_arm(inst.circuit, Arm.from_id(f"{layout}|S0|M0"), backend)
            probe = make_isa_probe(isa, list(inst.observables), backend, source_id=inst.circuit_id)
            blob, digest = _qpy_encode(isa)
            transpiled[key] = {"qpy": blob, "sha256": digest, "n_bases": count_bases(list(inst.observables))}
            blob, digest = _qpy_encode(probe.twin)
            twins[key] = {
                "qpy": blob,
                "sha256": digest,
                "physical_qubits": list(probe.physical_qubits),
                "labels": list(probe.compact_labels),
                "kinds": list(probe.kinds),
                "ideal": list(probe.ideal),
                "n_bases": count_bases(list(probe.compact_labels)),
            }
    groups: dict[tuple[str, int], list[dict[str, str]]] = {}
    for arm in ARMS:
        for inst in instances:
            key = f"{inst.circuit_id}|{arm.layout}"
            groups.setdefault((arm.id, twins[key]["n_bases"]), []).append(
                {"circuit_id": inst.circuit_id, "kind": "isa"}
            )
            if inst.circuit_id not in skip:
                groups.setdefault((arm.id, transpiled[key]["n_bases"]), []).append(
                    {"circuit_id": inst.circuit_id, "kind": "circuit"}
                )
    jobs = []
    for (arm_id, n_bases), items in sorted(groups.items()):
        plan = shot_plan(Arm.from_id(arm_id), n_bases)
        jobs.append(
            {
                "job_key": f"{arm_id}|b{n_bases}",
                "arm_id": arm_id,
                "n_bases": n_bases,
                "items": items,
                "default_shots": plan.default_shots,
                "num_randomizations": plan.num_randomizations,
                "shots_per_randomization": plan.shots_per_randomization,
                "trex_randomizations": plan.trex_randomizations,
            }
        )
    order = derive_rng(seed, "job-order", "twins").permutation(len(jobs)).tolist()
    jobs = [jobs[i] for i in order]
    evaluations = sum(len(j["items"]) for j in jobs)
    est_seconds = evaluations * seconds_per_evaluation
    return {
        "manifest_id": f"P2-twins-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}",
        "kind": "twins",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": sha,
        "qrace_version": __version__,
        "phase": "P2",
        "purpose": "twins",
        "backend": backend.name,
        "transpiled_with_snapshot": snapshot_id,
        "suite": "twins",
        "seed": seed,
        "circuits": [
            {"circuit_id": i.circuit_id, "family": i.family, "n_qubits": i.n_qubits, "split": i.split}
            for i in instances
        ],
        "circuits_rerun": [i.circuit_id for i in instances if i.circuit_id not in skip],
        "circuits_skipped": sorted(skip & {i.circuit_id for i in instances}),
        "arms": [a.id for a in ARMS],
        "transpiled": transpiled,
        "twins": twins,
        "jobs": jobs,
        "evaluations": evaluations,
        "seconds_per_evaluation": seconds_per_evaluation,
        "est_qpu_seconds": est_seconds,
        "est_minutes": round(est_seconds / 60, 2),
        "phase_cap_minutes": PHASE_CAPS_MINUTES["P2"],
        "review": {"reviewed_by": None, "reviewed_utc": None, "content_sha256": None},
    }


def twin_circuits(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Decode the stored circuits of a twin manifest (checking every SHA-256).

    Returns ``{"circuit_id|layout": {"circuit": transpiled, "twin": ISA twin, "twin_meta": {...}}}``.
    """
    out = {}
    for key, t in manifest["transpiled"].items():
        w = manifest["twins"][key]
        out[key] = {
            "circuit": _qpy_decode(t["qpy"], t["sha256"]),
            "twin": _qpy_decode(w["qpy"], w["sha256"]),
            "twin_meta": w,
        }
    return out


def _twin_pubs(manifest, job, circuits, instances, backend, chip: bool):
    """(circuit, observables, metadata) of every item of one twin-manifest job.

    ``chip=True``: observables on the whole chip (hardware); ``False``: compacted for a fake backend.
    """
    from qiskit.quantum_info import SparsePauliOp

    arm = Arm.from_id(job["arm_id"])
    out = []
    for item in job["items"]:
        cid, kind = item["circuit_id"], item["kind"]
        inst = instances[cid]
        stored = circuits[f"{cid}|{arm.layout}"]
        isa = stored["circuit"]
        feats = _pub_features(isa, inst, arm, backend, job["n_bases"])
        meta = {"circuit_id": cid, "kind": kind, "features": feats}
        if kind == "circuit":
            labels = list(inst.observables)
            if chip:
                circ, obs = isa, [SparsePauliOp(lab).apply_layout(isa.layout) for lab in labels]
            else:
                circ, obs, _ = compact(isa, labels, backend)
        else:
            w = stored["twin_meta"]
            meta.update({"observables": w["labels"], "ideal": w["ideal"]})
            if chip:
                circ = stored["twin"]
                obs = [
                    SparsePauliOp(lab).apply_layout(list(w["physical_qubits"]), num_qubits=backend.num_qubits)
                    for lab in w["labels"]
                ]
            else:
                circ, _, _ = compact(stored["twin"], [], backend)
                obs = [SparsePauliOp(lab) for lab in w["labels"]]
        out.append((circ, obs, meta))
    return out


def _twin_instances(manifest: dict[str, Any]) -> dict[str, BenchmarkInstance]:
    wanted = {c["circuit_id"] for c in manifest["circuits"]}
    found = {i.circuit_id: i for i in select_twin_circuits(manifest.get("seed", 2026)) if i.circuit_id in wanted}
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"not twin-run circuits: {sorted(missing)[:3]}")
    return found


def _save_job_qpy(run_dir: Path, index: int, circuits: Sequence[Any]) -> dict[str, str]:
    """Store the exact circuits of one submitted job (QPY) and return its file name and SHA-256."""
    from qiskit import qpy

    qdir = run_dir / "qpy"
    qdir.mkdir(parents=True, exist_ok=True)
    path = qdir / f"job{index:03d}.qpy"
    with path.open("wb") as fh:
        qpy.dump(list(circuits), fh)
    return {"qpy_file": f"qpy/{path.name}", "qpy_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def save_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    return p


def load_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def approve(path: str | Path, reviewer: str) -> dict[str, Any]:
    """Record the lead's approval of the manifest at ``path`` (run by the reviewer)."""
    if not reviewer.strip():
        raise ValueError("reviewer name is required")
    manifest = load_manifest(path)
    manifest["review"] = {
        "reviewed_by": reviewer.strip(),
        "reviewed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "content_sha256": content_sha256(manifest),
    }
    save_manifest(manifest, path)
    return manifest


def verify_approval(manifest: dict[str, Any]) -> None:
    """Raise :class:`ReviewError` unless the manifest is approved and unchanged since."""
    review = manifest.get("review") or {}
    if not review.get("reviewed_by") or not review.get("content_sha256"):
        raise ReviewError("manifest not approved: the lead must run `qrace-qpu approve` after reviewing it")
    if review["content_sha256"] != content_sha256(manifest):
        raise ReviewError("manifest changed after approval: review and approve it again")


# --------------------------------------------------------------------------- budget and log


def minutes_used(log_path: str | Path = QPU_DIR / "QPU_LOG.csv") -> float:
    """QPU minutes used so far according to the QPU log (measured usage where known)."""
    p = Path(log_path)
    if not p.exists():
        return 0.0
    total = 0.0
    with p.open(newline="") as fh:
        for row in csv.DictReader(fh):
            used = row.get("usage_seconds") or row.get("est_seconds") or "0"
            total += float(used)
    return total / 60


def check_budget(manifest: dict[str, Any], log_path: str | Path = QPU_DIR / "QPU_LOG.csv", phase_used: float = 0.0):
    """Raise :class:`BudgetError` if the manifest exceeds its phase cap or the allocation."""
    if manifest["est_minutes"] + phase_used > manifest["phase_cap_minutes"] + 1e-9:
        raise BudgetError(
            f"{manifest['est_minutes']} min + {phase_used:.2f} min already used in {manifest['phase']} exceeds "
            f"the phase cap of {manifest['phase_cap_minutes']} min"
        )
    if minutes_used(log_path) + manifest["est_minutes"] > ALLOCATION_MINUTES:
        raise BudgetError("the manifest would exceed the 120-minute allocation")


def _append_log(entry: dict[str, Any], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = not log_path.exists()
    with log_path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: entry.get(k, "") for k in LOG_FIELDS})


# --------------------------------------------------------------------------- calibration snapshot


def calibration_snapshot(backend) -> dict[str, Any]:
    """Every number the features use, from the backend's current calibration."""
    target = backend.target
    snap: dict[str, Any] = {
        "backend": backend.name,
        "taken_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "dt": target.dt,
        "qubits": [],
        "gates": {},
    }
    try:
        props = backend.properties()
        if props is not None and getattr(props, "last_update_date", None) is not None:
            snap["last_update_date"] = props.last_update_date.isoformat()
    except Exception:  # noqa: BLE001 - fake or V2-only backends may not expose properties()
        pass
    for q, qp in enumerate(target.qubit_properties or []):
        snap["qubits"].append({"qubit": q, "t1": getattr(qp, "t1", None), "t2": getattr(qp, "t2", None)})
    for name in target.operation_names:
        if name in ("delay", "for_loop", "if_else", "switch_case", "while_loop"):
            continue
        entries = {}
        for qargs, p in (target[name] or {}).items():
            if qargs is None or p is None:
                continue
            entries[",".join(map(str, qargs))] = {"error": p.error, "duration": p.duration}
        snap["gates"][name] = entries
    return snap


def _save_snapshot(snapshot: dict[str, Any], directory: Path) -> str:
    raw = json.dumps(snapshot, sort_keys=True).encode()
    snap_id = (
        f"{snapshot['backend']}-{snapshot['taken_utc'].replace(':', '').replace('-', '')}-"
        f"{hashlib.sha256(raw).hexdigest()[:8]}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{snap_id}.json").write_text(json.dumps(snapshot, indent=1))
    return snap_id


# --------------------------------------------------------------------------- execution


def _instances(manifest: dict[str, Any]) -> dict[str, BenchmarkInstance]:
    wanted = {c["circuit_id"] for c in manifest["circuits"]}
    found = {i.circuit_id: i for i in build_suite(manifest["suite"]) if i.circuit_id in wanted}
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"circuits not in suite {manifest['suite']!r}: {sorted(missing)[:3]}")
    return found


def _check_shot_plan(job: dict[str, Any]) -> None:
    plan = shot_plan(Arm.from_id(job["arm_id"]), job["n_bases"])
    if plan.default_shots != job["default_shots"] or plan.num_randomizations != job["num_randomizations"]:
        raise ReviewError(f"shot plan of {job['job_key']} differs from the code; rebuild the manifest")


def _transpile_cache(instances, backend):
    cache: dict[tuple[str, str], Any] = {}

    def get(cid: str, arm: Arm):
        key = (cid, arm.layout)
        if key not in cache:
            cache[key] = transpile_for_arm(instances[cid].circuit, arm, backend)
        return cache[key]

    return get


def _pub_features(isa, inst, arm, backend, n_bases):
    labels, target = list(inst.observables), backend.target
    return {
        **arm_features(arm, n_bases),
        **layout_features(inst.circuit, isa, labels, target),
        **physics_features(isa, target, labels, arm),
    }


def dry_run(manifest: dict[str, Any], backend=None, max_jobs: int | None = None) -> list[dict[str, Any]]:
    """Run the manifest's jobs on a fake backend through the same code path (no QPU time).

    Each circuit is compacted onto its active qubits so that a 156-qubit fake backend can be
    simulated. Returns QRD-like rows (``regime = "A"``) so the analysis scripts can be checked.
    """
    from qiskit_ibm_runtime import Estimator
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    from qrace.pipeline import make_row

    if manifest.get("kind") == "twins":
        from qiskit_ibm_runtime.fake_provider import FakeKingston

        return _dry_run_twins(manifest, backend if backend is not None else FakeKingston(), max_jobs)
    backend = backend if backend is not None else FakeMarrakesh()
    instances = _instances(manifest)
    get_isa = _transpile_cache(instances, backend)
    rows = []
    for job in manifest["jobs"][: max_jobs or None]:
        _check_shot_plan(job)
        arm = Arm.from_id(job["arm_id"])
        for cid in job["circuit_ids"]:
            inst = instances[cid]
            isa = get_isa(cid, arm)
            small, obs, sub = compact(isa, list(inst.observables), backend)
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = configure(Estimator(mode=sub), arm, n_bases=job["n_bases"], seed_simulator=1)
                data = est.run([(small, obs)]).result()[0].data
            rows.append(
                make_row(
                    inst=inst,
                    arm=arm,
                    estimate=np.atleast_1d(data.evs),
                    std_err=np.atleast_1d(data.stds),
                    regime="A",
                    backend_name=backend.name,
                    sim_method="statevector",
                    calib_snapshot_id=f"{backend.name}:dry-run",
                    run_id=f"dry-{manifest['manifest_id']}",
                    sha=git_sha(),
                    seed=1,
                    n_bases=job["n_bases"],
                    features=_pub_features(isa, inst, arm, backend, job["n_bases"]),
                    wall_seconds=time.perf_counter() - t0,
                )
            )
    return rows


def _twin_row(row: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Relabel a QRD row built for the source circuit as its ISA-twin row."""
    if meta.get("kind") == "isa":
        row["twin_of"] = row["circuit_id"]
        row["circuit_id"] = f"{row['circuit_id']}__isa"
        row["twin_kind"] = "isa"
    return row


def _dry_run_twins(manifest: dict[str, Any], backend, max_jobs: int | None) -> list[dict[str, Any]]:
    """Dry run of a twin manifest: its stored circuits, compacted, on a fake backend."""
    from qiskit_ibm_runtime import Estimator

    from qrace.pipeline import make_row

    instances = _twin_instances(manifest)
    circuits = twin_circuits(manifest)
    rows = []
    for job in manifest["jobs"][: max_jobs or None]:
        _check_shot_plan(job)
        arm = Arm.from_id(job["arm_id"])
        for circ, obs, meta in _twin_pubs(manifest, job, circuits, instances, backend, chip=False):
            from qrace.run import SubsetBackend, active_qubits

            stored = circuits[f"{meta['circuit_id']}|{arm.layout}"]
            src = stored["twin"] if meta["kind"] == "isa" else stored["circuit"]
            sub = SubsetBackend(backend, active_qubits(src))
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = configure(Estimator(mode=sub), arm, n_bases=job["n_bases"], seed_simulator=1)
                data = est.run([(circ, obs)]).result()[0].data
            row = make_row(
                inst=instances[meta["circuit_id"]],
                arm=arm,
                estimate=np.atleast_1d(data.evs),
                std_err=np.atleast_1d(data.stds),
                regime="A",
                backend_name=backend.name,
                sim_method="statevector",
                calib_snapshot_id=f"{backend.name}:dry-run",
                run_id=f"dry-{manifest['manifest_id']}",
                sha=git_sha(),
                seed=1,
                n_bases=job["n_bases"],
                features=meta["features"],
                wall_seconds=time.perf_counter() - t0,
                twin_kind="none",
                observables=meta.get("observables"),
                ideal=meta.get("ideal"),
            )
            rows.append(_twin_row(row, meta))
    return rows


def submit(
    manifest_path: str | Path,
    backend,
    *,
    confirm: bool = False,
    qpu_dir: str | Path = QPU_DIR,
    phase_used_minutes: float | None = None,
) -> dict[str, Any]:
    """Submit an approved manifest to a real IBM backend (one Estimator job per manifest job).

    Args:
        manifest_path: the approved manifest.
        backend: an ``IBMBackend`` from ``QiskitRuntimeService().backend(name, use_fractional_gates=False)``.
        confirm: must be ``True`` (the CLI flag ``--confirm``); a last guard against accidents.
        qpu_dir: where submissions, snapshots and the QPU log are written.
        phase_used_minutes: minutes already used in this phase (default: read from the log).
    """
    from qiskit_ibm_runtime import Estimator

    manifest = load_manifest(manifest_path)
    verify_approval(manifest)
    if not confirm:
        raise ReviewError("submission needs confirm=True (CLI: --confirm)")
    if backend.name != manifest["backend"]:
        raise ReviewError(f"manifest is for {manifest['backend']}, not {backend.name}")
    if any(c["split"] == "heldout" for c in manifest["circuits"]):
        from qrace.data import assert_frozen

        assert_frozen()
    qdir = Path(qpu_dir)
    log_path = qdir / "QPU_LOG.csv"
    used_in_phase = (
        phase_used_minutes if phase_used_minutes is not None else _phase_minutes(log_path, manifest["phase"])
    )
    check_budget(manifest, log_path, used_in_phase)
    for op in backend.target.operation_names:
        if op in ("rzz", "rx") or op.startswith("rzz"):
            raise ReviewError("fractional gates are enabled; use service.backend(name, use_fractional_gates=False)")

    twins = manifest.get("kind") == "twins"
    if twins:  # decode and hash-check every stored circuit before anything is sent
        instances = _twin_instances(manifest)
        circuits = twin_circuits(manifest)
    else:
        instances = _instances(manifest)
        get_isa = _transpile_cache(instances, backend)
    snap_id = _save_snapshot(calibration_snapshot(backend), qdir / "snapshots")
    run_dir = qdir / "runs" / manifest["manifest_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    submitted = []
    for index, job in enumerate(manifest["jobs"]):
        _check_shot_plan(job)
        arm = Arm.from_id(job["arm_id"])
        pubs, pub_meta = [], []
        if twins:
            for circ, obs, meta in _twin_pubs(manifest, job, circuits, instances, backend, chip=True):
                pubs.append((circ, obs))
                pub_meta.append(meta)
        else:
            from qiskit.quantum_info import SparsePauliOp

            for cid in job["circuit_ids"]:
                inst = instances[cid]
                isa = get_isa(cid, arm)
                obs = [SparsePauliOp(lab).apply_layout(isa.layout) for lab in inst.observables]
                pubs.append((isa, obs))
                pub_meta.append({"circuit_id": cid, "features": _pub_features(isa, inst, arm, backend, job["n_bases"])})
        stored = _save_job_qpy(run_dir, index, [c for c, _ in pubs])
        est = configure(Estimator(mode=backend), arm, n_bases=job["n_bases"])
        try:
            est.options.environment.job_tags = ["qrace", manifest["manifest_id"], job["job_key"]]
        except Exception:  # noqa: BLE001 - tags are optional
            pass
        rjob = est.run(pubs)
        record = {
            "job_key": job["job_key"],
            "job_id": rjob.job_id(),
            "arm_id": job["arm_id"],
            "n_bases": job["n_bases"],
            "pubs": pub_meta,
            **stored,
            "submitted_utc": datetime.now(UTC).isoformat(),
        }
        submitted.append(record)
        (run_dir / "submission.json").write_text(
            json.dumps(
                {
                    "manifest_id": manifest["manifest_id"],
                    "phase": manifest["phase"],
                    "backend": backend.name,
                    "calib_snapshot_id": snap_id,
                    "jobs": submitted,
                },
                indent=1,
            )
        )
        print(f"submitted {job['job_key']}: {record['job_id']}", flush=True)
    return {"run_dir": str(run_dir), "jobs": len(submitted), "calib_snapshot_id": snap_id}


def _phase_minutes(log_path: Path, phase: str) -> float:
    if not log_path.exists():
        return 0.0
    with log_path.open(newline="") as fh:
        return (
            sum(
                float(r.get("usage_seconds") or r.get("est_seconds") or 0)
                for r in csv.DictReader(fh)
                if r.get("phase") == phase
            )
            / 60
        )


def _usage_seconds(job) -> float:
    for getter in (
        lambda j: j.usage(),
        lambda j: j.metrics()["usage"]["quantum_seconds"],
        lambda j: j.metrics()["usage"]["seconds"],
    ):
        try:
            value = getter(job)
            if value is not None:
                return float(value)
        except Exception:  # noqa: BLE001
            continue
    return float("nan")


def collect(run_dir: str | Path, service, out_dir: str | Path = "qpu/results", qpu_dir: str | Path = QPU_DIR):
    """Fetch finished jobs of a submitted run and write QRD rows (``regime = "hw"``).

    QPU seconds of a job are apportioned to its circuits by their share of the job's main shots.
    Appends every job to the QPU log. Returns the paths written.
    """
    from qrace.data import write_rows
    from qrace.pipeline import make_row

    run_dir = Path(run_dir)
    sub = json.loads((run_dir / "submission.json").read_text())
    manifest = {"suite": "pilot", "circuits": []}
    mpath = next(Path(qpu_dir).glob(f"manifests/**/{sub['manifest_id']}*.json"), None)
    if mpath is not None:
        manifest = load_manifest(mpath)
    if manifest.get("kind") == "twins":
        instances = _twin_instances(manifest)
    else:
        instances = {i.circuit_id: i for i in build_suite(manifest.get("suite", "pilot"))}
    log_path = Path(qpu_dir) / "QPU_LOG.csv"
    # Read the code version once, before anything is written: collect appends to QPU_LOG.csv (a
    # tracked file), which would otherwise mark every row after the first job "+dirty".
    sha = git_sha()
    rows = []
    for rec in sub["jobs"]:
        job = service.job(rec["job_id"])
        result = job.result()
        usage = _usage_seconds(job)
        arm = Arm.from_id(rec["arm_id"])
        plan = shot_plan(arm, rec["n_bases"])
        n_pubs = len(rec["pubs"])
        calib_share = (TREX_CALIBRATION_RANDOMIZATIONS * SHOTS_PER_RANDOMIZATION // n_pubs) if arm.uses_trex else 0
        main_shots = plan.total_shots - (
            TREX_CALIBRATION_RANDOMIZATIONS * SHOTS_PER_RANDOMIZATION if arm.uses_trex else 0
        )
        for meta, pub_result in zip(rec["pubs"], result, strict=True):
            inst = instances[meta["circuit_id"]]
            rows.append(
                _twin_row(
                    make_row(
                        inst=inst,
                        arm=arm,
                        estimate=np.atleast_1d(pub_result.data.evs),
                        std_err=np.atleast_1d(pub_result.data.stds),
                        regime="hw",
                        backend_name=sub["backend"],
                        sim_method="hardware",
                        calib_snapshot_id=sub["calib_snapshot_id"],
                        run_id=sub["manifest_id"],
                        sha=sha,
                        seed=0,
                        n_bases=rec["n_bases"],
                        features=meta["features"],
                        wall_seconds=float("nan"),
                        job_id=rec["job_id"],
                        qpu_seconds=usage / n_pubs if math.isfinite(usage) else float("nan"),
                        shots_total=main_shots + calib_share,
                        observables=meta.get("observables"),
                        ideal=meta.get("ideal"),
                    ),
                    meta,
                )
            )
        used_before = minutes_used(log_path)
        _append_log(
            {
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "manifest_id": sub["manifest_id"],
                "phase": sub["phase"],
                "job_key": rec["job_key"],
                "job_id": rec["job_id"],
                "arm_id": rec["arm_id"],
                "circuits": n_pubs,
                "est_seconds": n_pubs * SECONDS_PER_EVALUATION,
                "usage_seconds": usage if math.isfinite(usage) else "",
                "minutes_used_total": round(used_before + (usage if math.isfinite(usage) else 0) / 60, 3),
                "minutes_left": round(
                    ALLOCATION_MINUTES - used_before - (usage if math.isfinite(usage) else 0) / 60, 3
                ),
            },
            log_path,
        )
    return write_rows(rows, out_dir, sub["manifest_id"])


# --------------------------------------------------------------------------- CLI


def _cmd_plan(args) -> int:
    pilot = select_pilot_circuits(args.seed)
    oracle = select_oracle_circuits(args.seed, exclude=[i.circuit_id for i in pilot])
    out = Path(args.out)
    spe = args.seconds_per_eval
    m1 = build_manifest(
        pilot,
        PILOT_ARMS,
        backend_name=args.backend,
        phase="P1",
        purpose="pilot",
        seed=args.seed,
        seconds_per_evaluation=spe,
    )
    m2 = build_manifest(
        oracle,
        ARMS,
        backend_name=args.backend,
        phase="P1",
        purpose="oracle1",
        seed=args.seed,
        seconds_per_evaluation=spe,
    )
    for m in (m1, m2):
        path = save_manifest(m, out / f"{m['manifest_id']}.json")
        print(
            f"{path}: {len(m['circuits'])} circuits x {len(m['arms'])} arms = {m['evaluations']} evaluations, "
            f"{len(m['jobs'])} jobs, est. {m['est_minutes']} min (cap {m['phase_cap_minutes']} min for P1)"
        )
    total = m1["est_minutes"] + m2["est_minutes"]
    print(
        f"P1 total: {total:.1f} min. Submit the pilot first; rebuild the oracle manifest with the measured "
        "seconds per evaluation (--seconds-per-eval) before it is approved."
    )
    return 0


def _print_plan(path: Path, m: dict[str, Any]) -> None:
    print(
        f"{path}: {len(m['circuits'])} circuits x {len(m['arms'])} arms = {m['evaluations']} evaluations, "
        f"{len(m['jobs'])} jobs, est. {m['est_minutes']} min"
    )


def _check_p2_plan(total: float, log_path: Path) -> None:
    used = _phase_minutes(log_path, "P2")
    cap = PHASE_CAPS_MINUTES["P2"]
    print(f"P2: {used:.2f} min used + {total:.2f} min planned = {used + total:.2f} of {cap} min (cap)")
    if used + total > cap:
        print(
            "WARNING: over the P2 cap. Submission will be refused until the lead approves a higher cap "
            "(PHASE_CAPS_MINUTES['P2'] in qpu.py)."
        )


def _cmd_plan_p2(args) -> int:
    oracle2 = select_oracle2_circuits(args.seed)
    b4 = select_b4_circuits(args.seed, exclude=[i.circuit_id for i in oracle2])
    out = Path(args.out)
    total = 0.0
    for insts, purpose in ((oracle2, "oracle2"), (b4, "b4")):
        m = build_manifest(
            insts,
            ARMS,
            backend_name=args.backend,
            phase="P2",
            purpose=purpose,
            suite="full",
            seed=args.seed,
            seconds_per_evaluation=args.seconds_per_eval,
        )
        _print_plan(save_manifest(m, out / f"{m['manifest_id']}.json"), m)
        total += m["est_minutes"]
    _check_p2_plan(total, Path(args.qpu_dir) / "QPU_LOG.csv")
    print("Next: dry-run each manifest, then the lead reviews and approves it before submission.")
    return 0


def _cmd_plan_oracle1k(args) -> int:
    m = build_manifest(
        select_oracle1k_circuits(args.seed),
        ARMS,
        backend_name=args.backend,
        phase="P2",
        purpose="oracle1k",
        suite="pilot",
        seed=args.seed,
        seconds_per_evaluation=args.seconds_per_eval,
    )
    _print_plan(save_manifest(m, Path(args.out) / f"{m['manifest_id']}.json"), m)
    _check_p2_plan(m["est_minutes"], Path(args.qpu_dir) / "QPU_LOG.csv")
    print("Next: dry-run the manifest, then the lead reviews and approves it before submission.")
    return 0


def _cmd_plan_drift(args) -> int:
    m = build_manifest(
        select_drift_circuits(args.seed),
        ARMS,
        backend_name=args.backend,
        phase="P2",
        purpose="drift",
        suite="pilot",
        seed=args.seed,
        seconds_per_evaluation=args.seconds_per_eval,
    )
    _print_plan(save_manifest(m, Path(args.out) / f"{m['manifest_id']}.json"), m)
    _check_p2_plan(m["est_minutes"], Path(args.qpu_dir) / "QPU_LOG.csv")
    print("Run one drift manifest on each of two days other than the oracle day (build a new one each day).")
    return 0


def _cmd_plan_twins(args) -> int:
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService()  # uses the account saved on this machine; never pass a token here
    backend = service.backend(args.backend, use_fractional_gates=False)
    sha = git_sha()
    snap_id = _save_snapshot(calibration_snapshot(backend), Path(args.qpu_dir) / "snapshots")
    print(f"transpiling 12 circuits x 2 layouts with {backend.name}'s calibration ({snap_id}) ...", flush=True)
    m = build_twin_manifest(backend, seed=args.seed, seconds_per_evaluation=args.seconds_per_eval, snapshot_id=snap_id)
    m["git_sha"] = sha
    path = save_manifest(m, Path(args.out) / f"{m['manifest_id']}.json")
    print(f"{path}: {m['evaluations']} evaluations, {len(m['jobs'])} jobs, est. {m['est_minutes']} min")
    print(
        f"  twins: {sum(1 for j in m['jobs'] for i in j['items'] if i['kind'] == 'isa')} evaluations; "
        f"circuits re-run: {len(m['circuits_rerun'])} x 24; skipped (drift #2): {', '.join(m['circuits_skipped'])}"
    )
    _check_p2_plan(m["est_minutes"], Path(args.qpu_dir) / "QPU_LOG.csv")
    print("Next: dry-run the manifest, then the lead reviews and approves it. Submit on the drift #2 day.")
    return 0


def _cmd_approve(args) -> int:
    m = approve(args.manifest, args.reviewer)
    print(f"approved by {m['review']['reviewed_by']} ({m['review']['content_sha256'][:12]}...)")
    return 0


def _cmd_dry_run(args) -> int:
    from qrace.data import write_rows

    manifest = load_manifest(args.manifest)
    rows = dry_run(manifest, max_jobs=args.max_jobs or None)
    if args.out:
        print(write_rows(rows, args.out, f"dry-{manifest['manifest_id']}"))
    print(f"dry run OK: {len(rows)} evaluations on a fake backend")
    return 0


def _cmd_submit(args) -> int:
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService()  # uses the account saved on this machine; never pass a token here
    backend = service.backend(args.backend, use_fractional_gates=False)
    print(json.dumps(submit(args.manifest, backend, confirm=args.confirm), indent=2))
    return 0


def _cmd_collect(args) -> int:
    from qiskit_ibm_runtime import QiskitRuntimeService

    print(collect(args.run_dir, QiskitRuntimeService(), out_dir=args.out))
    return 0


def _cmd_status(args) -> int:
    used = minutes_used(Path(args.qpu_dir) / "QPU_LOG.csv")
    print(f"QPU minutes used: {used:.2f} of {ALLOCATION_MINUTES:.0f}; left: {ALLOCATION_MINUTES - used:.2f}")
    for phase, cap in PHASE_CAPS_MINUTES.items():
        print(f"  {phase}: {_phase_minutes(Path(args.qpu_dir) / 'QPU_LOG.csv', phase):.2f} of {cap} min")
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="qrace-qpu", description="Plan, review, dry-run, submit and collect QPU runs.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("plan", help="write the Phase-1 manifests (pilot and first oracle batch)")
    sp.add_argument("--backend", required=True, help="e.g. ibm_marrakesh (the QPU in Arpitha's allocation)")
    sp.add_argument("--out", default=str(QPU_DIR / "manifests" / "P1"))
    sp.add_argument("--seed", type=int, default=2026)
    sp.add_argument(
        "--seconds-per-eval",
        type=float,
        default=SECONDS_PER_EVALUATION,
        help="QPU seconds per evaluation (1.5 until the pilot has measured it)",
    )
    sp.set_defaults(func=_cmd_plan)
    for name, func, text in (
        ("plan-p2", _cmd_plan_p2, "write the Phase-2 manifests: oracle batch 2 (32 circuits) and B4 (6 circuits)"),
        ("plan-oracle1k", _cmd_plan_oracle1k, "write the batch-1 re-run on QPU A (16 circuits x 24 arms)"),
        ("plan-drift", _cmd_plan_drift, "write one drift-repeat manifest (3 batch-1 circuits x 24 arms)"),
    ):
        sp = sub.add_parser(name, help=text)
        sp.add_argument("--backend", required=True, help="e.g. ibm_marrakesh")
        sp.add_argument("--out", default=str(QPU_DIR / "manifests" / "P2"))
        sp.add_argument("--qpu-dir", default=str(QPU_DIR))
        sp.add_argument("--seed", type=int, default=2026)
        sp.add_argument(
            "--seconds-per-eval",
            type=float,
            default=MEASURED_SECONDS_PER_EVALUATION,
            help="QPU seconds per evaluation (default: 2.52, measured by the P1 pilot)",
        )
        sp.set_defaults(func=func)
    sp = sub.add_parser("plan-twins", help="write the twin-run manifest (transpiles now, stores the circuits)")
    sp.add_argument("--backend", required=True, help="e.g. ibm_kingston")
    sp.add_argument("--out", default=str(QPU_DIR / "manifests" / "P2"))
    sp.add_argument("--qpu-dir", default=str(QPU_DIR))
    sp.add_argument("--seed", type=int, default=2026)
    sp.add_argument("--seconds-per-eval", type=float, default=MEASURED_SECONDS_PER_EVALUATION)
    sp.set_defaults(func=_cmd_plan_twins)
    sp = sub.add_parser("approve", help="lead only: record approval after reviewing the manifest")
    sp.add_argument("manifest")
    sp.add_argument("--reviewer", required=True)
    sp.set_defaults(func=_cmd_approve)
    sp = sub.add_parser("dry-run", help="run the manifest on a fake backend (no QPU time)")
    sp.add_argument("manifest")
    sp.add_argument("--max-jobs", type=int, default=0)
    sp.add_argument("--out", default="")
    sp.set_defaults(func=_cmd_dry_run)
    sp = sub.add_parser("submit", help="submit an approved manifest (uses QPU time)")
    sp.add_argument("manifest")
    sp.add_argument("--backend", required=True)
    sp.add_argument("--confirm", action="store_true")
    sp.set_defaults(func=_cmd_submit)
    sp = sub.add_parser("collect", help="fetch results of a submitted run and write QRD rows")
    sp.add_argument("run_dir")
    sp.add_argument("--out", default="qpu/results")
    sp.set_defaults(func=_cmd_collect)
    sp = sub.add_parser("status", help="QPU minutes used and left")
    sp.add_argument("--qpu-dir", default=str(QPU_DIR))
    sp.set_defaults(func=_cmd_status)
    args = p.parse_args(list(argv) if argv is not None else None)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
