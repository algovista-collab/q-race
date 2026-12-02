"""Simulation dataset pipeline: benchmark x noise variant x 24 arms -> QRD rows (D1.5).

One *task* is one (circuit, noise variant) pair and produces up to 24 rows, one per arm.
Each layout is transpiled once (on the regime's calibration, so L-na sees it), features
are extracted once per layout, and the 12 arms of that layout reuse both.

Typical use (laptop)::

    qrace-data plan --suite pilot --variants all
    qrace-data run  --suite pilot --variants all --shard 0 --num-shards 200 --out data/qrd_pilot
    qrace-data validate data/qrd_pilot
    qrace-data summary  data/qrd_pilot

On the institute HPC the same ``run`` command is started by ``slurm/qrd_pilot.sbatch``
as a job array (one shard per array task, one core each).
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from qrace import __version__
from qrace.arms import ARMS, LAYOUTS, Arm, configure, shot_plan
from qrace.bench import BenchmarkInstance, build_suite, derive_seed
from qrace.data import SCHEMA_VERSION, git_sha, make_target, write_rows
from qrace.features import arm_features, layout_features, physics_features
from qrace.noise import (
    MAX_STATEVECTOR_QUBITS,
    REGIMES,
    SimulationTooLarge,
    noise_variants,
    regime_backend,
    regime_simulator,
    variant_name,
)
from qrace.run import compact, count_bases, transpile_for_arm

__all__ = ["Task", "evaluate_task", "main", "make_row", "plan_tasks"]

DEFAULT_BACKEND = "FakeMarrakesh"
CALIBRATION_SEED = 2026  # seed of hot spots, drift and idle-drift signs (one fixed set of regimes)


@dataclass(frozen=True)
class Task:
    """One (circuit, noise variant) pair; produces one row per arm."""

    circuit_index: int
    circuit_id: str
    regime: str
    drift: bool

    @property
    def variant(self) -> str:
        return variant_name(self.regime, self.drift)


def make_row(
    *,
    inst: BenchmarkInstance,
    arm: Arm,
    estimate: Sequence[float],
    std_err: Sequence[float],
    regime: str,
    backend_name: str,
    sim_method: str,
    calib_snapshot_id: str,
    run_id: str,
    sha: str,
    seed: int,
    n_bases: int,
    features: dict[str, float],
    wall_seconds: float,
    job_id: str = "",
    qpu_seconds: float = float("nan"),
    shots_total: int | None = None,
    twin_kind: str = "none",
    observables: Sequence[str] | None = None,
    ideal: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build one QRD row (Project Guide §13.3). Shared by simulation and hardware."""
    obs = list(observables if observables is not None else inst.observables)
    ide = [float(v) for v in (ideal if ideal is not None else inst.ideal)]
    est = [float(v) for v in estimate]
    mse, y = make_target(est, ide)
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "git_sha": sha,
        "qrace_version": __version__,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": int(seed),
        "circuit_id": inst.circuit_id,
        "family": inst.family,
        "variant": inst.variant,
        "split": inst.split,
        "n_qubits": int(inst.n_qubits),
        "twin_of": inst.twin_of or "",
        "twin_kind": twin_kind,
        "arm_id": arm.id,
        "layout": arm.layout,
        "suppression": arm.supp,
        "mitigation": arm.mitig,
        "backend": backend_name,
        "regime": regime,
        "sim_method": sim_method,
        "calib_snapshot_id": calib_snapshot_id,
        "job_id": job_id,
        "shots_total": int(shots_total if shots_total is not None else shot_plan(arm, n_bases).total_shots),
        "qpu_seconds": float(qpu_seconds),
        "wall_seconds": float(wall_seconds),
        "observables": obs,
        "ideal": ide,
        "estimate": est,
        "std_err": [float(v) for v in std_err],
        "mse": mse,
        "y": y,
        "n_nonfinite": int(np.sum(~np.isfinite(np.asarray(est, dtype=float)))),
    }
    row.update(features)
    return row


def _base_backend(name: str):
    from qiskit_ibm_runtime import fake_provider

    return getattr(fake_provider, name)()


def evaluate_task(
    inst: BenchmarkInstance,
    regime: str,
    drift: bool,
    *,
    base_backend=None,
    arms: Sequence[Arm] = ARMS,
    run_id: str = "",
    sha: str = "",
    threads: int = 0,
    max_active_qubits: int = MAX_STATEVECTOR_QUBITS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Simulate ``inst`` under one noise variant for every arm.

    Returns:
        ``(rows, skipped)``: QRD rows, and one record per layout that could not be
        simulated (too many active qubits after transpilation).
    """
    from qiskit_ibm_runtime import Estimator

    base = base_backend if base_backend is not None else _base_backend(DEFAULT_BACKEND)
    backend = regime_backend(base, regime, drift=drift, seed=CALIBRATION_SEED)
    variant = variant_name(regime, drift)
    calib_id = f"{base.name}:{variant}:seed{CALIBRATION_SEED}"
    labels = list(inst.observables)
    n_bases = count_bases(labels)
    rows, skipped = [], []
    for layout in LAYOUTS:
        layout_arms = [a for a in arms if a.layout == layout]
        if not layout_arms:
            continue
        isa = transpile_for_arm(inst.circuit, layout_arms[0], backend)
        small, obs, sub = compact(isa, labels, backend)
        if sub.num_qubits > max_active_qubits:
            skipped.append(
                {
                    "circuit_id": inst.circuit_id,
                    "variant": variant,
                    "layout": layout,
                    "active_qubits": sub.num_qubits,
                    "reason": "too many active qubits",
                }
            )
            continue
        feats = layout_features(inst.circuit, isa, labels, backend.target)
        try:
            sim = regime_simulator(sub, regime, seed=CALIBRATION_SEED, threads=threads)
        except SimulationTooLarge as exc:  # pragma: no cover - guarded above
            skipped.append({"circuit_id": inst.circuit_id, "variant": variant, "layout": layout, "reason": str(exc)})
            continue
        for arm in layout_arms:
            seed = derive_seed("qrd", inst.circuit_id, variant, arm.id) % (2**31 - 1)
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = configure(Estimator(mode=sim), arm, n_bases=n_bases, seed_simulator=seed)
                data = est.run([(small, obs)]).result()[0].data
            f = {**arm_features(arm, n_bases), **feats, **physics_features(isa, backend.target, labels, arm)}
            rows.append(
                make_row(
                    inst=inst,
                    arm=arm,
                    estimate=np.atleast_1d(data.evs),
                    std_err=np.atleast_1d(data.stds),
                    regime=variant,
                    backend_name=base.name,
                    sim_method=sim.options.method,
                    calib_snapshot_id=calib_id,
                    run_id=run_id,
                    sha=sha,
                    seed=seed,
                    n_bases=n_bases,
                    features=f,
                    wall_seconds=time.perf_counter() - t0,
                )
            )
    return rows, skipped


def _variants(spec: str) -> list[tuple[str, bool]]:
    if spec == "all":
        return noise_variants()
    if spec == "base":
        return [(r, False) for r in REGIMES]
    out = []
    for item in spec.split(","):
        item = item.strip()
        drift = item.endswith("-drift")
        out.append((item.removesuffix("-drift"), drift))
    return out


def plan_tasks(
    instances: Sequence[BenchmarkInstance], variants: Sequence[tuple[str, bool]], include_heldout: bool = False
) -> list[Task]:
    """Deterministic task list: every eligible circuit x every variant, circuit-major."""
    tasks = []
    for i, inst in enumerate(instances):
        if inst.split == "heldout" and not include_heldout:
            continue
        for regime, drift in variants:
            tasks.append(Task(i, inst.circuit_id, regime, drift))
    return tasks


def _shard(tasks: Sequence[Task], shard: int, num_shards: int) -> list[Task]:
    if not 0 <= shard < num_shards:
        raise ValueError("shard must be in [0, num_shards)")
    return [t for k, t in enumerate(tasks) if k % num_shards == shard]


# --------------------------------------------------------------------------- CLI


def _cmd_plan(args) -> int:
    instances = build_suite(args.suite)
    tasks = plan_tasks(instances, _variants(args.variants), args.include_heldout)
    circuits = {t.circuit_id for t in tasks}
    print(
        f"suite={args.suite} variants={args.variants}: {len(circuits)} circuits x "
        f"{len(_variants(args.variants))} variants = {len(tasks)} tasks, up to {24 * len(tasks)} rows"
    )
    print(
        "Circuits whose transpiled form exceeds the active-qubit limit are skipped at run time "
        f"(limit {args.max_active_qubits})."
    )
    if args.shards:
        print(f"{args.shards} shards: about {len(tasks) / args.shards:.1f} tasks each")
    return 0


def _task_name(task: Task) -> str:
    return f"{task.circuit_id}__{task.variant}"


def _cmd_run(args) -> int:
    """Run one shard. Every task is written to its own Parquet file as soon as it finishes,
    so an interrupted (e.g. pre-empted) HPC task resumes where it stopped."""
    instances = build_suite(args.suite)
    tasks = _shard(plan_tasks(instances, _variants(args.variants), args.include_heldout), args.shard, args.num_shards)
    if args.limit:
        tasks = tasks[: args.limit]
    out = Path(args.out)
    name = f"shard-{args.shard:05d}-of-{args.num_shards:05d}"
    log_path = out / "logs" / f"{name}.json"
    if log_path.exists() and not args.overwrite:
        print(f"{log_path} exists: shard already finished (use --overwrite to redo it)")
        return 0
    run_id = args.run_id or f"qrd-{args.suite}-{uuid.uuid4().hex[:8]}"
    sha = git_sha()
    base = _base_backend(args.backend)
    arms = [Arm.from_id(a) for a in args.arms.split(",")] if args.arms else list(ARMS)
    n_rows, skipped, seconds = 0, [], 0.0
    t_start = time.perf_counter()
    for k, task in enumerate(tasks, 1):
        part = f"{name}/{_task_name(task)}"
        if not args.overwrite and any(
            (out / split / f"{part}.parquet").exists() for split in ("train", "sealed_heldout")
        ):
            print(f"[{k}/{len(tasks)}] {task.circuit_id} {task.variant}: done earlier", flush=True)
            continue
        inst = instances[task.circuit_index]
        r, s = evaluate_task(
            inst,
            task.regime,
            task.drift,
            base_backend=base,
            arms=arms,
            run_id=run_id,
            sha=sha,
            threads=args.threads,
            max_active_qubits=args.max_active_qubits,
        )
        if r:
            write_rows(r, out, part)
        n_rows += len(r)
        skipped += s
        seconds += sum(x["wall_seconds"] for x in r)
        print(
            f"[{k}/{len(tasks)}] {task.circuit_id} {task.variant}: {len(r)} rows "
            f"({sum(x['wall_seconds'] for x in r):.1f} s)",
            flush=True,
        )
    elapsed = time.perf_counter() - t_start
    log = {
        "run_id": run_id,
        "git_sha": sha,
        "suite": args.suite,
        "variants": args.variants,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "tasks": len(tasks),
        "rows": n_rows,
        "skipped": skipped,
        "elapsed_seconds": elapsed,
        "estimator_seconds": seconds,
        "seconds_per_row": elapsed / n_rows if n_rows else None,
        "threads": args.threads,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2))
    print(json.dumps({k: v for k, v in log.items() if k != "skipped"}, indent=2))
    return 0


def _cmd_validate(args) -> int:
    from qrace.data import load_dataset, validate

    df = load_dataset(args.path)
    validate(df)
    print(f"OK: {len(df)} rows, {df['circuit_id'].nunique()} circuits, regimes {sorted(df['regime'].unique())}")
    return 0


def summarize_dataset(df) -> str:
    """Markdown summary of a QRD frame: rows and timing per family and per regime."""
    lines = ["| Family | Circuits | Rows | Mean y | Mean s/row |", "|---|---|---|---|---|"]
    for fam, g in df.groupby("family"):
        lines.append(
            f"| {fam} | {g['circuit_id'].nunique()} | {len(g)} | {g['y'].mean():.2f} | {g['wall_seconds'].mean():.2f} |"
        )
    lines += ["", "| Regime | Rows | Mean y | Mean s/row |", "|---|---|---|---|"]
    for reg, g in df.groupby("regime"):
        lines.append(f"| {reg} | {len(g)} | {g['y'].mean():.2f} | {g['wall_seconds'].mean():.2f} |")
    lines += [
        "",
        f"Total: {len(df)} rows, {df['circuit_id'].nunique()} circuits, "
        f"{df['wall_seconds'].sum() / 3600:.2f} CPU-hours of simulation.",
    ]
    return "\n".join(lines)


def _cmd_summary(args) -> int:
    from qrace.data import load_dataset

    print(summarize_dataset(load_dataset(args.path)))
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="qrace-data", description="Build and check the Q-RACE simulation dataset.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--suite", default="pilot", help="benchmark suite: smoke, pilot or full")
        sp.add_argument("--variants", default="all", help="'all' (10), 'base' (A-E) or e.g. 'A,B-drift'")
        sp.add_argument(
            "--include-heldout",
            action="store_true",
            help="also simulate F7/F8 (rows go to sealed_heldout/; full dataset only)",
        )
        sp.add_argument("--max-active-qubits", type=int, default=MAX_STATEVECTOR_QUBITS)

    sp = sub.add_parser("plan", help="count tasks and rows")
    common(sp)
    sp.add_argument("--shards", type=int, default=0)
    sp.set_defaults(func=_cmd_plan)

    sp = sub.add_parser("run", help="simulate one shard of the task list")
    common(sp)
    sp.add_argument("--shard", type=int, default=0)
    sp.add_argument("--num-shards", type=int, default=1)
    sp.add_argument("--out", required=True)
    sp.add_argument("--backend", default=DEFAULT_BACKEND)
    sp.add_argument("--threads", type=int, default=1, help="Aer threads (1 on HPC array tasks)")
    sp.add_argument("--limit", type=int, default=0, help="only the first N tasks of the shard (testing)")
    sp.add_argument("--run-id", default="")
    sp.add_argument("--overwrite", action="store_true")
    sp.add_argument("--arms", default="", help="comma-separated arm ids (default: all 24)")
    sp.set_defaults(func=_cmd_run)

    sp = sub.add_parser("validate", help="check every row against the QRD contract")
    sp.add_argument("path")
    sp.set_defaults(func=_cmd_validate)

    sp = sub.add_parser("summary", help="rows and timing per family and regime")
    sp.add_argument("path")
    sp.set_defaults(func=_cmd_summary)

    args = p.parse_args(list(argv) if argv is not None else None)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
