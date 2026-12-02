"""The Q-RACE Reliability Dataset (QRD): row schema, validation and storage (D1.5).

One row = one **evaluation**: one circuit run with one arm at cost T0, under one noise
variant (simulation) or in one QPU job (hardware) (Project Guide §13.3). Observable-level
values are stored as list columns, so the "≥ 10k rows" (D1.5) and "≈ 150k rows" (D2.1)
targets count evaluations.

Held-out discipline (Project Guide §8.2): rows of held-out families (F7, F8) are written
to a separate ``sealed_heldout/`` directory. :func:`load_dataset` never returns them unless
the caller passes ``unseal=True``, which is only allowed after the freeze tag
``v1.0-frozen`` exists (checked by :func:`assert_frozen`).

Storage: Apache Parquet (``pyarrow``), one file per shard, with the schema version in the
file metadata. ``pandas`` and ``pyarrow`` come with the ``data`` extra
(``pip install "qrace[data]"``).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from qrace.arms import ARMS

__all__ = [
    "COLUMNS",
    "MSE_CAP",
    "MSE_FLOOR",
    "REGIME_VALUES",
    "SCHEMA_VERSION",
    "SchemaError",
    "assert_frozen",
    "git_sha",
    "load_dataset",
    "make_target",
    "validate",
    "write_rows",
]

SCHEMA_VERSION = "1.0"
#: Squared errors below this are floored before taking log10 (an exact estimate gives y = -12).
MSE_FLOOR = 1e-12
#: Cap for the learning target. Pauli expectation values lie in [-1, 1], so any physical estimate has a
#: squared error of at most 4. Larger (or infinite) errors come from unphysical extrapolations, e.g. an
#: exponential ZNE fit on an observable whose value is close to 0; they all get y = log10(4) = 0.602.
MSE_CAP = 4.0

#: ``regime`` values: the 10 simulation variants and ``"hw"`` for real hardware.
REGIME_VALUES = (
    *[r for base in "ABCDE" for r in (base, f"{base}-drift")],
    "hw",
)
SPLITS = ("train", "heldout")
TWIN_KINDS = ("none", "abstract", "isa")
SIM_METHODS = ("statevector", "density_matrix", "stabilizer", "hardware")

#: Column name -> (kind, description). Feature columns ``f_*`` are added on top.
COLUMNS: dict[str, tuple[str, str]] = {
    # provenance
    "schema_version": ("str", "QRD schema version"),
    "run_id": ("str", "identifier of the run (one CLI invocation or one QPU manifest)"),
    "git_sha": ("str", "commit of the code that produced the row"),
    "qrace_version": ("str", "package version"),
    "timestamp": ("str", "UTC time the evaluation finished (ISO 8601)"),
    "seed": ("int", "simulator seed (0 on hardware)"),
    # circuit
    "circuit_id": ("str", "benchmark identifier, e.g. F4-qaoa-p1-n08-s0000"),
    "family": ("str", "F1 ... F8"),
    "variant": ("str", "family variant"),
    "split": ("str", "train or heldout"),
    "n_qubits": ("int", "circuit width (virtual qubits)"),
    "twin_of": ("str", "source circuit of a twin ('' if not a twin)"),
    "twin_kind": ("str", "none, abstract (D1.2 twin) or isa (post-transpile twin)"),
    # execution
    "arm_id": ("str", "e.g. L-na|S2|M1"),
    "layout": ("str", "L-std or L-na"),
    "suppression": ("str", "S0 ... S3"),
    "mitigation": ("str", "M0 ... M2"),
    "backend": ("str", "backend whose calibration was used"),
    "regime": ("str", "A ... E, A-drift ... E-drift, or hw"),
    "sim_method": ("str", "statevector / density_matrix / stabilizer, or hardware"),
    "calib_snapshot_id": ("str", "identifier of the calibration snapshot"),
    "job_id": ("str", "IBM job identifier ('' in simulation)"),
    # cost
    "shots_total": ("int", "every shot the Estimator ran for this evaluation (incl. TREX calibration)"),
    "qpu_seconds": ("float", "QPU seconds from job.usage(), apportioned by shots (NaN in simulation)"),
    "wall_seconds": ("float", "wall-clock seconds of the evaluation"),
    # measurement
    "observables": ("list[str]", "Pauli labels on the circuit's virtual qubits"),
    "ideal": ("list[float]", "exact noise-free expectation values"),
    "estimate": ("list[float]", "estimated expectation values"),
    "std_err": ("list[float]", "standard errors reported by the Estimator"),
    # target
    "mse": ("float", "mean over observables of (estimate - ideal)^2; inf if any estimate is not finite"),
    "y": ("float", "log10(clip(mse, MSE_FLOOR, MSE_CAP)); the learning target (Project Guide §6.2)"),
    "n_nonfinite": ("int", "number of estimates that are inf or NaN (e.g. a failed ZNE extrapolation)"),
}


class SchemaError(ValueError):
    """Raised when rows do not satisfy the QRD contract."""


def _mse(estimate: Sequence[float], ideal: Sequence[float]) -> float:
    est = np.asarray(estimate, dtype=float)
    ide = np.asarray(ideal, dtype=float)
    if not np.all(np.isfinite(est)):
        return math.inf
    return float(np.mean((est - ide) ** 2))


def target_from_mse(mse: float) -> float:
    """``y = log10(clip(mse, MSE_FLOOR, MSE_CAP))``."""
    return float(math.log10(min(max(mse, MSE_FLOOR), MSE_CAP)))


def make_target(estimate: Sequence[float], ideal: Sequence[float]) -> tuple[float, float]:
    """Return ``(mse, y)``: squared errors are averaged first, the log is taken last (§6.2).

    ``mse`` is the raw mean squared error (``inf`` if any estimate is not finite); ``y`` is its
    log10, floored at :data:`MSE_FLOOR` and capped at :data:`MSE_CAP`, so it is always finite.
    """
    est = np.asarray(estimate, dtype=float)
    ide = np.asarray(ideal, dtype=float)
    if est.shape != ide.shape or est.size == 0:
        raise SchemaError("estimate and ideal must be non-empty and of equal length")
    mse = _mse(est, ide)
    return mse, target_from_mse(mse)


def git_sha(repo: str | Path | None = None) -> str:
    """Commit hash of the working tree (with ``+dirty`` if it has uncommitted changes).

    If the environment variable ``QRACE_GIT_SHA`` is set (e.g. on an HPC cluster that received the
    code as a zip file, without git history), its value is used instead.
    """
    override = os.environ.get("QRACE_GIT_SHA")
    if override:
        return override
    cwd = str(repo) if repo is not None else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        return f"{sha}+dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# --------------------------------------------------------------------------- validation


def _problems(df) -> list[str]:  # noqa: C901 - a flat list of independent checks reads best
    problems: list[str] = []
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if not any(c.startswith("f_") for c in df.columns):
        problems.append("no feature columns (f_*)")
    if len(df) == 0:
        return problems + ["no rows"]

    arm_ids = {a.id for a in ARMS}
    checks = {
        "split": SPLITS,
        "regime": REGIME_VALUES,
        "twin_kind": TWIN_KINDS,
        "sim_method": SIM_METHODS,
        "arm_id": arm_ids,
    }
    for col, allowed in checks.items():
        bad = sorted(set(df[col]) - set(allowed))
        if bad:
            problems.append(f"{col}: unexpected values {bad[:5]}")
    bad_family = ~df["family"].isin([f"F{i}" for i in range(1, 9)])
    if bad_family.any():
        problems.append("family: values outside F1-F8")
    if (df["family"].isin(["F7", "F8"]) & (df["split"] != "heldout")).any():
        problems.append("F7/F8 rows must have split = heldout")
    parts = df["arm_id"].str.split("|", expand=True)
    if not (
        (parts[0] == df["layout"]).all()
        and (parts[1] == df["suppression"]).all()
        and (parts[2] == df["mitigation"]).all()
    ):
        problems.append("layout/suppression/mitigation do not match arm_id")
    if (df["shots_total"] <= 0).any():
        problems.append("shots_total must be positive")
    hw = df["regime"] == "hw"
    if (hw & (df["job_id"] == "")).any():
        problems.append("hardware rows need a job_id")
    if (hw & (df["calib_snapshot_id"] == "")).any():
        problems.append("hardware rows need a calib_snapshot_id (no snapshot: row not used)")
    if (hw != (df["sim_method"] == "hardware")).any():
        problems.append("sim_method must be 'hardware' exactly for regime 'hw'")

    lengths_ok = True
    for i, row in enumerate(df[["observables", "ideal", "estimate", "std_err"]].itertuples(index=False)):
        n = len(row.observables)
        if n == 0 or len(row.ideal) != n or len(row.estimate) != n or len(row.std_err) != n:
            problems.append(f"row {i}: list columns must be non-empty and of equal length")
            lengths_ok = False
            break
    if lengths_ok:
        mse = np.array([_mse(e, t) for e, t in zip(df["estimate"], df["ideal"], strict=True)])
        stored = df["mse"].to_numpy(dtype=float)
        if not np.allclose(mse, stored, rtol=1e-9, atol=1e-15, equal_nan=False):
            problems.append("mse does not equal the mean squared error of estimate vs ideal")
        y = np.log10(np.clip(stored, MSE_FLOOR, MSE_CAP))
        if not np.all(np.isfinite(df["y"].to_numpy(dtype=float))):
            problems.append("y must be finite")
        elif not np.allclose(y, df["y"].to_numpy(dtype=float), rtol=0, atol=1e-9):
            problems.append("y does not equal log10(clip(mse, MSE_FLOOR, MSE_CAP))")
        nonfinite = np.array([int(np.sum(~np.isfinite(np.asarray(e, dtype=float)))) for e in df["estimate"]])
        if not np.array_equal(nonfinite, df["n_nonfinite"].to_numpy(dtype=int)):
            problems.append("n_nonfinite does not match the estimates")
    dup = df.duplicated(subset=["run_id", "circuit_id", "arm_id", "regime", "seed", "job_id"])
    if dup.any():
        problems.append(f"{int(dup.sum())} duplicate evaluations (same run, circuit, arm, regime, seed, job)")
    return problems


def validate(df) -> None:
    """Raise :class:`SchemaError` listing every violation of the QRD contract."""
    problems = _problems(df)
    if problems:
        raise SchemaError("; ".join(problems))


# --------------------------------------------------------------------------- storage


def _frame(rows: Iterable[Mapping[str, Any]]):
    import pandas as pd

    df = pd.DataFrame(list(rows))
    front = [c for c in COLUMNS if c in df.columns]
    feats = sorted(c for c in df.columns if c.startswith("f_"))
    rest = [c for c in df.columns if c not in front and c not in feats]
    return df[front + rest + feats]


def write_rows(rows: Iterable[Mapping[str, Any]], out_dir: str | Path, name: str) -> dict[str, Path]:
    """Validate ``rows`` and write them as Parquet under ``out_dir``.

    Training rows go to ``out_dir/train/<name>.parquet``; held-out rows go to
    ``out_dir/sealed_heldout/<name>.parquet``. Returns the paths written.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = _frame(rows)
    validate(df)
    out = Path(out_dir)
    written = {}
    for split, sub in (("train", df[df["split"] == "train"]), ("sealed_heldout", df[df["split"] == "heldout"])):
        if len(sub) == 0:
            continue
        path = out / split / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(sub.reset_index(drop=True), preserve_index=False)
        meta = dict(table.schema.metadata or {})
        meta[b"qrd_schema_version"] = SCHEMA_VERSION.encode()
        meta[b"qrd_columns"] = json.dumps({k: v[1] for k, v in COLUMNS.items()}).encode()
        pq.write_table(table.replace_schema_metadata(meta), path)
        written[split] = path
    return written


def assert_frozen(repo: str | Path | None = None, tag: str = "v1.0-frozen") -> None:
    """Raise unless the git tag ``tag`` exists (the pre-registered freeze, D2.7)."""
    cwd = str(repo) if repo is not None else None
    try:
        out = subprocess.run(["git", "tag", "--list", tag], cwd=cwd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - git missing
        raise PermissionError("cannot check the freeze tag; held-out rows stay sealed") from exc
    if out.stdout.strip() != tag:
        raise PermissionError(f"held-out rows are sealed until the freeze tag {tag!r} exists (Project Guide §8.2)")


def load_dataset(path: str | Path, *, unseal: bool = False, repo: str | Path | None = None):
    """Load QRD rows from a Parquet file or a dataset directory.

    A directory is read recursively, but its ``sealed_heldout/`` part only if
    ``unseal=True`` *and* the freeze tag exists. Rows with ``split == "heldout"`` found
    anywhere else raise :class:`SchemaError` (they would leak into training).
    """
    import pandas as pd

    p = Path(path)
    files = [p] if p.is_file() else sorted(p.rglob("*.parquet"))
    if unseal:
        assert_frozen(repo)
    else:
        files = [f for f in files if "sealed_heldout" not in f.parts]
    if not files:
        raise FileNotFoundError(f"no Parquet files under {p}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for col in ("observables", "ideal", "estimate", "std_err"):
        df[col] = df[col].map(list)
    if not unseal and (df["split"] == "heldout").any():
        raise SchemaError("held-out rows found outside sealed_heldout/; refusing to load them for training")
    return df
