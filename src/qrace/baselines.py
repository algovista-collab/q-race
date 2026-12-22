"""Baselines B0-B5: which arm each baseline picks for every circuit, and its regret (D2.3).

Project Guide §11.2. Every baseline names **one arm per circuit**, so it can be compared with the
oracle and, later, with Q-RACE on exactly the same circuits:

====  =========================  =====================================================================
ID    Name                       Pick
====  =========================  =====================================================================
B0    Raw                        ``L-std|S0|M0`` for every circuit
B1    IBM default                ``L-std|S0|M1`` (Estimator resilience level 1 = TREX, no DD)
B2    Maximum mitigation         ``L-na|S3|M2`` ("turn everything on")
B3    Physics rule (no ML)       the arm with the lowest *predicted* error, from the circuit's
                                 ESP, idle and readout features (:func:`b3_predicted_mse`)
B4    Device-level calibration   the arm with the lowest mean ``y`` on 6 calibration circuits
                                 (all 24 arms measured on hardware), then used for every circuit
B5    Random                     a uniformly random arm; scored by its *expected* value, the mean
                                 ``y`` over the 24 arms (so it does not depend on one lucky draw)
====  =========================  =====================================================================

B0, B1, B2, B3 and B5 need no extra runs: their pick is looked up in the oracle data, where every
arm of a circuit is measured. B4 needs its own 6 calibration circuits (``qrace-qpu plan-p2``).

Regret = ``y`` of the baseline's pick minus ``y`` of the circuit's oracle-best arm, in decades
of MSE (0 = the baseline found the best arm). For B5 it is the mean over arms minus the oracle.

B3 in plain words
-----------------
For every candidate arm, B3 predicts the squared error ``bias^2 + variance`` of one observable
with simple physics, and picks the arm with the smallest prediction. Only features are used
(they are known before running), never measured results or ideal values.

* The observable's signal survives gates with probability ``G`` (ESP without readout), survives
  waiting with ``I = exp(-idle decay)`` on the observable's share of the qubits, and survives
  readout with ``R = (1 - 2 e_readout)^weight``. Without mitigation the estimate is shrunk to
  ``G * I * R`` of the true value: ``bias = s * (1 - G * I * R)``, where ``s = 1`` (the largest
  possible |<O>|, because the answer is not known in advance).
* Shot noise: ``variance = 1 / shots``.
* DD (S1, S3): an XY4 sequence refocuses dephasing, so idle decay is limited by T1 instead of T2
  (``t_idle / (2 T1)`` instead of ``t_idle / T2``), at the price of 4 pulses per DD window, each
  with a single-qubit error of about 1/10 of the CZ error (typical for Heron).
* TREX (M1, M2) removes the readout shrinking (bias uses ``G * I`` only) but divides the estimate
  by ``R``, so the variance grows by ``1 / R^2``; it also leaves fewer shots (calibration).
* ZNE (M2) folds gates, so it removes the gate shrinking (bias uses ``I`` only) but multiplies
  the variance by the extrapolation factor (``f_zne_var_amp``). Idle decay is not amplified by
  folding in a controlled way, so ZNE is not credited with removing it; DD still matters.
* Twirling (S2, S3) does not change these numbers; it is what makes ZNE's extrapolation valid
  (coherent errors do not decay smoothly). So the rule uses twirling exactly when it uses ZNE:
  the candidates are {S0, S1} x {M0, M1} and {S2, S3} x {M2}, for both layouts (12 arms).

These are the textbook effects in §2.2 of the Project Guide. The rule has one fixed constant
(:data:`B3_SINGLE_QUBIT_ERROR_RATIO`) and nothing fitted to data, so it is a fair "no ML" baseline.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from qrace.arms import ARMS, ZNE_NOISE_FACTORS, Arm
from qrace.eval import B1_ARM, oracle_table

__all__ = [
    "B0_ARM",
    "B1_ARM",
    "B2_ARM",
    "B3_CANDIDATES",
    "B3_SINGLE_QUBIT_ERROR_RATIO",
    "BASELINES",
    "b3_pick",
    "b3_predicted_mse",
    "b4_arm",
    "baseline_picks",
    "baseline_summary",
    "summary_markdown",
]

B0_ARM = "L-std|S0|M0"
B2_ARM = "L-na|S3|M2"
BASELINES = ("B0", "B1", "B2", "B3", "B4", "B5")

#: Single-qubit (DD pulse) error as a fraction of the mean CZ error; Heron: ~2e-4 vs ~2e-3.
B3_SINGLE_QUBIT_ERROR_RATIO = 0.1
#: Pulses in one XY4 sequence.
_XY4_PULSES = 4
#: Arms B3 considers: twirling exactly when ZNE is used (see the module docstring).
B3_CANDIDATES = tuple(a.id for a in ARMS if a.uses_gate_twirling == a.uses_zne)

_FEATURES_B3 = (
    "f_esp",
    "f_width",
    "f_obs_weight_mean",
    "f_err_readout_mean",
    "f_err_2q_mean",
    "f_idle_decay",
    "f_t1_mean",
    "f_t2_mean",
    "f_dd_windows",
    "f_shots_per_circuit",
    "f_zne_var_amp",
)


# --------------------------------------------------------------------------- B3


def b3_predicted_mse(arm_id: str, features: Mapping[str, float], signal: float = 1.0) -> float:
    """Physics prediction of one observable's squared error for one arm (see module docstring).

    Args:
        arm_id: e.g. ``"L-na|S1|M1"``.
        features: the ``f_*`` features of this circuit with this arm (its layout's transpiled
            circuit), as stored in every QRD row.
        signal: assumed |<O>| (1 = the largest possible value; the true value is not known).

    Returns:
        Predicted ``bias^2 + variance``.
    """
    missing = [k for k in _FEATURES_B3 if k not in features]
    if missing:
        raise KeyError(f"B3 needs features {missing}")
    arm = Arm.from_id(arm_id)
    f = {k: float(features[k]) for k in _FEATURES_B3}
    n = max(f["f_width"], 1.0)
    w = min(max(f["f_obs_weight_mean"], 0.0), n)
    share = w / n  # share of the circuit's qubits the observable reads
    e_ro = min(max(f["f_err_readout_mean"], 0.0), 0.5)

    readout = (1.0 - 2.0 * e_ro) ** w  # R
    gates = min(f["f_esp"] / (1.0 - e_ro) ** n, 1.0) if e_ro < 1 else 0.0  # G: ESP without readout
    idle_cost = f["f_idle_decay"] * share
    if arm.uses_dd:
        t1, t2 = f["f_t1_mean"], f["f_t2_mean"]
        if t1 > 0 and t2 > 0:
            idle_cost *= min(1.0, t2 / (2.0 * t1))  # dephasing refocused: T1-limited
        pulse_error = B3_SINGLE_QUBIT_ERROR_RATIO * f["f_err_2q_mean"]
        pulses = _XY4_PULSES * f["f_dd_windows"] * share
        gates *= (1.0 - pulse_error) ** pulses
    idle = math.exp(-idle_cost)  # I

    shots = max(f["f_shots_per_circuit"], 1.0)
    if arm.mitig == "M0":
        bias = signal * (1.0 - gates * idle * readout)
        var = 1.0 / shots
    elif arm.mitig == "M1":
        bias = signal * (1.0 - gates * idle)
        var = 1.0 / (shots * readout**2)
    else:  # M2: shots are per noise factor; f_zne_var_amp already counts the split over factors
        bias = signal * (1.0 - idle)
        var = f["f_zne_var_amp"] / (len(ZNE_NOISE_FACTORS) * shots * readout**2)
    return bias**2 + var


def b3_pick(features_by_arm: Mapping[str, Mapping[str, float]], signal: float = 1.0) -> str:
    """B3's arm for one circuit: the candidate with the lowest :func:`b3_predicted_mse`.

    Ties go to the candidate listed first in :data:`B3_CANDIDATES` (L-std before L-na, fewer
    techniques first), so the rule is deterministic.
    """
    best_arm, best = None, math.inf
    for arm_id in B3_CANDIDATES:
        if arm_id not in features_by_arm:
            continue
        mse = b3_predicted_mse(arm_id, features_by_arm[arm_id], signal)
        if mse < best - 1e-15:
            best_arm, best = arm_id, mse
    if best_arm is None:
        raise ValueError("no B3 candidate arm has features")
    return best_arm


# --------------------------------------------------------------------------- B4


def b4_arm(df, regime: str = "hw") -> str:
    """B4's arm: lowest mean ``y`` over the calibration circuits (all 24 arms each).

    Lowest mean ``y`` and lowest mean regret give the same arm (they differ by a constant per
    circuit). Circuits without all 24 arms are dropped, as in the oracle table.
    """
    table = oracle_table(df, regime)
    if len(table) == 0:
        raise ValueError("no calibration circuit has all 24 arms")
    return str(table.mean(axis=0).idxmin())


# --------------------------------------------------------------------------- picks and regret


def _features_by_circuit(df, regime: str) -> dict[str, dict[str, dict[str, float]]]:
    sub = df[df["regime"] == regime]
    cols = [c for c in _FEATURES_B3 if c in sub.columns]
    if len(cols) < len(_FEATURES_B3):
        raise KeyError(f"rows lack B3 features {sorted(set(_FEATURES_B3) - set(cols))}")
    first = sub.groupby(["circuit_id", "arm_id"])[cols].first()  # features are equal across repeats
    out: dict[str, dict[str, dict[str, float]]] = {}
    for (cid, arm_id), row in first.iterrows():
        out.setdefault(cid, {})[arm_id] = row.to_dict()
    return out


def baseline_picks(df, regime: str = "hw", b4: str | None = None, seed: int = 2026, signal: float = 1.0):
    """One row per circuit: the oracle and every baseline's pick, ``y`` and regret.

    Args:
        df: QRD rows (hardware, or one simulated regime), every arm measured per circuit.
        regime: ``"hw"`` or a simulation variant such as ``"A"``.
        b4: B4's arm, from :func:`b4_arm` on the calibration circuits. ``None``: B4 columns are
            left empty (before the B4 run).
        seed: for B5's displayed random pick (its score is the expectation, not this draw).
        signal: assumed |<O>| for B3.

    Returns:
        A DataFrame indexed by ``circuit_id`` with columns ``family``, ``n_qubits``,
        ``oracle_arm``, ``oracle_y`` and, for each baseline ``Bk``: ``Bk_arm``, ``Bk_y``,
        ``Bk_regret``.
    """
    import pandas as pd

    table = oracle_table(df, regime)
    feats = _features_by_circuit(df, regime)
    meta = df[df["regime"] == regime].groupby("circuit_id")[["family", "n_qubits"]].first()
    rng = np.random.default_rng(seed)
    arms = list(table.columns)
    rows = []
    for cid, ys in table.iterrows():
        oracle_arm = str(ys.idxmin())
        oracle_y = float(ys.min())
        picks = {
            "B0": B0_ARM,
            "B1": B1_ARM,
            "B2": B2_ARM,
            "B3": b3_pick(feats[cid], signal),
            "B4": b4,
            "B5": arms[int(rng.integers(len(arms)))],
        }
        row: dict[str, Any] = {
            "circuit_id": cid,
            "family": meta.loc[cid, "family"],
            "n_qubits": int(meta.loc[cid, "n_qubits"]),
            "oracle_arm": oracle_arm,
            "oracle_y": oracle_y,
        }
        for name, arm_id in picks.items():
            if arm_id is None:
                y = math.nan
            elif name == "B5":
                y = float(ys.mean())  # expected value of a uniformly random arm
            else:
                y = float(ys[arm_id])
            row[f"{name}_arm"] = arm_id if arm_id is not None else ""
            row[f"{name}_y"] = y
            row[f"{name}_regret"] = y - oracle_y
        rows.append(row)
    return pd.DataFrame(rows).set_index("circuit_id")


def baseline_summary(picks, n_boot: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    """Mean regret of each baseline with a circuit-level 95 % bootstrap CI, and how often it is the oracle.

    The baselines' picks are fixed before scoring (B4 on its own calibration circuits), so the
    bootstrap only resamples circuits.
    """
    n = len(picks)
    if n == 0:
        raise ValueError("no circuits")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out: dict[str, Any] = {"n_circuits": n, "n_boot": n_boot, "baselines": {}}
    for name in BASELINES:
        regret = picks[f"{name}_regret"].to_numpy(dtype=float)
        if np.all(np.isnan(regret)):
            out["baselines"][name] = {"available": False}
            continue
        boot = regret[idx].mean(axis=1)
        arms = picks[f"{name}_arm"]
        entry = {
            "available": True,
            "regret_mean": float(regret.mean()),
            "regret_median": float(np.median(regret)),
            "regret_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        }
        if name == "B5":
            entry["share_pick_is_oracle"] = 1.0 / 24  # expected, for a uniform random arm
        else:
            entry["share_pick_is_oracle"] = float(np.mean(arms == picks["oracle_arm"]))
            entry["pick_counts"] = {str(k): int(v) for k, v in arms.value_counts().items()}
        out["baselines"][name] = entry
    return out


_NAMES = {
    "B0": "Raw",
    "B1": "IBM default",
    "B2": "Maximum mitigation",
    "B3": "Physics rule",
    "B4": "Device-level calibration",
    "B5": "Random (expected)",
}


def summary_markdown(summary: Mapping[str, Any], regime: str, source: str, b4: str | None) -> str:
    """The summary as a short Markdown table (written next to the CSV)."""
    label = "hardware" if regime == "hw" else f"simulation, regime {regime}"
    lines = [
        f"# Baselines B0-B5 ({label})",
        "",
        f"Source: `{source}`. {summary['n_circuits']} circuits with all 24 arms. Regret in decades of MSE "
        "(0 = the circuit's best arm).",
        "",
        "| Baseline | Pick | Mean regret [95% CI] | Median | Picks the oracle |",
        "|---|---|---|---|---|",
    ]

    def code(arm_id: str | None) -> str:  # arm ids contain "|", which would split a table cell
        return f"`{arm_id}`".replace("|", "\\|")

    for name in BASELINES:
        s = summary["baselines"][name]
        if not s["available"]:
            lines.append(f"| {name} {_NAMES[name]} | not yet run | | | |")
            continue
        if name in ("B0", "B1", "B2"):
            pick = code(dict(B0=B0_ARM, B1=B1_ARM, B2=B2_ARM)[name])
        elif name == "B4":
            pick = code(b4)
        elif name == "B3":
            pick = f"per circuit ({len(s['pick_counts'])} distinct arms)"
        else:
            pick = "uniform over 24 arms"
        lo, hi = s["regret_ci95"]
        lines.append(
            f"| {name} {_NAMES[name]} | {pick} | {s['regret_mean']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{s['regret_median']:.3f} | {100 * s['share_pick_is_oracle']:.0f}% |"
        )
    lines += [
        "",
        f"Bootstrap: {summary['n_boot']} circuit-level resamples. B5 is the expected regret of a random arm.",
    ]
    if "pick_counts" in summary["baselines"]["B3"]:
        lines += ["", "B3 picks:", ""]
        lines += [f"- `{a}`: {k}" for a, k in summary["baselines"]["B3"]["pick_counts"].items()]
    return "\n".join(lines) + "\n"


def run_baselines(
    data: str,
    regime: str,
    out: str | Path,
    b4_data: str | None = None,
    b4_regime: str | None = None,
    n_boot: int = 10_000,
    signal: float = 1.0,
    b4_circuits: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load rows, compute picks and summary, write ``baselines_<regime>.csv/.json/.md`` to ``out``.

    B4's arm comes from ``b4_data`` (hardware: the separate B4 run) or from ``b4_circuits``
    (simulation: those circuits inside ``data``, which are then not scored).
    """
    from qrace.data import load_dataset

    df = load_dataset(data)
    b4 = None
    if b4_circuits:
        # Simulation: the 6 calibration circuits are inside the same data. B4 is chosen on them,
        # and they are left out of the scoring so that B4 never sees the circuits it is scored on.
        ids = set(b4_circuits)
        missing = ids - set(df["circuit_id"])
        if missing:
            raise ValueError(f"B4 circuits not in the data: {sorted(missing)}")
        b4 = b4_arm(df[df["circuit_id"].isin(ids)], b4_regime or regime)
        df = df[~df["circuit_id"].isin(ids)]
    elif b4_data:
        b4 = b4_arm(load_dataset(b4_data), b4_regime or regime)
    picks = baseline_picks(df, regime, b4=b4, signal=signal)
    summary = baseline_summary(picks, n_boot=n_boot)
    summary["b4_arm"] = b4
    summary["b3_signal"] = signal
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    picks.to_csv(out / f"baselines_{regime}.csv")
    (out / f"baselines_{regime}.json").write_text(json.dumps(summary, indent=2))
    (out / f"baselines_{regime}.md").write_text(summary_markdown(summary, regime, data, b4))
    return summary


def add_cli(sub) -> None:
    """Register ``qrace-eval baselines`` on the ``qrace-eval`` sub-parsers."""
    sp = sub.add_parser("baselines", help="D2.3: every baseline's pick and regret for every circuit")
    sp.add_argument("--data", required=True, help="QRD Parquet file or directory (all 24 arms per circuit)")
    sp.add_argument("--regime", default="hw", help="'hw' or a simulation variant such as 'A'")
    sp.add_argument("--b4-data", default=None, help="rows of the 6 B4 calibration circuits (omit before the B4 run)")
    sp.add_argument("--b4-regime", default=None, help="regime of the B4 rows (default: --regime)")
    sp.add_argument(
        "--b4-circuits",
        default="",
        help="simulation: comma-separated ids of the B4 circuits inside --data (chosen on them, not scored)",
    )
    sp.add_argument("--out", default="docs/cp2")
    sp.add_argument("--n-boot", type=int, default=10_000)
    sp.add_argument("--signal", type=float, default=1.0, help="B3's assumed |<O>| (default 1)")
    sp.set_defaults(func=_cmd_baselines)


def _cmd_baselines(args) -> int:
    b4_circuits = [c for c in args.b4_circuits.split(",") if c] or None
    summary = run_baselines(
        args.data, args.regime, args.out, args.b4_data, args.b4_regime, args.n_boot, args.signal, b4_circuits
    )
    table = {k: (round(v["regret_mean"], 3) if v["available"] else None) for k, v in summary["baselines"].items()}
    print(
        json.dumps({"n_circuits": summary["n_circuits"], "b4_arm": summary["b4_arm"], "mean_regret": table}, indent=2)
    )
    return 0
