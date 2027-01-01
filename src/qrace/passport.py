"""D2.8: the Reliability Passport, JSON v1 (Project Guide §9.4).

One passport per circuit: which arm Q-RACE recommends and the runner-up, the predicted ``y`` (log10
MSE) with its uncertainty, the same for IBM's default arm (B1), the probes used and their QPU time,
and the two features that drove the choice most (SHAP contributions of the Stage-1 LightGBM
ensemble to "recommended arm minus default arm"; the arms' own one-hot choices are left out, so the
drivers are circuit and hardware properties such as idle time, gate errors or ZNE cost).

For the 48 training oracle circuits the predictions are Stage 1 + Stage 2 **leave one circuit out**
(``docs/cp2/select/stage2_loco_predictions.parquet``, written by ``qrace-eval select``), so each
passport comes from a model that never saw that circuit. These circuits were measured with every
arm, so each passport also carries the measured outcome (recommended arm, oracle arm, regret).
Probes: none for these circuits; passports of the blind test (after the freeze) record their probes.

CLI: ``qrace-eval passports`` writes ``<out>/<circuit_id>.json`` and ``<out>/index.md``.
"""

from __future__ import annotations

import glob
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

PASSPORT_VERSION = "1.0"
DEFAULT_ARM = "L-std|S0|M1"

#: Plain names for the features a passport may show as drivers.
FEATURE_NAMES = {
    "f_idle_fraction": "idle fraction",
    "f_idle_decay": "idle decay",
    "f_longest_idle": "longest idle window",
    "f_esp": "estimated success probability",
    "f_err_2q_max": "max 2q error",
    "f_err_2q_mean": "mean 2q error",
    "f_err_readout_max": "max readout error",
    "f_err_readout_mean": "mean readout error",
    "f_readout_loss": "readout loss",
    "f_zne_var_amp": "ZNE variance amplification",
    "f_shots_per_circuit": "shots per circuit",
    "f_dd_windows": "DD windows",
    "f_depth": "depth",
    "f_depth_2q": "2q depth",
    "f_n_2q": "number of 2q gates",
    "f_duration": "duration",
    "f_swap_overhead": "SWAP overhead",
    "f_t1_min": "min T1",
    "f_t2_min": "min T2",
}


def _label(feature: str) -> str:
    if feature in FEATURE_NAMES:
        return FEATURE_NAMES[feature]
    for prefix, name in (("f_mitig_", "mitigation "), ("f_supp_", "suppression "), ("f_layout_", "layout ")):
        if feature.startswith(prefix):
            return name + feature[len(prefix) :].replace("_", "-")
    return feature.removeprefix("f_").replace("_", " ")


def shap_drivers(stage1, rows, arm: str, default: str = DEFAULT_ARM, top: int = 2) -> list[dict[str, Any]]:
    """Features that most separate ``arm`` from ``default`` in the Stage-1 prediction.

    SHAP contributions (LightGBM ``pred_contrib``) averaged over the ensemble members; a negative
    value means the feature makes the recommended arm's predicted error lower than the default's.
    """
    from qrace.models import _design

    sub = rows[rows["arm_id"].isin([arm, default])].set_index("arm_id")
    if arm not in sub.index or default not in sub.index or not getattr(stage1, "_members", None):
        return []
    X = _design(sub.loc[[arm, default]].reset_index(), stage1.columns)
    try:
        contrib = np.mean([m.predict(X, pred_contrib=True) for m in stage1._members], axis=0)
    except TypeError:  # not a LightGBM model
        return []
    diff = contrib[0, :-1] - contrib[1, :-1]  # last column is the bias term
    cols = list(X.columns)
    # the arm's own choices (one-hots) always differ between two arms; the drivers are the reasons
    # coming from the circuit and the hardware (timing, errors, ZNE cost ...)
    choice = ("f_mitig_", "f_supp_", "f_layout_", "arm_")
    diff = np.where([c.startswith(choice) for c in cols], 0.0, diff)
    order = np.argsort(-np.abs(diff))[:top]
    return [{"feature": cols[i], "name": _label(cols[i]), "shap_vs_default": round(float(diff[i]), 4)} for i in order]


def make_passport(
    rows,
    hw_sigma_scale: float,
    stage1=None,
    probes: Sequence[Mapping[str, Any]] = (),
    default: str = DEFAULT_ARM,
    measured: bool = True,
) -> dict[str, Any]:
    """Passport of one circuit from its 24 rows (columns ``mu_stage2_loco``, ``sigma_sim``, ``y`` ...)."""
    g = rows.reset_index(drop=True)
    mu = g["mu_stage2_loco"].to_numpy(dtype=float)
    sigma = g["sigma_sim"].to_numpy(dtype=float) * hw_sigma_scale
    order = np.argsort(mu)
    arms = list(g["arm_id"])
    rec, run = int(order[0]), int(order[1])
    d = arms.index(default) if default in arms else None
    first = g.iloc[rec]

    def pred(i: int) -> dict[str, Any]:
        return {"arm": arms[i], "predicted_y": round(float(mu[i]), 3), "sigma": round(float(sigma[i]), 3)}

    passport: dict[str, Any] = {
        "passport_version": PASSPORT_VERSION,
        "circuit_id": str(first["circuit_id"]),
        "family": str(first["family"]),
        "n_qubits": int(first.get("n_qubits", 0)),
        "backend": str(first.get("backend", "")),
        "calib_snapshot_id": str(first.get("calib_snapshot_id", "")),
        "run_id": str(first.get("run_id", "")),
        "model": "Stage 1 (LightGBM ensemble) + Stage 2 (ridge), leave one circuit out",
        "recommended": pred(rec),
        "runner_up": pred(run),
        "default": pred(d) if d is not None else None,
        "predicted_gain_vs_default": round(float(mu[d] - mu[rec]), 3) if d is not None else None,
        "probes": {"used": len(probes), "qpu_seconds": round(float(sum(p.get("qpu_seconds", 0) for p in probes)), 2)},
        "final_run_qpu_seconds": round(float(first["qpu_seconds"]), 2),
        "drivers": shap_drivers(stage1, g, arms[rec], default) if stage1 is not None else [],
        "recommendation": f"EXECUTE with {arms[rec]}",
    }
    if measured:
        y = g["y"].to_numpy(dtype=float)
        best = int(np.nanargmin(y))
        passport["measured"] = {
            "recommended_y": round(float(y[rec]), 3),
            "default_y": round(float(y[d]), 3) if d is not None else None,
            "oracle_arm": arms[best],
            "oracle_y": round(float(y[best]), 3),
            "regret": round(float(y[rec] - y[best]), 3),
        }
    return passport


def index_markdown(passports: Sequence[Mapping[str, Any]], source: str) -> str:
    lines = [
        "# Reliability Passports (D2.8), 48 training oracle circuits",
        "",
        f"Predictions: {source} (Stage 1 + 2, leave one circuit out). y = log10 MSE, lower is better. "
        "Regret = measured y of the recommended arm minus the best measured arm.",
        "",
        "| Circuit | Recommended | Predicted y ± σ | Default y (pred.) | Top drivers | Measured regret |",
        "|---|---|---|---|---|---|",
    ]
    for p in passports:
        r, dft = p["recommended"], p["default"] or {}
        drivers = ", ".join(x["name"] for x in p["drivers"]) or "-"
        m = p.get("measured", {})
        lines.append(
            f"| {p['circuit_id']} | `{r['arm'].replace('|', ' ')}` | {r['predicted_y']:.2f} ± {r['sigma']:.2f} | "
            f"{dft.get('predicted_y', float('nan')):.2f} | {drivers} | {m.get('regret', float('nan')):.2f} |"
        )
    reg = [p["measured"]["regret"] for p in passports if "measured" in p]
    if reg:
        lines += ["", f"Mean measured regret of the recommended arm: {np.mean(reg):.3f} decades ({len(reg)} circuits)."]
    return "\n".join(lines) + "\n"


def run_passports(
    pred_path: str, hw: Sequence[str], select_json: str, stage1_model: str | None, out: str | Path
) -> list[dict[str, Any]]:
    import pandas as pd

    pred = pd.read_parquet(pred_path)
    files: list[str] = []
    for p in hw:
        files += sorted(glob.glob(p))
    hw_rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    hw_rows = hw_rows.sort_values("timestamp").drop_duplicates(["circuit_id", "arm_id"], keep="last")
    keys = ["circuit_id", "arm_id"]
    rows = hw_rows.merge(pred[[*keys, "mu_sim", "sigma_sim", "mu_stage2_loco"]], on=keys, how="inner")
    scale = float(json.loads(Path(select_json).read_text(encoding="utf-8"))["hw_sigma_scale"])
    stage1 = None
    if stage1_model and Path(stage1_model).exists():
        from qrace.models import Stage1

        stage1 = Stage1.load(stage1_model)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    passports = []
    for _, g in rows.groupby("circuit_id", sort=True):
        p = make_passport(g, scale, stage1)
        (out / f"{p['circuit_id']}.json").write_text(json.dumps(p, indent=2), encoding="utf-8")
        passports.append(p)
    (out / "index.md").write_text(index_markdown(passports, Path(pred_path).name), encoding="utf-8")
    return passports


def add_cli(sub) -> None:
    """Register ``qrace-eval passports``."""
    sp = sub.add_parser("passports", help="D2.8: a Reliability Passport (JSON v1) for every oracle circuit")
    sp.add_argument("--pred", default="docs/cp2/select/stage2_loco_predictions.parquet")
    sp.add_argument(
        "--hw",
        nargs="+",
        default=["qpu/results/train/P2-oracle2-*.parquet", "qpu/results/train/P2-oracle1k-*.parquet"],
    )
    sp.add_argument("--select-json", default="docs/cp2/select/select.json")
    sp.add_argument("--stage1-model", default="models/stage1_lgbm.pkl")
    sp.add_argument("--out", default="docs/cp2/passports")
    sp.set_defaults(func=_cmd_passports)


def _cmd_passports(args) -> int:
    ps = run_passports(args.pred, args.hw, args.select_json, args.stage1_model, args.out)
    reg = [p["measured"]["regret"] for p in ps if "measured" in p]
    print(f"{len(ps)} passports written to {args.out}; mean measured regret {np.mean(reg):.3f}")
    print(json.dumps(ps[0], indent=2))
    return 0
