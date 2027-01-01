"""Stage 1: the simulation prior, and its evaluation (deliverable D2.4, Project Guide §8.2, §9).

What the model does
-------------------
For one circuit and one arm, the model reads the arm's features ``x`` (the ``f_*`` columns of a
QRD row: circuit size, timing, calibration, physics proxies and the arm's one-hot choices) and
predicts the score ``y = log10 MSE``. Stage 1 is an **ensemble of 5 LightGBM regressors**. Each is
trained on its own bootstrap sample of circuits (circuit bagging, 1 Jan 2027), so the members disagree
more on circuits unlike their training data; their seeds differ too. Their mean is the prediction
``mu``; their spread (standard deviation) is the uncertainty ``sigma``. To choose an arm for a
circuit, predict ``mu`` for all 24 arms and take the lowest.

How it is tested (all splits keep every row of a circuit on one side)
--------------------------------------------------------------------
* **Leave-one-family-out (LOFO)**: train on five of F1-F6, test on the sixth. Shows whether the
  model works on a kind of circuit it has never seen.
* **Leave-one-regime-out (LORO)**: train on four noise regimes, test on the fifth (a regime and its
  drift twin always go together). The circuits are also split (5 circuit folds), so a test circuit
  is new *and* its noise is new.
* **Grouped k-fold**: circuits split into k folds; for small sets such as the hardware oracle.

Circuits that must not be split across train and test are grouped first (:func:`circuit_groups`):
an F6 twin with its F4/F5 source, and circuits with an identical structure under different ids
(e.g. GHZ instances that differ only in their observables).

What is reported (:func:`evaluate`)
-----------------------------------
For every test case (one circuit under one regime): the arm each policy picks and its regret,
``y(pick) - y(oracle)``, in decades. Policies: LightGBM ensemble (Stage 1), ridge, random forest,
the physics rule B3, the best fixed arm (chosen on the training folds only) and IBM's default B1.
Mean regret with a 95 % circuit-level bootstrap CI, median, top-1 accuracy, gain over B1, and a
paired Wilcoxon test of Stage 1 against the best fixed arm (the CP2 decision gate).

Uncertainty calibration (§9.3): coverage of ``mu +- sigma`` (target 68 %) and a calibration curve,
before and after rescaling ``sigma`` by one factor. The factor is fitted on the arm-to-arm part of
the error (each case's residuals minus their mean over the 24 arms): a shift shared by every arm of a
circuit does not change which arm is picked, and Stage 3 compares arms within a circuit. The factor
for each fold is fitted on the other folds' predictions, so the "after" curve is an honest check.
Also reported: how well sigma ranks the errors (Spearman, overall and within each case) and the share
of the squared error that is such a shared shift.

Libraries: ``lightgbm`` and ``scikit-learn`` (the ``ml`` extra: ``pip install "qrace[ml]"``).
"""

from __future__ import annotations

import json
import math
import pickle
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from qrace.arms import ARMS, Arm

__all__ = [
    "LGBM_PARAMS",
    "MODEL_KINDS",
    "Stage1",
    "calibration_curve",
    "circuit_groups",
    "cross_validate",
    "evaluate",
    "feature_columns",
    "make_folds",
    "run_stage1",
]

MODEL_KINDS = ("lgbm", "ridge", "rf")
#: Fixed LightGBM settings (not tuned: tuning would need a nested split). Bagging and column
#: sampling make the 5 seeds differ, which is what gives the ensemble its spread.
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}
RF_PARAMS: dict[str, Any] = {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5}
#: 1-sigma coverage of a normal distribution.
ONE_SIGMA = 0.6827
#: Feature names that depend on the observables, not on the circuit itself (ignored when
#: looking for identical circuits under different ids).
_OBSERVABLE_DEPENDENT = ("obs", "lightcone", "readout_loss", "shots")


# --------------------------------------------------------------------------- features


def feature_columns(df) -> list[str]:
    """The model's inputs: every numeric ``f_*`` column, plus the arm's one-hot if it is missing.

    Works with any feature set (the D1.5 pilot stored an older one), so the same code runs on the
    pilot, on D2.1 and on hardware rows.
    """
    cols = [c for c in df.columns if c.startswith("f_") and _is_numeric(df[c])]
    if not cols:
        raise ValueError("no f_* feature columns")
    return sorted(cols)


def _is_numeric(series) -> bool:
    return series.dtype.kind in "biuf"


def _design(df, columns: Sequence[str]):
    """Feature matrix in a fixed column order; adds the arm one-hot when the rows lack it."""
    X = df.reindex(columns=list(columns)).astype(float)
    if not any(c.startswith("f_mitig_") for c in columns):
        arms = df["arm_id"].map(Arm.from_id)
        for layout in ("L-std", "L-na"):
            X[f"arm_{layout}"] = (arms.map(lambda a: a.layout) == layout).astype(float)
        for s in ("S0", "S1", "S2", "S3"):
            X[f"arm_{s}"] = (arms.map(lambda a: a.supp) == s).astype(float)
        for m in ("M0", "M1", "M2"):
            X[f"arm_{m}"] = (arms.map(lambda a: a.mitig) == m).astype(float)
    return X


# --------------------------------------------------------------------------- grouping


def circuit_groups(df) -> dict[str, str]:
    """``circuit_id -> group``: circuits in one group always land on the same side of a split.

    Joined into one group: an F6 twin and its source (``twin_of``), and circuits whose structure
    is identical (same values of every feature that does not depend on the observables, for the
    arm ``L-std|S0|M0`` in one reference regime).
    """
    ids = sorted(df["circuit_id"].unique())
    parent = {c: c for c in ids}

    def find(c: str) -> str:
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if "twin_of" in df.columns:
        for cid, src in df[["circuit_id", "twin_of"]].drop_duplicates().itertuples(index=False):
            if isinstance(src, str) and src and src in parent:
                union(cid, src)

    regimes = df["regime"].value_counts()
    ref = df[(df["regime"] == regimes.index[0]) & (df["arm_id"] == "L-std|S0|M0")]
    structural = [
        c for c in feature_columns(df) if not any(k in c for k in _OBSERVABLE_DEPENDENT) and c.startswith("f_")
    ]
    if structural and not ref.empty:
        first = ref.groupby("circuit_id")[structural].first()
        keys: dict[tuple, str] = {}
        for cid, row in first.iterrows():
            key = tuple(np.round(row.to_numpy(dtype=float), 9))
            if key in keys:
                union(cid, keys[key])
            else:
                keys[key] = cid
    return {c: find(c) for c in ids}


# --------------------------------------------------------------------------- folds


@dataclass(frozen=True)
class Fold:
    """One train/test split. ``train`` and ``test`` are boolean masks over the rows."""

    name: str
    train: np.ndarray
    test: np.ndarray


def _base_regime(regime: str) -> str:
    return regime.split("-")[0]


def _circuit_folds(groups: Mapping[str, str], k: int, seed: int) -> dict[str, int]:
    """Assign groups (not circuits) to k folds, at random but repeatably."""
    uniq = sorted(set(groups.values()))
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of_group = {uniq[i]: int(r % k) for r, i in enumerate(order)}
    return {c: fold_of_group[g] for c, g in groups.items()}


def make_folds(df, scheme: str, k: int = 5, seed: int = 2026) -> list[Fold]:
    """Train/test splits for ``scheme`` in {"lofo", "loro", "kfold"} (see module docstring).

    Rows of a circuit's group never appear on both sides. Groups that span two families (an F6
    twin and its source) are kept out of training whenever any of their circuits is tested.
    """
    groups = circuit_groups(df)
    group = df["circuit_id"].map(groups).to_numpy()
    folds: list[Fold] = []
    if scheme == "lofo":
        families = sorted(f for f in df["family"].unique() if f in {"F1", "F2", "F3", "F4", "F5", "F6"})
        if len(families) < 2:
            raise ValueError("leave-one-family-out needs at least two of F1-F6")
        for fam in families:
            test = (df["family"] == fam).to_numpy()
            test_groups = set(group[test])
            train = ~test & ~np.isin(group, list(test_groups))
            folds.append(Fold(f"lofo-{fam}", train, test))
    elif scheme == "loro":
        base = df["regime"].map(_base_regime).to_numpy()
        bases = sorted(set(base) - {"hw"})
        if len(bases) < 2:
            raise ValueError("leave-one-regime-out needs at least two simulated regimes")
        cfold = df["circuit_id"].map(_circuit_folds(groups, k, seed)).to_numpy()
        for r in bases:
            for f in range(k):
                test = (base == r) & (cfold == f)
                train = (base != r) & (cfold != f)
                if test.any() and train.any():
                    folds.append(Fold(f"loro-{r}-c{f}", train, test))
    elif scheme == "kfold":
        cfold = df["circuit_id"].map(_circuit_folds(groups, k, seed)).to_numpy()
        for f in range(k):
            test = cfold == f
            if test.any():
                folds.append(Fold(f"kfold-{f}", ~test, test))
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    return folds


# --------------------------------------------------------------------------- models


@dataclass
class Stage1:
    """The Stage-1 model: ``kind`` "lgbm" (ensemble), "ridge" or "rf". ``fit`` then ``predict``.

    ``predict`` returns ``(mu, sigma)``. ``sigma`` is the ensemble spread times
    ``sigma_scale`` (1 until :meth:`set_sigma_scale` is called); NaN for ridge and random forest.
    """

    kind: str = "lgbm"
    n_seeds: int = 5
    seed: int = 2026
    params: dict[str, Any] = field(default_factory=dict)
    sigma_scale: float = 1.0
    circuit_bagging: bool = True
    columns: list[str] = field(default_factory=list)
    _members: list[Any] = field(default_factory=list, repr=False)

    def fit(self, df) -> Stage1:
        """Train on QRD rows (every arm of every training circuit)."""
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"kind must be one of {MODEL_KINDS}")
        if not self.columns:
            self.columns = feature_columns(df)
        X = _design(df, self.columns)
        y = df["y"].to_numpy(dtype=float)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        self._members = []
        if self.kind == "lgbm":
            from lightgbm import LGBMRegressor

            groups = None
            if self.circuit_bagging and self.n_seeds > 1 and "circuit_id" in df.columns:
                gmap = circuit_groups(df) if "regime" in df.columns else {c: c for c in df["circuit_id"].unique()}
                groups = df["circuit_id"].map(gmap).to_numpy()[ok]
                names = np.unique(groups)
            for s in range(self.n_seeds):
                m = LGBMRegressor(**{**LGBM_PARAMS, **self.params, "random_state": self.seed + s})
                if groups is None:
                    m.fit(X, y)
                else:  # bootstrap over circuit groups: weight = how often the group was drawn
                    rng = np.random.default_rng(self.seed + 1000 + s)
                    counts = dict(
                        zip(
                            names,
                            np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)),
                            strict=True,
                        )
                    )
                    w = np.array([counts[g] for g in groups], dtype=float)
                    keep = w > 0
                    m.fit(X[keep], y[keep], sample_weight=w[keep])
                self._members.append(m)
        else:
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import RidgeCV
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            if self.kind == "ridge":
                m = make_pipeline(
                    SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))
                )
            else:
                m = make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestRegressor(**{**RF_PARAMS, **self.params, "random_state": self.seed, "n_jobs": -1}),
                )
            m.fit(X, y)
            self._members.append(m)
        return self

    def predict(self, df) -> tuple[np.ndarray, np.ndarray]:
        """``mu`` and ``sigma`` for every row of ``df``."""
        if not self._members:
            raise RuntimeError("fit the model first")
        X = _design(df, self.columns)
        preds = np.vstack([m.predict(X) for m in self._members])
        mu = preds.mean(axis=0)
        if self.kind == "lgbm" and len(self._members) > 1:
            sigma = preds.std(axis=0, ddof=1) * self.sigma_scale
        else:
            sigma = np.full(len(mu), np.nan)
        return mu, sigma

    def set_sigma_scale(self, z_abs: np.ndarray) -> float:
        """Rescale sigma so that 68 % of ``|y - mu| / sigma`` (unscaled) fall within 1 (§9.3)."""
        z_abs = np.asarray(z_abs, dtype=float)
        z_abs = z_abs[np.isfinite(z_abs)]
        self.sigma_scale = float(np.quantile(z_abs, ONE_SIGMA)) if len(z_abs) else 1.0
        return self.sigma_scale

    def pick(self, rows) -> str:
        """The arm with the lowest predicted ``y`` among ``rows`` (all arms of one circuit)."""
        mu, _ = self.predict(rows)
        return str(rows["arm_id"].to_numpy()[int(np.argmin(mu))])

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> Stage1:
        obj = pickle.loads(Path(path).read_bytes())
        if not isinstance(obj, Stage1):
            raise TypeError("not a Stage1 model")
        return obj


# --------------------------------------------------------------------------- cross-validation


def cross_validate(
    df,
    scheme: str,
    kinds: Iterable[str] = MODEL_KINDS,
    n_seeds: int = 5,
    k: int = 5,
    seed: int = 2026,
    params: Mapping[str, Mapping[str, Any]] | None = None,
    progress: bool = False,
    circuit_bagging: bool = True,
):
    """Out-of-fold predictions: every row is predicted by a model that never saw its circuit.

    Returns a copy of the test rows with columns ``fold``, ``mu_<kind>`` and, for "lgbm",
    ``sigma_lgbm`` (raw spread) and ``best_fixed`` (the best fixed arm of that fold's training data).
    """
    import pandas as pd

    kinds = list(kinds)
    params = params or {}
    columns = feature_columns(df)
    parts = []
    for fold in make_folds(df, scheme, k=k, seed=seed):
        train, test = df[fold.train], df[fold.test].copy()
        if train.empty or test.empty:
            continue
        test["fold"] = fold.name
        test["best_fixed"] = _best_fixed_arm(train)
        for kind in kinds:
            model = Stage1(
                kind=kind,
                n_seeds=n_seeds,
                seed=seed,
                params=dict(params.get(kind, {})),
                columns=columns,
                circuit_bagging=circuit_bagging,
            )
            mu, sigma = model.fit(train).predict(test)
            test[f"mu_{kind}"] = mu
            if kind == "lgbm":
                test["sigma_lgbm"] = sigma
        parts.append(test)
        if progress:
            print(f"  {fold.name}: train {fold.train.sum()} rows, test {fold.test.sum()} rows", flush=True)
    if not parts:
        raise ValueError("no usable folds")
    return pd.concat(parts)


def _best_fixed_arm(train) -> str:
    """The arm with the lowest mean regret over the training cases (circuit x regime)."""
    table = train.pivot_table(index=["circuit_id", "regime"], columns="arm_id", values="y", aggfunc="mean")
    table = table.dropna(axis=0, how="any")
    if table.empty:
        return "L-std|S0|M1"
    regret = table.sub(table.min(axis=1), axis=0)
    return str(regret.mean(axis=0).idxmin())


# --------------------------------------------------------------------------- evaluation


def _cases(pred, kinds: Sequence[str]):
    """One row per test case (circuit x regime) with each policy's pick, ``y`` and regret."""
    import pandas as pd

    from qrace.baselines import B1_ARM, b3_pick

    rows = []
    for (cid, regime), g in pred.groupby(["circuit_id", "regime"], sort=True):
        if g["arm_id"].nunique() < len(ARMS):
            continue  # an oracle needs every arm
        ys = g.groupby("arm_id")["y"].mean()
        oracle_arm = str(ys.idxmin())
        row: dict[str, Any] = {
            "circuit_id": cid,
            "regime": regime,
            "family": g["family"].iloc[0],
            "fold": g["fold"].iloc[0],
            "oracle_arm": oracle_arm,
            "oracle_y": float(ys.min()),
        }
        first = g.groupby("arm_id").first()
        picks = {kind: str(first[f"mu_{kind}"].idxmin()) for kind in kinds}
        picks["best_fixed"] = str(first["best_fixed"].iloc[0])
        picks["B1"] = B1_ARM
        try:
            picks["B3"] = b3_pick({a: r.to_dict() for a, r in first.iterrows()})
        except KeyError:
            picks["B3"] = None  # the rows lack B3's features (e.g. the D1.5 pilot)
        for name, arm in picks.items():
            y = float(ys[arm]) if arm is not None else math.nan
            row[f"{name}_arm"] = arm
            row[f"{name}_regret"] = y - row["oracle_y"]
        rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap_ci(per_circuit: np.ndarray, n_boot: int, rng) -> list[float]:
    idx = rng.integers(0, len(per_circuit), size=(n_boot, len(per_circuit)))
    boot = per_circuit[idx].mean(axis=1)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def calibration_curve(z_abs: np.ndarray, levels: Sequence[float] = (0.2, 0.4, 0.6, 0.6827, 0.8, 0.9, 0.95)):
    """Observed share of ``|y - mu| <= z_p * sigma`` for nominal levels p (normal quantiles)."""
    from scipy.stats import norm

    z_abs = np.asarray(z_abs, dtype=float)
    z_abs = z_abs[np.isfinite(z_abs)]
    out = []
    for p in levels:
        zp = float(norm.ppf(0.5 + p / 2))
        out.append({"nominal": float(p), "observed": float(np.mean(z_abs <= zp)) if len(z_abs) else math.nan})
    return out


def _within_residuals(pred) -> np.ndarray:
    """Arm-to-arm part of the error: each case's ``y - mu`` minus its mean over the case's arms."""
    r = (pred["y"] - pred["mu_lgbm"]).to_numpy(dtype=float)
    key = pred["circuit_id"].astype(str) + "|" + pred["regime"].astype(str)
    shift = pred.assign(_r=r).groupby(key.to_numpy())["_r"].transform("mean").to_numpy()
    return r - shift


def sigma_quality(pred) -> dict[str, Any]:
    """How well sigma follows the error: Spearman overall and within cases, and the shared-shift share."""
    from scipy.stats import spearmanr

    r = (pred["y"] - pred["mu_lgbm"]).to_numpy(dtype=float)
    e = _within_residuals(pred)
    sig = pred["sigma_lgbm"].to_numpy(dtype=float)
    ok = np.isfinite(r) & np.isfinite(sig)
    overall = float(spearmanr(sig[ok], np.abs(r[ok])).statistic) if ok.sum() > 2 else math.nan
    key = (pred["circuit_id"].astype(str) + "|" + pred["regime"].astype(str)).to_numpy()
    within = []
    for k in np.unique(key):
        m = (key == k) & ok
        if m.sum() > 3 and np.ptp(sig[m]) > 0 and np.ptp(e[m]) > 0:
            within.append(spearmanr(sig[m], np.abs(e[m])).statistic)
    total = float(np.mean(r[ok] ** 2))
    return {
        "spearman_sigma_abs_error": overall,
        "spearman_within_case_mean": float(np.nanmean(within)) if within else math.nan,
        "shared_shift_share": float(1 - np.mean(e[ok] ** 2) / total) if total > 0 else math.nan,
    }


def _calibration(pred) -> dict[str, Any]:
    """Coverage before and after rescaling sigma; each fold's factor comes from the other folds.

    Coverage and the factor use the arm-to-arm residuals (:func:`_within_residuals`); the coverage
    of the raw residuals is reported too.
    """
    sigma = pred["sigma_lgbm"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        z_raw = np.abs(_within_residuals(pred)) / sigma
        z_level = (pred["y"] - pred["mu_lgbm"]).abs().to_numpy() / sigma
    folds = pred["fold"].to_numpy()
    z_cal = np.full(len(z_raw), np.nan)
    scales = {}
    for f in np.unique(folds):
        other = z_raw[(folds != f) & np.isfinite(z_raw)]
        s = float(np.quantile(other, ONE_SIGMA)) if len(other) else 1.0
        scales[str(f)] = s
        z_cal[folds == f] = z_raw[folds == f] / s
    all_finite = z_raw[np.isfinite(z_raw)]
    level = z_level[np.isfinite(z_level)]
    return {
        "residuals": "within-case (arm-to-arm)",
        "coverage_1sigma_raw": float(np.mean(all_finite <= 1.0)) if len(all_finite) else math.nan,
        "coverage_1sigma_rescaled": float(np.mean(z_cal[np.isfinite(z_cal)] <= 1.0)),
        "sigma_scale_all_folds": float(np.quantile(all_finite, ONE_SIGMA)) if len(all_finite) else math.nan,
        "sigma_scale_per_fold": scales,
        "sigma_scale_level_residuals": float(np.quantile(level, ONE_SIGMA)) if len(level) else math.nan,
        "curve_raw": calibration_curve(z_raw),
        "curve_rescaled": calibration_curve(z_cal),
        "quality": sigma_quality(pred),
    }


def evaluate(pred, kinds: Sequence[str] = MODEL_KINDS, n_boot: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    """Regret of every policy on the out-of-fold predictions (see module docstring)."""
    from scipy.stats import wilcoxon

    cases = _cases(pred, kinds)
    if cases.empty:
        raise ValueError("no complete test case (circuit x regime with all 24 arms)")
    rng = np.random.default_rng(seed)
    policies = [*kinds, "B3", "best_fixed", "B1"]
    out: dict[str, Any] = {
        "n_cases": len(cases),
        "n_circuits": int(cases["circuit_id"].nunique()),
        "regimes": sorted(cases["regime"].unique()),
        "folds": sorted(cases["fold"].unique()),
        "n_boot": n_boot,
        "policies": {},
    }
    per_circuit = cases.groupby("circuit_id")
    for name in policies:
        regret = cases[f"{name}_regret"].to_numpy(dtype=float)
        if np.all(np.isnan(regret)):
            out["policies"][name] = {"available": False}
            continue
        circ = per_circuit[f"{name}_regret"].mean().to_numpy(dtype=float)
        gain = (cases["B1_regret"] - cases[f"{name}_regret"]).to_numpy(dtype=float)
        out["policies"][name] = {
            "available": True,
            "regret_mean": float(np.nanmean(regret)),
            "regret_median": float(np.nanmedian(regret)),
            "regret_ci95": _bootstrap_ci(circ, n_boot, rng),
            "top1": float(np.mean(cases[f"{name}_arm"] == cases["oracle_arm"])),
            "gain_vs_b1_mean": float(np.nanmean(gain)),
        }
    # CP2 decision gate: Stage 1 vs the best fixed arm, paired per circuit.
    if "lgbm" in kinds:
        a = per_circuit["lgbm_regret"].mean().to_numpy(dtype=float)
        b = per_circuit["best_fixed_regret"].mean().to_numpy(dtype=float)
        diff = a - b
        test = {"n_circuits": int(len(diff)), "mean_difference": float(diff.mean())}
        test["difference_ci95"] = _bootstrap_ci(diff, n_boot, rng)
        if np.any(diff != 0):
            test["wilcoxon_p_two_sided"] = float(wilcoxon(a, b).pvalue)
        else:
            test["wilcoxon_p_two_sided"] = 1.0
        test["stage1_better"] = bool(test["difference_ci95"][1] < 0)
        out["stage1_vs_best_fixed"] = test
        if pred["sigma_lgbm"].notna().any():
            out["calibration"] = _calibration(pred)
    by_family = cases.groupby("family")[[f"{p}_regret" for p in ("lgbm", "best_fixed", "B1") if p in policies]].mean()
    out["mean_regret_by_family"] = {f: {k: float(v) for k, v in r.items()} for f, r in by_family.iterrows()}
    return out


# --------------------------------------------------------------------------- report


_LABELS = {
    "lgbm": "Stage 1: LightGBM ensemble (B6)",
    "ridge": "Ridge regression",
    "rf": "Random forest",
    "B3": "B3 physics rule",
    "best_fixed": "Best fixed arm (chosen on training folds)",
    "B1": "B1 IBM default",
}


def summary_markdown(res: Mapping[str, Any], scheme: str, source: str) -> str:
    title = {"lofo": "leave-one-family-out", "loro": "leave-one-regime-out", "kfold": "grouped k-fold"}[scheme]
    lines = [
        f"# Stage 1, {title}",
        "",
        f"Source: `{source}`. {res['n_cases']} test cases (circuit x regime), {res['n_circuits']} circuits, "
        f"regimes {', '.join(res['regimes'])}, {len(res['folds'])} folds. Regret in decades of MSE "
        "(0 = the case's best arm); every pick is made by a model that never saw the circuit.",
        "",
        "| Policy | Mean regret [95% CI] | Median | Top-1 | Gain vs B1 |",
        "|---|---|---|---|---|",
    ]
    for name, s in res["policies"].items():
        if not s["available"]:
            lines.append(f"| {_LABELS.get(name, name)} | not available for these rows | | | |")
            continue
        lo, hi = s["regret_ci95"]
        lines.append(
            f"| {_LABELS.get(name, name)} | {s['regret_mean']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{s['regret_median']:.3f} | {100 * s['top1']:.0f}% | {s['gain_vs_b1_mean']:+.3f} |"
        )
    t = res.get("stage1_vs_best_fixed")
    if t:
        lo, hi = t["difference_ci95"]
        verdict = (
            "Stage 1 beats the best fixed arm (CI of the difference below 0)."
            if t["stage1_better"]
            else "Stage 1 does not clearly beat the best fixed arm (CI of the difference includes 0 or is above)."
        )
        lines += [
            "",
            f"**Stage 1 minus best fixed arm**, per circuit: {t['mean_difference']:+.3f} [{lo:.3f}, {hi:.3f}] decades, "
            f"Wilcoxon p = {t['wilcoxon_p_two_sided']:.3g} (n = {t['n_circuits']}). {verdict}",
        ]
    c = res.get("calibration")
    if c:
        lines += [
            "",
            f"**Uncertainty**: {100 * c['coverage_1sigma_raw']:.0f}% of true values lie within mu +- sigma "
            f"(target 68%); after rescaling sigma by about {c['sigma_scale_all_folds']:.2f} "
            f"(factor fitted on the other folds): {100 * c['coverage_1sigma_rescaled']:.0f}%. "
            "Residuals: arm-to-arm part (each case's mean removed).",
        ]
        q = c.get("quality")
        if q:
            lines += [
                "",
                "**Does sigma follow the error?** Spearman(sigma, |error|) overall "
                f"{q['spearman_sigma_abs_error']:.2f}; "
                f"within one case (arms of one circuit) {q['spearman_within_case_mean']:.2f} on average. "
                f"Share of the squared error that is a shift shared by all arms of a case: "
                f"{100 * q['shared_shift_share']:.0f}%.",
            ]
    cmp = res.get("comparison")
    if cmp:
        lines += [
            "",
            f"**Before vs after the sigma changes** (before: `{cmp['source']}`)",
            "",
            "| | before | after |",
            "|---|---|---|",
        ]
        for key, label in (
            ("regret_mean", "Stage 1 mean regret"),
            ("spearman_sigma_abs_error", "Spearman(sigma, |error|), overall"),
            ("spearman_within_case_mean", "Spearman within a case"),
            ("sigma_scale", "sigma factor (arm-to-arm)"),
        ):
            lines.append(f"| {label} | {cmp['before'][key]:.3f} | {cmp['after'][key]:.3f} |")
    lines += ["", f"Bootstrap: {res['n_boot']} circuit-level resamples."]
    return "\n".join(lines) + "\n"


def plot_calibration(res: Mapping[str, Any], path: str | Path, title: str) -> Path | None:
    """Calibration curve (nominal vs observed coverage), raw and rescaled; writes PNG."""
    c = res.get("calibration")
    if not c:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=150)
    ax.plot([0, 1], [0, 1], color="#9a9a9a", linewidth=1, linestyle="--", label="ideal")
    for key, label, color in (("curve_raw", "ensemble spread", "#9dc8f7"), ("curve_rescaled", "rescaled", "#1757ac")):
        xs = [p["nominal"] for p in c[key]]
        ys = [p["observed"] for p in c[key]]
        ax.plot(xs, ys, marker="o", color=color, label=label)
    ax.set_xlabel("nominal coverage of mu +- z sigma")
    ax.set_ylabel("observed coverage")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out = Path(path).with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _sigma_summary(pred) -> dict[str, float]:
    q = sigma_quality(pred)
    sig = pred["sigma_lgbm"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs(_within_residuals(pred)) / sig
    z = z[np.isfinite(z)]
    regret = _cases(pred, ["lgbm"])["lgbm_regret"].mean()
    return {
        "regret_mean": float(regret),
        "spearman_sigma_abs_error": q["spearman_sigma_abs_error"],
        "spearman_within_case_mean": q["spearman_within_case_mean"],
        "sigma_scale": float(np.quantile(z, ONE_SIGMA)) if len(z) else math.nan,
    }


def _compare(path: str, pred, res) -> dict[str, Any]:
    """Regret and sigma quality of an earlier prediction file next to the new one (same rows)."""
    import pandas as pd

    old = pd.read_parquet(path)
    keys = ["circuit_id", "regime", "arm_id"]
    old = old.merge(pred[keys], on=keys, how="inner")
    return {"source": str(path), "before": _sigma_summary(old), "after": _sigma_summary(pred)}


def run_stage1(
    data: str,
    scheme: str,
    out: str | Path,
    kinds: Sequence[str] = MODEL_KINDS,
    n_seeds: int = 5,
    k: int = 5,
    n_boot: int = 10_000,
    regimes: Sequence[str] | None = None,
    seed: int = 2026,
    circuit_bagging: bool = True,
    compare: str | None = None,
) -> dict[str, Any]:
    """Load rows, cross-validate, evaluate; write ``stage1_<scheme>.json/.md``, predictions and the curve.

    ``compare``: an earlier ``stage1_<scheme>_predictions.parquet``; its regret and sigma quality are
    put next to the new ones in the report.
    """
    from qrace.data import load_dataset

    df = load_dataset(data)
    if regimes:
        df = df[df["regime"].isin(list(regimes))]
    df = df.reset_index(drop=True)
    pred = cross_validate(
        df, scheme, kinds=kinds, n_seeds=n_seeds, k=k, seed=seed, progress=True, circuit_bagging=circuit_bagging
    )
    res = evaluate(pred, kinds=kinds, n_boot=n_boot, seed=seed)
    res.update(
        {
            "scheme": scheme,
            "kinds": list(kinds),
            "n_seeds": n_seeds,
            "circuit_bagging": circuit_bagging,
            "features": feature_columns(df),
        }
    )
    if compare and "lgbm" in kinds:
        res["comparison"] = _compare(compare, pred, res)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keep = ["circuit_id", "family", "regime", "arm_id", "y", "fold", "best_fixed"]
    keep += [c for c in pred.columns if c.startswith(("mu_", "sigma_"))]
    pred[keep].to_parquet(out / f"stage1_{scheme}_predictions.parquet", index=False)
    (out / f"stage1_{scheme}.json").write_text(json.dumps(res, indent=2))
    (out / f"stage1_{scheme}.md").write_text(summary_markdown(res, scheme, data))
    plot_calibration(res, out / f"calibration_{scheme}", f"Stage 1 uncertainty ({scheme})")
    return res


def add_cli(sub) -> None:
    """Register ``qrace-eval stage1`` on the ``qrace-eval`` sub-parsers."""
    sp = sub.add_parser("stage1", help="D2.4: Stage-1 model, cross-validated regret and uncertainty calibration")
    sp.add_argument("--data", required=True, help="QRD Parquet file or dataset directory")
    sp.add_argument("--scheme", default="lofo", choices=["lofo", "loro", "kfold"])
    sp.add_argument("--models", default=",".join(MODEL_KINDS), help="comma-separated: lgbm,ridge,rf")
    sp.add_argument("--regimes", default="", help="comma-separated regimes to use (default: all in the data)")
    sp.add_argument("--n-seeds", type=int, default=5)
    sp.add_argument("--k", type=int, default=5, help="circuit folds (loro, kfold)")
    sp.add_argument("--n-boot", type=int, default=10_000)
    sp.add_argument("--out", default="docs/cp2/stage1")
    sp.add_argument("--no-circuit-bagging", action="store_true", help="old ensemble: every member sees every circuit")
    sp.add_argument("--compare", default="", help="earlier stage1_<scheme>_predictions.parquet to compare with")
    sp.set_defaults(func=_cmd_stage1)


def _cmd_stage1(args) -> int:
    kinds = [k for k in args.models.split(",") if k]
    regimes = [r for r in args.regimes.split(",") if r] or None
    res = run_stage1(
        args.data,
        args.scheme,
        args.out,
        kinds,
        args.n_seeds,
        args.k,
        args.n_boot,
        regimes,
        circuit_bagging=not args.no_circuit_bagging,
        compare=args.compare or None,
    )
    brief = {k: round(v["regret_mean"], 3) for k, v in res["policies"].items() if v["available"]}
    out = {"n_cases": res["n_cases"], "mean_regret": brief}
    if "calibration" in res:
        out["sigma"] = {k: round(v, 3) for k, v in res["calibration"]["quality"].items()}
        out["sigma_factor"] = round(res["calibration"]["sigma_scale_all_folds"], 2)
    if "comparison" in res:
        out["before_vs_after"] = {
            k: [round(res["comparison"]["before"][k], 3), round(res["comparison"]["after"][k], 3)]
            for k in res["comparison"]["after"]
        }
    print(json.dumps(out, indent=2))
    return 0
