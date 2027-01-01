"""D2.5: Stage 2 (hardware correction) and Stage 3 (budgeted selection with twin probes).

Stage 2 (Project Guide §9, PREREGISTRATION §3)
    ``y_hw ≈ mu_sim(x) + g(x)``: ``mu_sim`` is the Stage-1 prediction, ``g`` a ridge model on the
    eight inputs in :data:`STAGE2_FEATURES` (Stage-1 prediction, mitigation and suppression one-hots,
    ESP, idle fraction), fitted on the hardware oracle rows. The hardware uncertainty is the Stage-1
    spread times one factor chosen so that 68 % of the leave-one-circuit-out arm-to-arm errors (each
    circuit's mean error removed) fall within ``mu ± sigma`` (the §9.3 rule, applied to hardware).

Stage 3 (Project Guide §9.2)
    Confidence-bound elimination: arms whose ``mu - beta*sigma`` is below the best ``mu + beta*sigma``
    form the shortlist; while more than one arm is left and fewer than ``b`` probes were used, the
    most optimistic shortlisted arm that has not been probed yet is probed on its twin. A probe
    (1) is added as one more row to the Stage-2 ridge, which is refitted, and (2) moves that arm's
    prediction towards the twin result, weighted by the two uncertainties (normal-normal update). The
    final arm is the shortlisted arm with the lowest prediction.

Tuning (PREREGISTRATION §5.3)
    Stage 3 is replayed offline on the training oracle circuits that have twin measurements: the
    ISA-twin run (twin rows ``twin_kind == "isa"``, ``twin_of`` = source circuit) and the Clifford
    oracle circuits (F1, F2, F6), whose probe value is a pseudo-replicate drawn from the measured
    estimate and standard error. Stage 2 is refitted leave-one-circuit-out. Grid
    ``beta in {0, 0.5, 1, 1.5, 2, 3}``, ``b in {0, 1, 2, 3}``; chosen: the largest mean equal-time
    adjusted gain over B1 (§7.2); ties go to the smaller ``b``, then the smaller ``beta``.

CLI: ``qrace-eval select`` (writes ``select.json``, ``select.md``, the validation plot, the
leave-one-circuit-out predictions and ``models/stage2.pkl``).
"""

from __future__ import annotations

import glob
import json
import pickle
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from qrace.data import MSE_CAP, MSE_FLOOR

#: The eight Stage-2 inputs (chosen 31 Dec 2026). ``mu_sim`` is the Stage-1 prediction.
STAGE2_FEATURES: tuple[str, ...] = (
    "mu_sim",
    "f_mitig_M1",
    "f_mitig_M2",
    "f_supp_S1",
    "f_supp_S2",
    "f_supp_S3",
    "f_esp",
    "f_idle_fraction",
)
GRID_BETA: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
GRID_B: tuple[int, ...] = (0, 1, 2, 3)
B1_ARM = "L-std|S0|M1"
#: Families whose circuits are Clifford: the twin is the circuit itself.
CLIFFORD_FAMILIES: tuple[str, ...] = ("F1", "F2", "F6")
RIDGE_ALPHAS = np.logspace(-3, 3, 13)
ONE_SIGMA = 0.6827
_SIGMA_FLOOR = 1e-6


# --------------------------------------------------------------------------- y from estimates


def y_value(estimate, std_err, ideal, rng: np.random.Generator | None = None) -> float:
    """``y = log10(mean squared error)``, floored and capped as in the dataset.

    With ``rng``, the estimate is first replaced by a pseudo-replicate ``N(estimate, std_err^2)``.
    """
    est = np.asarray(estimate, dtype=float)
    if rng is not None:
        se = np.nan_to_num(np.asarray(std_err, dtype=float), nan=0.0, posinf=0.0)
        est = est + se * rng.standard_normal(est.shape)
    if not np.all(np.isfinite(est)):
        return float(np.log10(MSE_CAP))
    mse = float(np.mean((est - np.asarray(ideal, dtype=float)) ** 2))
    return float(np.log10(np.clip(mse, MSE_FLOOR, MSE_CAP)))


def y_std_err(estimate, std_err, ideal, n: int = 200, seed: int = 0) -> float:
    """Standard error of ``y`` from shot noise (spread of ``y`` over ``n`` pseudo-replicates)."""
    rng = np.random.default_rng(seed)
    draws = [y_value(estimate, std_err, ideal, rng) for _ in range(n)]
    return float(np.std(draws, ddof=1))


def y_equal_time(estimate, std_err, ideal, r: float) -> float:
    """A baseline's ``y`` credited with ``r`` times its QPU time (PREREGISTRATION §7.2).

    Per observable ``(estimate - ideal)^2 - (1 - 1/r) * std_err^2`` (bias kept, variance divided
    by ``r``), then averaged, floored and capped exactly as ``y``.
    """
    est = np.asarray(estimate, dtype=float)
    se = np.nan_to_num(np.asarray(std_err, dtype=float), nan=0.0, posinf=0.0)
    if not np.all(np.isfinite(est)):
        return float(np.log10(MSE_CAP))
    sq = (est - np.asarray(ideal, dtype=float)) ** 2 - (1.0 - 1.0 / r) * se**2
    return float(np.log10(np.clip(float(np.mean(sq)), MSE_FLOOR, MSE_CAP)))


# --------------------------------------------------------------------------- Stage 2


class _Ridge:
    """Ridge on standardized inputs (numpy only, so refits after each probe are fast)."""

    def __init__(self, alpha: float | None = None):
        self.alpha = alpha
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_ = 0.0

    def fit(self, X: np.ndarray, t: np.ndarray) -> _Ridge:
        self.mean_ = np.nanmean(X, axis=0)
        self.mean_ = np.where(np.isfinite(self.mean_), self.mean_, 0.0)
        self.scale_ = np.nanstd(X, axis=0)
        self.scale_ = np.where(np.isfinite(self.scale_) & (self.scale_ > 0), self.scale_, 1.0)
        Z = self._z(X)
        self.intercept_ = float(np.mean(t))
        tc = t - self.intercept_
        if self.alpha is None:
            self.alpha = _loo_alpha(Z, tc)
        p = Z.shape[1]
        self.coef_ = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(p), Z.T @ tc)
        return self

    def _z(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean_) / self.scale_
        return np.where(np.isfinite(Z), Z, 0.0)  # missing input -> training mean

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept_ + self._z(X) @ self.coef_


def _loo_alpha(Z: np.ndarray, t: np.ndarray) -> float:
    """The ridge penalty with the smallest exact leave-one-row-out error."""
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    Ut = U.T @ t
    best, best_err = float(RIDGE_ALPHAS[0]), np.inf
    for a in RIDGE_ALPHAS:
        d = s**2 / (s**2 + a)
        fit = U @ (d * Ut)
        h = np.einsum("ij,j,ij->i", U, d, U)
        err = float(np.mean(((t - fit) / np.clip(1 - h, 1e-9, None)) ** 2))
        if err < best_err:
            best, best_err = float(a), err
    return best


@dataclass
class Stage2:
    """Stage-2 hardware correction on top of a Stage-1 model.

    Call :meth:`prepare` once on hardware rows (adds ``mu_sim`` and ``sigma_sim`` from Stage 1),
    then :meth:`fit` and :meth:`predict`. ``hw_sigma_scale`` multiplies the Stage-1 sigma.
    """

    features: tuple[str, ...] = STAGE2_FEATURES
    alpha: float | None = None
    hw_sigma_scale: float = 1.0
    ridge: _Ridge | None = field(default=None, repr=False)

    @staticmethod
    def prepare(rows, stage1) -> Any:
        """Copy of ``rows`` with Stage-1 ``mu_sim`` and ``sigma_sim`` columns."""
        out = rows.copy()
        mu, sigma = stage1.predict(out)
        out["mu_sim"] = mu
        out["sigma_sim"] = np.where(np.isfinite(sigma), sigma, np.nan)
        return out

    def _X(self, rows) -> np.ndarray:
        return rows.reindex(columns=list(self.features)).to_numpy(dtype=float)

    def fit(self, rows, extra_X: np.ndarray | None = None, extra_y: np.ndarray | None = None) -> Stage2:
        """Fit ``g`` on prepared hardware rows (plus optional probe rows given as inputs and y)."""
        X = self._X(rows)
        t = rows["y"].to_numpy(dtype=float) - rows["mu_sim"].to_numpy(dtype=float)
        if extra_X is not None and len(extra_X):
            X = np.vstack([X, extra_X])
            t = np.concatenate([t, np.asarray(extra_y, dtype=float) - extra_X[:, 0]])
        ok = np.isfinite(t)
        self.ridge = _Ridge(self.alpha).fit(X[ok], t[ok])
        self.alpha = self.ridge.alpha
        return self

    def refit_with(self, rows, extra_X: np.ndarray, extra_y: np.ndarray) -> Stage2:
        """A copy refitted with probe rows added; the penalty and sigma factor stay fixed."""
        new = Stage2(self.features, self.alpha, self.hw_sigma_scale)
        return new.fit(rows, extra_X, extra_y)

    def predict(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """Hardware ``mu`` and ``sigma`` for prepared rows."""
        if self.ridge is None:
            raise RuntimeError("fit Stage 2 first")
        mu = rows["mu_sim"].to_numpy(dtype=float) + self.ridge.predict(self._X(rows))
        sigma = np.clip(rows["sigma_sim"].to_numpy(dtype=float) * self.hw_sigma_scale, _SIGMA_FLOOR, None)
        return mu, np.where(np.isfinite(sigma), sigma, _SIGMA_FLOOR)

    def coefficients(self) -> dict[str, float]:
        """Ridge weights per standardized input, and the intercept."""
        out = {f: float(c) for f, c in zip(self.features, self.ridge.coef_, strict=True)}
        out["intercept"] = float(self.ridge.intercept_)
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: str | Path) -> Stage2:
        obj = pickle.loads(Path(path).read_bytes())
        if not isinstance(obj, Stage2):
            raise TypeError("not a Stage2 model")
        return obj


def hardware_groups(rows) -> dict[str, str]:
    """``circuit_id -> group`` for hardware rows (twins with their source; identical structures)."""
    from qrace.models import circuit_groups

    return circuit_groups(rows)


def loco_predictions(rows, groups: Mapping[str, str], features: Sequence[str] = STAGE2_FEATURES):
    """Leave-one-circuit-out Stage-2 ``mu`` for every prepared row (the circuit's group is left out)."""
    mu = np.full(len(rows), np.nan)
    g = rows["circuit_id"].map(groups).to_numpy()
    for grp in np.unique(g):
        test = g == grp
        s2 = Stage2(tuple(features)).fit(rows[~test])
        mu[test] = s2.predict(rows[test])[0]
    return mu


def hw_sigma_factor(rows, mu_loco: np.ndarray) -> float:
    """Factor on the Stage-1 sigma so that 68 % of the arm-to-arm errors fall within one sigma.

    Arm-to-arm error: ``y - mu_loco`` minus its mean over the circuit's arms. A shift shared by all
    arms of a circuit does not change which arm is picked (decided 1 Jan 2027, with Stage 1).
    """
    r = rows["y"].to_numpy(dtype=float) - mu_loco
    shift = rows.assign(_r=r).groupby("circuit_id")["_r"].transform("mean").to_numpy()
    sig = rows["sigma_sim"].to_numpy(dtype=float)
    z = np.abs(r - shift) / np.clip(sig, _SIGMA_FLOOR, None)
    z = z[np.isfinite(z)]
    return float(np.quantile(z, ONE_SIGMA)) if len(z) else 1.0


def fit_stage2(rows, features: Sequence[str] = STAGE2_FEATURES, groups: Mapping[str, str] | None = None):
    """Stage 2 on all prepared rows, with its sigma factor from leave-one-circuit-out errors."""
    groups = groups or hardware_groups(rows)
    mu_loco = loco_predictions(rows, groups, features)
    s2 = Stage2(tuple(features)).fit(rows)
    s2.hw_sigma_scale = hw_sigma_factor(rows, mu_loco)
    return s2, mu_loco


# --------------------------------------------------------------------------- Stage 3


@dataclass
class Selection:
    arm: str
    probed: list[str]
    shortlist0: list[str]


def shortlist(mu: np.ndarray, sigma: np.ndarray, beta: float) -> np.ndarray:
    """Indices of arms that could still be best: ``mu - beta*sigma <= min(mu + beta*sigma)``."""
    best_ucb = np.min(mu + beta * sigma)
    return np.flatnonzero(mu - beta * sigma <= best_ucb + 1e-12)


def select_arm(
    arms: Sequence[str],
    mu: np.ndarray,
    sigma: np.ndarray,
    beta: float,
    b: int,
    probe: Callable[[str, list[str]], tuple[np.ndarray, np.ndarray]],
) -> Selection:
    """Stage 3 for one circuit. ``probe(arm, probed_so_far)`` runs one twin probe and returns the
    updated ``(mu, sigma)`` of all arms. Each arm's twin is probed at most once."""
    arms = list(arms)
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    short = shortlist(mu, sigma, beta)
    first = [arms[i] for i in short]
    probed: list[str] = []
    while len(short) > 1 and len(probed) < b:
        cand = [i for i in short if arms[i] not in probed]
        if not cand:
            break
        i = min(cand, key=lambda j: mu[j] - beta * sigma[j])
        probed.append(arms[i])
        mu, sigma = probe(arms[i], list(probed))
        short = shortlist(mu, sigma, beta)
    final = arms[min(short, key=lambda j: mu[j])]
    return Selection(final, probed, first)


def posterior(mu: float, sigma: float, obs: float, obs_var: float) -> tuple[float, float]:
    """Normal-normal update of one arm's prediction with one probe result."""
    if not np.isfinite(obs):
        return mu, sigma
    prec = 1.0 / sigma**2 + 1.0 / max(obs_var, 1e-12)
    m = (mu / sigma**2 + obs / max(obs_var, 1e-12)) / prec
    return float(m), float(np.sqrt(1.0 / prec))


# --------------------------------------------------------------------------- replay (tuning)


def _stable_seed(key) -> int:
    return zlib.crc32("|".join(map(str, key)).encode())


def _cells(rows) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for r in rows.itertuples(index=False):
        out[(r.circuit_id, r.arm_id)] = {
            "est": np.asarray(r.estimate, float),
            "se": np.asarray(r.std_err, float),
            "ideal": np.asarray(r.ideal, float),
            "y": float(r.y),
            "sec": float(r.qpu_seconds) if np.isfinite(r.qpu_seconds) else np.nan,
        }
    return out


def twin_gap(oracle_cells, twin_cells, exclude: set[str] = frozenset()) -> tuple[float, float]:
    """Mean ``y(circuit) - y(twin)`` and the extra spread beyond shot noise, over twin circuits.

    ``twin_cells`` is keyed by (source circuit, arm). Returns ``(delta, tau)``; ``(0, 0)`` without data.
    """
    d, noise = [], []
    for (c, a), tw in twin_cells.items():
        if c in exclude or (c, a) not in oracle_cells:
            continue
        oc = oracle_cells[(c, a)]
        d.append(oc["y"] - tw["y"])
        noise.append(oc["yse"] ** 2 + tw["yse"] ** 2)
    if len(d) < 2:
        return 0.0, 0.0
    d = np.asarray(d)
    return float(d.mean()), float(np.sqrt(max(float(d.var(ddof=1)) - float(np.mean(noise)), 0.0)))


class _Prober:
    """One circuit's probe callback in the replay: looks up (ISA) or draws (Clifford) the twin result,
    refits Stage 2 with the probe rows, then moves each probed arm towards its result."""

    def __init__(self, s2, train, crow, Xc, mu0, sig0, circuit, is_isa, ocells, tcells, delta, tau, rng):
        self.s2, self.train, self.crow, self.Xc = s2, train, crow, Xc
        self.mu0, self.sig0, self.c, self.is_isa = mu0, sig0, circuit, is_isa
        self.ocells, self.tcells, self.delta, self.tau, self.rng = ocells, tcells, delta, tau, rng
        self.arms = list(crow["arm_id"])
        self.obs: dict[str, tuple[float, float, float]] = {}

    def __call__(self, arm: str, probed: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if self.is_isa:
            cell = self.tcells.get((self.c, arm))
            yp = cell["y"] if cell else np.nan
            var = (cell["yse"] ** 2 if cell else np.inf) + self.tau**2
            sec = cell["sec"] if cell else np.nan
        else:
            cell = self.ocells[(self.c, arm)]
            yp = y_value(cell["est"], cell["se"], cell["ideal"], self.rng)
            var, sec = cell["yse"] ** 2, cell["sec"]
        self.obs[arm] = (yp + self.delta, var, sec)
        idx = [self.arms.index(a) for a in probed if np.isfinite(self.obs[a][0])]
        if idx:
            ys = np.array([self.obs[self.arms[i]][0] for i in idx])
            mu, sig = self.s2.refit_with(self.train, self.Xc[idx], ys).predict(self.crow)
        else:
            mu, sig = self.mu0.copy(), self.sig0.copy()
        for i in idx:
            o, v, _ = self.obs[self.arms[i]]
            mu[i], sig[i] = posterior(mu[i], sig[i], o, v)
        return mu, sig


def replay(
    rows,
    twin_rows=None,
    grid_beta: Sequence[float] = GRID_BETA,
    grid_b: Sequence[int] = GRID_B,
    reps: int = 50,
    features: Sequence[str] = STAGE2_FEATURES,
    seed: int = 2026,
    progress: bool = False,
):
    """Offline replay of Stage 3 (§5.3). ``rows``: prepared oracle rows; ``twin_rows``: ISA-twin rows.

    Returns a DataFrame with one line per (circuit, beta, b): mean gain over B1 (equal-time), regret,
    probes used and QPU seconds, averaged over pseudo-replicates for Clifford circuits.
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    groups = hardware_groups(rows)
    ocells = _cells(rows)
    for k, v in ocells.items():
        v["yse"] = y_std_err(v["est"], v["se"], v["ideal"], seed=_stable_seed(k))
    tcells: dict[tuple[str, str], dict[str, Any]] = {}
    if twin_rows is not None and len(twin_rows):
        for (cid, arm), v in _cells(twin_rows).items():
            src = twin_rows.loc[twin_rows["circuit_id"] == cid, "twin_of"].iloc[0]
            v["yse"] = y_std_err(v["est"], v["se"], v["ideal"], seed=_stable_seed((cid, arm)))
            tcells[(src, arm)] = v
    twin_src = {c for c, _ in tcells}
    fam = rows.groupby("circuit_id")["family"].first()
    circuits = sorted(c for c in fam.index if c in twin_src or str(fam[c]) in CLIFFORD_FAMILIES)

    out = []
    for n, c in enumerate(circuits, 1):
        test = rows["circuit_id"].map(groups) == groups[c]
        train = rows[~test]
        s2, _ = fit_stage2(train, features)
        crow = rows[rows["circuit_id"] == c].reset_index(drop=True)
        arms = list(crow["arm_id"])
        Xc = s2._X(crow)
        mu0, sig0 = s2.predict(crow)
        y_true = np.array([ocells[(c, a)]["y"] for a in arms])
        is_isa = c in twin_src
        if is_isa:
            excl = {k for k, g in groups.items() if g == groups[c]}
            delta, tau = twin_gap(ocells, tcells, excl)
        else:
            delta, tau = 0.0, 0.0
        b1 = ocells.get((c, B1_ARM))
        for beta in grid_beta:
            for b in grid_b:
                n_rep = 1 if (b == 0 or beta == 0 or is_isa) else reps
                res = []
                for _ in range(n_rep):
                    prober = _Prober(s2, train, crow, Xc, mu0, sig0, c, is_isa, ocells, tcells, delta, tau, rng)
                    sel = select_arm(arms, mu0, sig0, beta, b, prober)
                    probe_obs = prober.obs
                    j = arms.index(sel.arm)
                    t_q = ocells[(c, sel.arm)]["sec"] + sum(probe_obs[a][2] for a in sel.probed)
                    if b1 is not None and np.isfinite(t_q) and b1["sec"] > 0:
                        y_b1 = y_equal_time(b1["est"], b1["se"], b1["ideal"], t_q / b1["sec"])
                        gain = y_b1 - y_true[j]
                    else:
                        gain = np.nan
                    res.append((gain, y_true[j] - y_true.min(), len(sel.probed), t_q))
                res = np.asarray(res, float)
                out.append(
                    {
                        "circuit_id": c,
                        "family": str(fam[c]),
                        "probe_kind": "isa" if is_isa else "clifford",
                        "beta": float(beta),
                        "b": int(b),
                        "gain": float(np.nanmean(res[:, 0])),
                        "regret": float(res[:, 1].mean()),
                        "probes": float(res[:, 2].mean()),
                        "qpu_seconds": float(np.nanmean(res[:, 3])),
                        "reps": n_rep,
                    }
                )
        if progress:
            print(f"  replay {n}/{len(circuits)} {c}", flush=True)
    return pd.DataFrame(out)


def choose(grid, n_boot: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    """Grid summary with circuit-bootstrap CIs and the (beta, b) chosen by the §5.3 rule."""
    rng = np.random.default_rng(seed)
    cells = []
    for (beta, b), g in grid.groupby(["beta", "b"]):
        gain = g["gain"].to_numpy(dtype=float)
        gain = gain[np.isfinite(gain)]
        boot = rng.choice(gain, size=(n_boot, len(gain))).mean(axis=1) if len(gain) else np.array([np.nan])
        cells.append(
            {
                "beta": float(beta),
                "b": int(b),
                "gain_mean": float(np.mean(gain)) if len(gain) else float("nan"),
                "gain_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "regret_mean": float(g["regret"].mean()),
                "probes_mean": float(g["probes"].mean()),
                "qpu_seconds_mean": float(g["qpu_seconds"].mean()),
                "n_circuits": int(g["circuit_id"].nunique()),
            }
        )
    # largest gain; ties (equal to 1e-9) go to the smaller b, then the smaller beta
    best = min(cells, key=lambda r: (-round(r["gain_mean"], 9), r["b"], r["beta"]))
    return {"grid": cells, "chosen": {"beta": best["beta"], "b": best["b"]}, "chosen_cell": best}


# --------------------------------------------------------------------------- reports


def hardware_summary(rows, mu_loco: np.ndarray) -> dict[str, Any]:
    """Leave-one-circuit-out regret on the oracle circuits: sim-only (B6) vs Stage 1 + 2, and B1."""
    df = rows.assign(mu_loco=mu_loco)
    out: dict[str, list[float]] = {"B6 sim-only": [], "Stage 1+2 (no probes)": [], "B1": []}
    for _, g in df.groupby("circuit_id"):
        y = g["y"].to_numpy(dtype=float)
        best = np.nanmin(y)
        out["B6 sim-only"].append(y[int(np.argmin(g["mu_sim"].to_numpy()))] - best)
        out["Stage 1+2 (no probes)"].append(y[int(np.argmin(g["mu_loco"].to_numpy()))] - best)
        b1 = g.loc[g["arm_id"] == B1_ARM, "y"]
        out["B1"].append(float(b1.iloc[0]) - best if len(b1) else np.nan)
    err_sim = df["y"] - df["mu_sim"]
    err_s2 = df["y"] - df["mu_loco"]
    return {
        "n_circuits": int(df["circuit_id"].nunique()),
        "regret_mean": {k: float(np.nanmean(v)) for k, v in out.items()},
        "mean_gap_sim": float(err_sim.mean()),
        "mean_gap_stage2": float(err_s2.mean()),
        "rmse_sim": float(np.sqrt(np.mean(err_sim**2))),
        "rmse_stage2": float(np.sqrt(np.mean(err_s2**2))),
    }


def plot_validation(choice: Mapping[str, Any], path: str | Path, b1_regret: float | None = None) -> Path | None:
    """The §5.3 validation plot: gain over B1 and regret vs b, one line per beta."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None
    cells = choice["grid"]
    betas = sorted({c["beta"] for c in cells})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for beta in betas:
        rows = sorted((c for c in cells if c["beta"] == beta), key=lambda c: c["b"])
        bs = [c["b"] for c in rows]
        axes[0].plot(bs, [c["gain_mean"] for c in rows], marker="o", label=f"β = {beta:g}")
        axes[1].plot(bs, [c["regret_mean"] for c in rows], marker="o", label=f"β = {beta:g}")
    ch = choice["chosen_cell"]
    lo, hi = ch["gain_ci95"]
    axes[0].errorbar(
        [ch["b"]],
        [ch["gain_mean"]],
        yerr=[[ch["gain_mean"] - lo], [hi - ch["gain_mean"]]],
        fmt="*",
        ms=14,
        color="k",
        capsize=4,
        label=f"chosen β={ch['beta']:g}, b={ch['b']}",
    )
    axes[0].axhline(0, color="grey", lw=0.8, ls="--")
    axes[0].set(
        xlabel="probe budget b",
        ylabel="gain over B1, equal time (decades)",
        title="Higher is better",
        xticks=list(GRID_B),
    )
    if b1_regret is not None and np.isfinite(b1_regret):
        axes[1].axhline(b1_regret, color="grey", lw=0.8, ls="--", label="B1")
    axes[1].set(xlabel="probe budget b", ylabel="regret (decades)", title="Lower is better", xticks=list(GRID_B))
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    out = Path(path).with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def summary_markdown(res: Mapping[str, Any]) -> str:
    ch = res["choice"]
    betas = sorted({c["beta"] for c in ch["grid"]})
    bs = sorted({c["b"] for c in ch["grid"]})
    cell = {(c["beta"], c["b"]): c for c in ch["grid"]}

    def table(key: str) -> list[str]:
        lines = ["| β \\ b | " + " | ".join(str(b) for b in bs) + " |", "|---" * (len(bs) + 1) + "|"]
        for beta in betas:
            lines.append(f"| {beta:g} | " + " | ".join(f"{cell[(beta, b)][key]:.3f}" for b in bs) + " |")
        return lines

    hw = res["hardware"]
    c = ch["chosen_cell"]
    lines = [
        "# D2.5 Stage 2 and Stage 3 (training data, before the freeze)",
        "",
        f"Hardware rows: {res['n_hw_rows']} ({hw['n_circuits']} circuits, {res['backend']}). "
        f"Twin rows: {res['n_twin_rows']}. Replay circuits: {res['n_replay_circuits']} "
        f"({res['n_replay_isa']} with ISA twins, {res['n_replay_clifford']} Clifford with pseudo-replicates, "
        f"{res['reps']} each).",
        "",
        "## Stage 2 (leave one circuit out)",
        "",
        "| | sim only (B6) | Stage 1 + 2 |",
        "|---|---|---|",
        f"| mean gap y_hw − μ | {hw['mean_gap_sim']:+.3f} | {hw['mean_gap_stage2']:+.3f} |",
        f"| RMSE | {hw['rmse_sim']:.3f} | {hw['rmse_stage2']:.3f} |",
        f"| regret of the predicted best arm | {hw['regret_mean']['B6 sim-only']:.3f} "
        f"| {hw['regret_mean']['Stage 1+2 (no probes)']:.3f} |",
        "",
        f"B1 regret on the same circuits: {hw['regret_mean']['B1']:.3f}. "
        f"Hardware sigma factor: {res['hw_sigma_scale']:.3g}; ridge penalty α = {res['alpha']:.3g}.",
        "",
        "Ridge weights (standardized inputs): " + ", ".join(f"{k} {v:+.3f}" for k, v in res["coefficients"].items()),
        "",
        "## Stage 3 replay: mean gain over B1 at equal QPU time (decades, higher is better)",
        "",
        *table("gain_mean"),
        "",
        "## Mean regret (decades, lower is better)",
        "",
        *table("regret_mean"),
        "",
        "## Mean probes used",
        "",
        *table("probes_mean"),
        "",
        f"**Chosen by §5.3: β = {ch['chosen']['beta']:g}, b = {ch['chosen']['b']}** — gain "
        f"{c['gain_mean']:+.3f} [{c['gain_ci95'][0]:+.3f}, {c['gain_ci95'][1]:+.3f}], regret {c['regret_mean']:.3f}, "
        f"{c['probes_mean']:.2f} probes per circuit.",
        "",
        "Notes. Clifford probes are pseudo-replicates drawn from the same measured estimate that scores "
        "the final arm, so their benefit is slightly optimistic. ",
    ]
    if res["n_replay_isa"] == 0:
        lines.append(
            "**Preliminary:** no ISA-twin rows yet; this replay uses the Clifford circuits only. "
            "Re-run after the twin run before choosing β and b for the freeze."
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- driver and CLI


def _read(paths: Sequence[str]):
    import pandas as pd

    files: list[str] = []
    for p in paths:
        files += sorted(glob.glob(p)) or ([p] if Path(p).exists() else [])
    if not files:
        return pd.DataFrame(), []
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values("timestamp").drop_duplicates(["circuit_id", "arm_id"], keep="last")
    return df.reset_index(drop=True), files


def load_or_fit_stage1(model_path: str | Path, data: str | None):
    """Load the Stage-1 model; if the file is missing, fit it on all of ``data`` and save it."""
    from qrace.models import Stage1

    p = Path(model_path)
    if p.exists():
        return Stage1.load(p)
    if not data:
        raise SystemExit(f"{p} does not exist; pass --data data/qrd_v1/train to fit it")
    from qrace.data import load_dataset

    print(f"fitting Stage 1 (LightGBM, 5 seeds) on {data} ...", flush=True)
    df = load_dataset(data)
    m = Stage1("lgbm").fit(df)
    p.parent.mkdir(parents=True, exist_ok=True)
    m.save(p)
    print(f"saved {p}", flush=True)
    return m


def run_select(
    hw: Sequence[str],
    twins: Sequence[str],
    stage1_model: str,
    data: str | None,
    out: str | Path,
    stage2_out: str | Path,
    reps: int = 50,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    stage1 = load_or_fit_stage1(stage1_model, data)
    oracle, hw_files = _read(hw)
    if oracle.empty:
        raise SystemExit("no hardware oracle rows found")
    oracle = oracle[oracle["twin_kind"].fillna("") != "isa"] if "twin_kind" in oracle else oracle
    twin, twin_files = _read(twins)
    rows = Stage2.prepare(oracle, stage1)
    s2, mu_loco = fit_stage2(rows)
    hw_sum = hardware_summary(rows, mu_loco)
    grid = replay(rows, twin if len(twin) else None, reps=reps, seed=seed, progress=True)
    choice = choose(grid, n_boot=n_boot, seed=seed)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows.assign(mu_stage2_loco=mu_loco)[
        ["circuit_id", "family", "arm_id", "y", "mu_sim", "sigma_sim", "mu_stage2_loco"]
    ].to_parquet(out / "stage2_loco_predictions.parquet", index=False)
    grid.to_csv(out / "replay_per_circuit.csv", index=False)
    s2.save(stage2_out)
    res = {
        "hw_files": [Path(f).name for f in hw_files],
        "twin_files": [Path(f).name for f in twin_files],
        "backend": ", ".join(sorted(rows["backend"].astype(str).unique())),
        "n_hw_rows": int(len(rows)),
        "n_twin_rows": int(len(twin)),
        "n_replay_circuits": int(grid["circuit_id"].nunique()),
        "n_replay_isa": int(grid.loc[grid["probe_kind"] == "isa", "circuit_id"].nunique()),
        "n_replay_clifford": int(grid.loc[grid["probe_kind"] == "clifford", "circuit_id"].nunique()),
        "reps": reps,
        "features": list(STAGE2_FEATURES),
        "alpha": s2.alpha,
        "hw_sigma_scale": s2.hw_sigma_scale,
        "coefficients": s2.coefficients(),
        "hardware": hw_sum,
        "choice": choice,
        "stage1_model": str(stage1_model),
        "stage2_model": str(stage2_out),
    }
    (out / "select.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "select.md").write_text(summary_markdown(res), encoding="utf-8")
    plot_validation(choice, out / "validation_beta_b", hw_sum["regret_mean"]["B1"])
    return res


def add_cli(sub) -> None:
    """Register ``qrace-eval select``."""
    sp = sub.add_parser("select", help="D2.5: Stage 2 on hardware, Stage 3 replay, choose beta and b")
    sp.add_argument(
        "--hw",
        nargs="+",
        default=["qpu/results/train/P2-oracle2-*.parquet", "qpu/results/train/P2-oracle1k-*.parquet"],
        help="hardware oracle Parquet files or globs (default: the 48 ibm_kingston circuits)",
    )
    sp.add_argument("--twins", nargs="*", default=["qpu/results/train/P2-twins-*.parquet"])
    sp.add_argument("--stage1-model", default="models/stage1_lgbm.pkl")
    sp.add_argument("--data", default=None, help="QRD training data, used only if the Stage-1 file is missing")
    sp.add_argument("--stage2-out", default="models/stage2.pkl")
    sp.add_argument("--reps", type=int, default=50, help="pseudo-replicates per Clifford circuit")
    sp.add_argument("--n-boot", type=int, default=10_000)
    sp.add_argument("--out", default="docs/cp2/select")
    sp.set_defaults(func=_cmd_select)


def _cmd_select(args) -> int:
    res = run_select(
        args.hw, args.twins, args.stage1_model, args.data, args.out, args.stage2_out, args.reps, args.n_boot
    )
    hw = res["hardware"]
    print(
        json.dumps(
            {
                "hardware_regret_loco": {k: round(v, 3) for k, v in hw["regret_mean"].items()},
                "mean_gap": {"sim": round(hw["mean_gap_sim"], 3), "stage2": round(hw["mean_gap_stage2"], 3)},
                "hw_sigma_scale": round(res["hw_sigma_scale"], 3),
                "replay_circuits": {"isa": res["n_replay_isa"], "clifford": res["n_replay_clifford"]},
                "chosen": res["choice"]["chosen"],
                "chosen_gain": round(res["choice"]["chosen_cell"]["gain_mean"], 3),
            },
            indent=2,
        )
    )
    return 0
