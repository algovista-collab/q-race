"""First result: the circuits x arms heatmap and the early H1 statistics (deliverable D1.7).

H1 (heterogeneity, Project Guide §11.1): on hardware, the oracle-best arm varies across
circuits, so the best *fixed* arm has positive regret. This module computes, from stored QRD
rows (hardware or one simulated regime):

* the table ``y[circuit, arm]`` (mean over repeats) and each circuit's oracle-best arm;
* the **regret** of every arm, ``y[c, a] - min_a y[c, a]``, in decades of MSE;
* the best fixed arm (lowest mean ``y``) and its mean regret, with a circuit-level bootstrap
  95 % CI in which the best fixed arm is re-selected in every resample (so the CI is not
  optimistic);
* the same for IBM's default arm (baseline B1, ``L-std|S0|M1``).

The figure shows regret (0 = this circuit's best arm, lightest) so that easy and hard
circuits share one colour scale, and marks each circuit's best arm. Everything is produced
by ``qrace-eval heatmap`` from stored data, never by hand.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from qrace.arms import ARMS

__all__ = ["B1_ARM", "h1_crossfit", "h1_statistics", "main", "oracle_table", "plot_heatmap"]

B1_ARM = "L-std|S0|M1"  # IBM's default resilience level 1 (TREX), Project Guide §11.2
ARM_ORDER = [a.id for a in sorted(ARMS, key=lambda a: (a.layout != "L-std", a.mitig, a.supp))]
#: Sequential blue ramp (light -> dark), from the project's reference palette.
_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def oracle_table(df, regime: str):
    """``y`` per circuit (rows) and arm (columns) for one regime (``"hw"`` or e.g. ``"A"``).

    Rows are sorted by family, width and identifier; columns follow :data:`ARM_ORDER`.
    Circuits without all 24 arms are dropped (an oracle needs every arm).
    """
    sub = df[df["regime"] == regime]
    if sub.empty:
        raise ValueError(f"no rows with regime {regime!r}")
    table = sub.pivot_table(index="circuit_id", columns="arm_id", values="y", aggfunc="mean")
    table = table.reindex(columns=[a for a in ARM_ORDER if a in table.columns])
    complete = table.dropna(axis=0, how="any")
    meta = sub.groupby("circuit_id")[["family", "n_qubits"]].first()
    order = meta.loc[complete.index].sort_values(["family", "n_qubits"]).index
    return complete.loc[order]


def _best_fixed(values: np.ndarray) -> tuple[int, float]:
    regret = values - values.min(axis=1, keepdims=True)
    mean = regret.mean(axis=0)
    j = int(np.argmin(mean))
    return j, float(mean[j])


def h1_statistics(table, n_boot: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    """Early H1 evidence from an oracle table (see module docstring)."""
    values = table.to_numpy(dtype=float)
    n_c, n_a = values.shape
    if n_c < 2 or n_a < 2:
        raise ValueError("need at least 2 circuits and 2 arms")
    arms = list(table.columns)
    best_idx = values.argmin(axis=1)
    winners = [arms[i] for i in best_idx]
    j, regret_fixed = _best_fixed(values)
    rng = np.random.default_rng(seed)
    boot_fixed = np.empty(n_boot)
    b1 = arms.index(B1_ARM) if B1_ARM in arms else None
    regret_all = values - values.min(axis=1, keepdims=True)
    boot_b1 = np.empty(n_boot) if b1 is not None else None
    for k in range(n_boot):
        idx = rng.integers(0, n_c, n_c)
        boot_fixed[k] = _best_fixed(values[idx])[1]
        if b1 is not None:
            boot_b1[k] = regret_all[idx, b1].mean()
    counts: dict[str, int] = {}
    for w in winners:
        counts[w] = counts.get(w, 0) + 1
    stats: dict[str, Any] = {
        "n_circuits": n_c,
        "n_arms": n_a,
        "n_distinct_winners": len(counts),
        "winner_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "best_fixed_arm": arms[j],
        "best_fixed_regret_mean": regret_fixed,
        "best_fixed_regret_ci95": [float(np.percentile(boot_fixed, 2.5)), float(np.percentile(boot_fixed, 97.5))],
        "share_best_fixed_is_oracle": float(np.mean(best_idx == j)),
        "n_boot": n_boot,
    }
    if b1 is not None:
        stats["b1_regret_mean"] = float(regret_all[:, b1].mean())
        stats["b1_regret_ci95"] = [float(np.percentile(boot_b1, 2.5)), float(np.percentile(boot_b1, 97.5))]
    lo = stats["best_fixed_regret_ci95"][0]
    stats["h1_signal"] = bool(lo > 0)
    return stats


def h1_crossfit(df, regime: str, n_boot: int = 500, seed: int = 2026) -> dict[str, Any]:
    """Shot-noise check for H1 (cross-fitted regret with parametric pseudo-replicates).

    The plain H1 statistic picks each circuit's best arm and measures regret on the *same* noisy
    data, so it is positive even when all arms are equally good (winner's curse). Here, two
    independent pseudo-replicates of every estimate are drawn from ``N(estimate, std_err^2)``; the
    oracle and the best fixed arm are chosen on replicate 1 and the regret is measured on
    replicate 2. If the arms differed only by shot noise, this regret would be about 0. The real
    replicates (drift repeats, Phase 2) replace this approximation for the paper.
    """
    sub = df[df["regime"] == regime]
    table = oracle_table(df, regime)
    circuits, arms = list(table.index), list(table.columns)
    from qrace.data import MSE_CAP, MSE_FLOOR

    cells = {}
    for row in sub.itertuples(index=False):
        if row.circuit_id in table.index and row.arm_id in table.columns:
            cells[(row.circuit_id, row.arm_id)] = (
                np.asarray(row.estimate, dtype=float),
                np.nan_to_num(np.asarray(row.std_err, dtype=float), nan=0.0, posinf=0.0),
                np.asarray(row.ideal, dtype=float),
            )
    rng = np.random.default_rng(seed)

    def replicate() -> np.ndarray:
        y = np.empty((len(circuits), len(arms)))
        for i, c in enumerate(circuits):
            for j, a in enumerate(arms):
                est, se, ide = cells[(c, a)]
                draw = est + se * rng.standard_normal(est.shape)
                mse = np.mean((draw - ide) ** 2) if np.all(np.isfinite(draw)) else np.inf
                y[i, j] = np.log10(np.clip(mse, MSE_FLOOR, MSE_CAP))
        return y

    out = np.empty(n_boot)
    for k in range(n_boot):
        y1, y2 = replicate(), replicate()
        oracle = y1.argmin(axis=1)
        fixed, _ = _best_fixed(y1)
        out[k] = float(np.mean(y2[:, fixed] - y2[np.arange(len(circuits)), oracle]))
    return {
        "crossfit_regret_mean": float(out.mean()),
        "crossfit_regret_ci95": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))],
        "crossfit_n_boot": n_boot,
        "crossfit_signal": bool(np.percentile(out, 2.5) > 0),
    }


def plot_heatmap(table, path: str | Path, title: str, stats: dict[str, Any] | None = None, vmax: float = 2.0):
    """Regret heatmap (circuits x 24 arms) with each circuit's best arm marked; writes PNG and PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    values = table.to_numpy(dtype=float)
    regret = values - values.min(axis=1, keepdims=True)
    n_c, n_a = regret.shape
    cmap = LinearSegmentedColormap.from_list("qrace_blues", _BLUES)
    fig_h = max(3.2, 0.26 * n_c + 2.0)
    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=150)
    im = ax.imshow(np.minimum(regret, vmax), cmap=cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
    best = regret.argmin(axis=1)
    ax.scatter(
        best,
        np.arange(n_c),
        marker="*",
        s=70,
        color="#ffffff",
        edgecolors="#1a1a1a",
        linewidths=0.8,
        zorder=3,
        label="oracle-best arm",
    )
    ax.set_xticks(np.arange(n_a))
    ax.set_xticklabels(table.columns, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(n_c))
    ax.set_yticklabels(table.index, fontsize=7)
    for x in np.arange(0.5, n_a - 1, 1.0):
        ax.axvline(x, color="#ffffff", linewidth=0.6)
    for y in np.arange(0.5, n_c - 1, 1.0):
        ax.axhline(y, color="#ffffff", linewidth=0.6)
    if B1_ARM in list(table.columns):
        k = list(table.columns).index(B1_ARM)
        ax.get_xticklabels()[k].set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label(f"regret: log10 MSE above the circuit's best arm (clipped at {vmax:g})", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)
    subtitle = ""
    if stats:
        lo, hi = stats["best_fixed_regret_ci95"]
        subtitle = (
            f"\n{stats['n_circuits']} circuits · {stats['n_distinct_winners']} distinct best arms · "
            f"best fixed arm {stats['best_fixed_arm']}: mean regret {stats['best_fixed_regret_mean']:.2f} "
            f"[{lo:.2f}, {hi:.2f}] decades"
        )
        if "crossfit_regret_mean" in stats:
            clo, chi = stats["crossfit_regret_ci95"]
            mean = stats["crossfit_regret_mean"]
            subtitle += f"\nshot-noise-corrected (cross-fitted) regret: {mean:.2f} [{clo:.2f}, {chi:.2f}]"
    ax.set_title(title + subtitle, fontsize=9, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.28 if n_c < 12 else -0.12), fontsize=7, frameon=False)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out.with_suffix(".png")


def _summary_markdown(stats: dict[str, Any], regime: str, source: str) -> str:
    lines = [
        f"# H1 early signal ({'hardware' if regime == 'hw' else 'simulation, regime ' + regime})",
        "",
        f"Source: `{source}`. Regret is in decades of MSE (log10), relative to each circuit's best arm.",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Circuits with all 24 arms | {stats['n_circuits']} |",
        f"| Distinct oracle-best arms | {stats['n_distinct_winners']} |",
        f"| Best fixed arm | `{stats['best_fixed_arm']}` |",
        f"| Mean regret of the best fixed arm [95% CI] | {stats['best_fixed_regret_mean']:.3f} "
        f"[{stats['best_fixed_regret_ci95'][0]:.3f}, {stats['best_fixed_regret_ci95'][1]:.3f}] |",
        f"| Circuits where the best fixed arm is the oracle | {100 * stats['share_best_fixed_is_oracle']:.0f}% |",
    ]
    if "b1_regret_mean" in stats:
        lines.append(
            f"| Mean regret of IBM default B1 (`{B1_ARM}`) [95% CI] | {stats['b1_regret_mean']:.3f} "
            f"[{stats['b1_regret_ci95'][0]:.3f}, {stats['b1_regret_ci95'][1]:.3f}] |"
        )
    if "crossfit_regret_mean" in stats:
        lines.append(
            f"| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | "
            f"{stats['crossfit_regret_mean']:.3f} [{stats['crossfit_regret_ci95'][0]:.3f}, "
            f"{stats['crossfit_regret_ci95'][1]:.3f}] |"
        )
    lines += ["", "Oracle-best arm counts:", ""]
    lines += [f"- `{arm}`: {n}" for arm, n in stats["winner_counts"].items()]
    noise_note = (
        "The plain regret is positive even without real differences between arms (the best of 24 noisy "
        "values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores "
        "them on another, is the shot-noise-aware number."
    )
    lines += ["", noise_note]
    if "crossfit_signal" in stats:
        verdict = (
            "The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise."
            if stats["crossfit_signal"]
            else "The cross-fitted regret's CI includes 0: no H1 signal beyond shot noise yet (CP1 decision gate)."
        )
    else:
        verdict = (
            "The plain regret's CI excludes 0 (not noise-corrected)."
            if stats["h1_signal"]
            else "The CI includes 0: no H1 signal yet (CP1 decision gate, Deliverables §1)."
        )
    lines += [
        "",
        verdict,
        "",
        f"Bootstrap: {stats['n_boot']} circuit-level resamples, best fixed arm re-selected "
        "in each resample. These are preliminary numbers, not a pre-registered test.",
    ]
    return "\n".join(lines) + "\n"


def _cmd_heatmap(args) -> int:
    from qrace.data import load_dataset

    df = load_dataset(args.data)
    table = oracle_table(df, args.regime)
    stats = h1_statistics(table, n_boot=args.n_boot)
    if args.crossfit:
        stats.update(h1_crossfit(df, args.regime, n_boot=args.crossfit))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"heatmap_{args.regime}"
    label = "IBM hardware" if args.regime == "hw" else f"simulation, noise regime {args.regime}"
    title = args.title or f"Q-RACE: regret of each arm per circuit ({label})"
    plot_heatmap(table, out / stem, title, stats)
    table.to_csv(out / f"{stem}_y.csv")
    (out / f"h1_{args.regime}.json").write_text(json.dumps(stats, indent=2))
    (out / f"h1_{args.regime}.md").write_text(_summary_markdown(stats, args.regime, args.data))
    print(json.dumps({k: v for k, v in stats.items() if k != "winner_counts"}, indent=2))
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="qrace-eval", description="Q-RACE evaluation figures and statistics.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("heatmap", help="D1.7: circuits x arms regret heatmap and H1 statistics")
    sp.add_argument("--data", required=True, help="QRD Parquet file or dataset directory")
    sp.add_argument("--regime", default="hw", help="'hw' for hardware rows, or a simulation variant such as 'A'")
    sp.add_argument("--out", default="docs/cp1")
    sp.add_argument("--title", default="")
    sp.add_argument("--n-boot", type=int, default=10_000)
    sp.add_argument(
        "--crossfit", type=int, default=200, help="pseudo-replicate pairs for the shot-noise check (0: off)"
    )
    sp.set_defaults(func=_cmd_heatmap)
    from qrace.baselines import add_cli as _add_baselines_cli
    from qrace.models import add_cli as _add_stage1_cli
    from qrace.passport import add_cli as _add_passport_cli
    from qrace.select import add_cli as _add_select_cli

    _add_baselines_cli(sub)
    _add_stage1_cli(sub)
    _add_select_cli(sub)
    _add_passport_cli(sub)
    args = p.parse_args(list(argv) if argv is not None else None)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
