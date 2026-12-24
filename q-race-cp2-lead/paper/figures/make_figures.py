"""Paper figures 1-4 (D2.8), every one produced from stored data. No figure is edited by hand.

Run from the repository root:

    python paper/figures/make_figures.py                      # all four figures
    python paper/figures/make_figures.py --qrd data/qrd_v1    # also rebuild the sim-vs-hardware table

1. Architecture: offline simulation and training, online probing and selection (Project Guide Fig. 4).
2. Hardware heatmap (H1): circuits x 24 arms on QPU A, oracle-best arm marked
   (all ibm_kingston oracle rows in ``qpu/results/train``).
3. Regret distribution (CDF) per policy on hardware. CP2: baselines B0-B5 on the QPU-A oracle set;
   after P3: the same plot for the blind circuits with Q-RACE added.
4. Simulated vs measured log-MSE for the same circuit and arm (the sim-to-real gap, H3).
   CP2: simulation (D2.1, every noise variant) vs ibm_kingston. After D2.5: Stage-1 and Stage-2 predictions.

Outputs: ``paper/figures/fig{1..4}_*.png`` and ``.pdf``, plus ``fig{2..4}_*.json`` with the numbers
quoted in the text.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qrace.baselines import b4_arm, baseline_picks  # noqa: E402
from qrace.eval import h1_statistics, oracle_table, plot_heatmap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
HW = ROOT / "qpu" / "results" / "train"
SIM_VS_HW = ROOT / "docs" / "cp2" / "sim_vs_hw" / "sim_vs_hw_y.csv"
QPU_A = "ibm_kingston"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
POLICY_COLORS = {
    "B0": "#9e9e9e",
    "B1": "#1f5fa8",
    "B2": "#c2410c",
    "B3": "#6d28d9",
    "B4": "#0f766e",
    "B5": "#bdbdbd",
    "Q-RACE": "#b91c1c",
}
POLICY_NAMES = {
    "B0": "B0 raw",
    "B1": "B1 IBM default",
    "B2": "B2 max. mitigation",
    "B3": "B3 physics rule",
    "B4": "B4 device calibration",
    "B5": "B5 random (expected)",
}


def _save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return OUT / f"{name}.png"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def hardware_rows(purpose: str = "oracle", backend: str = QPU_A) -> pd.DataFrame:
    """All hardware rows of one kind (oracle batches, or the B4 calibration) on one QPU."""
    files = sorted(glob.glob(str(HW / "*.parquet")))
    keep = [f for f in files if (f"-{purpose}" in Path(f).name)]
    if not keep:
        raise FileNotFoundError(f"no {purpose} results in {HW}")
    df = pd.concat([pd.read_parquet(f) for f in keep], ignore_index=True)
    return df[df["backend"] == backend]


# --------------------------------------------------------------------------- figure 1


def fig1_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor=INK, linewidth=0.8, alpha=0.95))
        ax.text(x + 0.1, y + h - 0.12, title, fontsize=8.5, fontweight="bold", va="top", color=INK)
        ax.text(x + 0.1, y + h - 0.42, body, fontsize=7, va="top", color=INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1, dashed=False):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, linestyle="--" if dashed else "-"),
        )

    ax.text(0.05, 3.45, "Offline (laptop + HPC, no QPU time)", fontsize=8, color=MUTED)
    ax.text(5.25, 3.45, "Online (per circuit, QPU budget b probes)", fontsize=8, color=MUTED)
    box(0.05, 1.9, 1.55, 1.4, "Benchmarks", "F1-F8, exact ideal\nvalues; F7/F8\nheld out", "#eef2f7")
    box(1.85, 1.9, 1.55, 1.4, "Simulation", "24 arms x 5 noise\nregimes (+ drift)\n110,748 rows (D2.1)", "#eef2f7")
    box(3.65, 1.9, 1.4, 1.4, "Stage 1", "LightGBM x 5\nmu, sigma of\nlog-MSE per arm", "#e7f0ea")
    box(5.3, 1.9, 1.4, 1.4, "Stage 2", "ridge on <= 8 feat.\nsim-to-real\ncorrection", "#e7f0ea")
    box(6.95, 1.9, 1.45, 1.4, "Stage 3", "shortlist by\nconfidence bound;\nprobe ISA twins", "#e7f0ea")
    box(8.6, 1.9, 1.35, 1.4, "Execute", "chosen arm at\nequal cost T0;\npassport JSON", "#fbeee6")
    box(
        5.3,
        0.15,
        4.65,
        1.25,
        "Hardware (IBM Heron)",
        "48-circuit oracle set (all 24 arms) -> Stage 2 training\n"
        "ISA-twin probes -> Stage 2 update (refit per probe batch)\nblind test on F7/F8 after the freeze tag",
        "#f6f6f6",
    )
    box(
        0.05,
        0.15,
        5.0,
        1.25,
        "Evaluation only (never seen by the selector)",
        "exhaustive oracle on a subset,"
        " baselines B0-B6\nregret, gain vs IBM default, QPU-seconds, paired tests\npre-registered (v1.0-frozen)",
        "#f6f6f6",
    )
    for x0, x1 in ((1.6, 1.85), (3.4, 3.65), (5.05, 5.3), (6.7, 6.95), (8.4, 8.6)):
        arrow(x0, 2.6, x1, 2.6)
    arrow(7.7, 1.4, 7.7, 1.9)
    arrow(6.0, 1.4, 6.0, 1.9)
    arrow(8.0, 1.9, 8.0, 1.4, dashed=True)
    return _save(fig, "fig1_architecture")


# --------------------------------------------------------------------------- figure 2


def fig2_heatmap() -> Path:
    df = hardware_rows("oracle")
    table = oracle_table(df, "hw")
    stats = h1_statistics(table)
    title = f"Figure 2. Regret of every arm on {QPU_A} (oracle set)"
    path = plot_heatmap(table, OUT / "fig2_heatmap_hw", title, stats=stats)
    (OUT / "fig2_heatmap_hw.json").write_text(json.dumps(stats, indent=1, default=float))
    return path


# --------------------------------------------------------------------------- figure 3


def fig3_regret_cdf() -> Path:
    df = hardware_rows("oracle")
    b4 = b4_arm(hardware_rows("b4"))
    picks = baseline_picks(df, "hw", b4=b4)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    summary = {"n_circuits": int(len(picks)), "b4_arm": b4, "policies": {}}
    for k in ("B1", "B4", "B2", "B3", "B0", "B5"):
        r = np.sort(picks[f"{k}_regret"].to_numpy(dtype=float))
        p = np.arange(1, len(r) + 1) / len(r)
        lw = 2.0 if k in ("B1", "B4") else 1.2
        ls = "--" if k == "B5" else "-"
        ax.step(r, p, where="post", color=POLICY_COLORS[k], lw=lw, ls=ls, label=POLICY_NAMES[k])
        summary["policies"][k] = {"median_regret": float(np.median(r)), "mean_regret": float(r.mean())}
    ax.set_xlabel("regret (decades of MSE above the circuit's best arm)", fontsize=8, color=INK)
    ax.set_ylabel("fraction of circuits", fontsize=8, color=INK)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.02)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(
        f"Figure 3. Regret per policy, {QPU_A}, {len(picks)} oracle circuits\n(blind test: Q-RACE added after P3)",
        fontsize=9,
        loc="left",
    )
    (OUT / "fig3_regret_cdf.json").write_text(json.dumps(summary, indent=1))
    return _save(fig, "fig3_regret_cdf")


# --------------------------------------------------------------------------- figure 4


def build_sim_vs_hw(qrd: Path) -> Path:
    """Join simulated (D2.1 training rows) and measured y for every hardware oracle circuit x arm."""
    from qrace.data import load_dataset

    hw = hardware_rows("oracle")
    cols = ["circuit_id", "arm_id", "regime", "y"]
    sim = load_dataset(qrd)  # training rows only: the sealed files are never read here
    sim = sim[sim["circuit_id"].isin(set(hw["circuit_id"]))][cols]
    wide = sim.pivot_table(index=["circuit_id", "arm_id"], columns="regime", values="y").add_prefix("y_sim_")
    h = hw.groupby(["circuit_id", "arm_id"]).agg(
        family=("family", "first"), n_qubits=("n_qubits", "first"), backend=("backend", "first"), y_hw=("y", "mean")
    )
    out = h.join(wide, how="inner").reset_index()
    SIM_VS_HW.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SIM_VS_HW, index=False)
    return SIM_VS_HW


def fig4_sim_vs_hw() -> Path:
    from scipy.stats import spearmanr

    d = pd.read_csv(SIM_VS_HW)
    sim_cols = [c for c in d.columns if c.startswith("y_sim_")]
    d["y_sim_mean"] = d[sim_cols].mean(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax = axes[0]
    for fam, g in d.groupby("family"):
        ax.scatter(g["y_sim_A"], g["y_hw"], s=7, alpha=0.6, label=fam)
    lo = float(min(d["y_sim_A"].min(), d["y_hw"].min())) - 0.1
    hi = float(max(d["y_sim_A"].max(), d["y_hw"].max())) + 0.1
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("simulated log10 MSE (regime A)", fontsize=8)
    ax.set_ylabel(f"measured log10 MSE ({QPU_A})", fontsize=8)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, markerscale=2)
    rho_all = spearmanr(d["y_sim_A"], d["y_hw"]).statistic
    bias = float((d["y_hw"] - d["y_sim_A"]).mean())
    ax.set_title(f"a. Every circuit x arm: Spearman {rho_all:.2f}, mean gap {bias:+.2f}", fontsize=8.5, loc="left")

    ax = axes[1]
    per_variant = {}
    for c in sim_cols:
        rhos = []
        for _, g in d.groupby("circuit_id"):
            if g[c].notna().sum() >= 10:
                rhos.append(spearmanr(g[c], g["y_hw"]).statistic)
        per_variant[c.removeprefix("y_sim_")] = np.array(rhos, dtype=float)
    names = list(per_variant)
    ax.boxplot(
        [per_variant[n] for n in names],
        tick_labels=names,
        widths=0.55,
        showfliers=False,
        medianprops=dict(color=POLICY_COLORS["B1"]),
    )
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("per-circuit Spearman rho of arm rankings\n(simulation vs hardware)", fontsize=8)
    ax.tick_params(axis="x", rotation=45)
    _style(ax)
    ax.set_title("b. Does simulation rank the 24 arms like hardware?", fontsize=8.5, loc="left")
    fig.suptitle(
        "Figure 4. Sim-to-real gap before correction (Stage-2 predictions added at D2.5)", fontsize=9, x=0.01, ha="left"
    )
    fig.tight_layout()
    summary = {
        "n_pairs": int(len(d)),
        "n_circuits": int(d["circuit_id"].nunique()),
        "spearman_all_regime_A": float(rho_all),
        "mean_gap_hw_minus_sim_A": bias,
        "median_rank_rho_per_variant": {k: float(np.nanmedian(v)) for k, v in per_variant.items()},
    }
    (OUT / "fig4_sim_vs_hw.json").write_text(json.dumps(summary, indent=1))
    return _save(fig, "fig4_sim_vs_hw")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--qrd", type=Path, help="QRD v1 directory (rebuilds the sim-vs-hardware table)")
    ap.add_argument("--only", nargs="*", type=int, choices=[1, 2, 3, 4])
    args = ap.parse_args(argv)
    if args.qrd:
        print("wrote", build_sim_vs_hw(args.qrd))
    figs = {1: fig1_architecture, 2: fig2_heatmap, 3: fig3_regret_cdf, 4: fig4_sim_vs_hw}
    for k in args.only or figs:
        print("wrote", figs[k]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
