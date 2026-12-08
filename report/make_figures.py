"""Report figures: long-horizon trajectories (results/deceit_sweep/long_horizons) and receiver co-evolution
(results/receiver_coevolution).

Run from the repo root: python3 report/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXT = Path("results/deceit_sweep/long_horizons")
OUT = Path("report/figures")

# (label, file, C_fight, kappa, color); honest initial genotype only
SERIES = [
    ("No deceit cost, $C=3$", "extended_timeseries.parquet", 3.0, 0.0, "#b2182b"),
    ("No deceit cost, $C=1.5$", "extended_timeseries.parquet", 1.5, 0.0, "#ef8a62"),
    ("$\\kappa=4$, $C=3$", "extended_timeseries.parquet", 3.0, 4.0, "#2166ac"),
    ("$\\kappa=32$, $C=1.5$", "extended_timeseries.parquet", 1.5, 32.0, "#67a9cf"),
    ("Neutral drift, $C=1.5$", "neutral_long_timeseries.parquet", 1.5, None, "#888888"),
]
PANELS = [("mean_d", "Mean deceit $\\bar d$"),
          ("rho_display", "Display honesty $\\rho_{display}$"),
          ("resource_rate", "Resource acquisition rate")]


def main():
    OUT.mkdir(exist_ok=True)
    cache = {}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    for label, fname, C, k, color in SERIES:
        df = cache.setdefault(fname, pd.read_parquet(EXT / fname))
        sel = (df.C_fight == C) & ((df.kappa == k) if k is not None else True)
        if "init" in df and df["init"].notna().any():
            sel &= df["init"] == "honest"
        g = df[sel].groupby("generation")
        for ax, (col, _) in zip(axes, PANELS):
            q = g[col].quantile([0.05, 0.95]).unstack()
            ax.fill_between(q.index, q[0.05], q[0.95], color=color, alpha=0.12, lw=0)
            ax.plot(g[col].mean(), color=color, lw=1.4, label=label)
    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Generation")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].axhline(0, color="black", lw=0.5)
    axes[0].legend(fontsize=7, frameon=False)
    fig.savefig(OUT / "trajectories.pdf")


RECV = Path("results/receiver_coevolution")
ARMS = [("evolving", "Receivers evolve", "#257de0", "-"), ("fixed", "Receivers fixed ($\\beta_1 = 1$)", "#f47230", "-"),
        ("honest_senders", "Receivers evolve, no deceit", "#888888", "--")]
POINTS = [(1.5, 0.0), (3.0, 0.0), (1.5, 1.0), (3.0, 4.0)]
ROWS = [("mean_beta1", "Color sensitivity $\\bar\\beta_1$"), ("mean_d", "Mean deceit $\\bar d$"),
        ("resource_rate", "Resource acquisition")]


def receivers():
    """Evolving vs fixed receivers at the four receiver co-evolution points, honest start; mean and 95% CI over replicates.
    The no-deceit control (same C_fight) is drawn in the sensitivity row only."""
    df = pd.read_parquet(RECV / "runs_timeseries.parquet")
    df = df[df["init"] == "honest"]
    fig, axes = plt.subplots(len(ROWS), len(POINTS), figsize=(10, 5.6), sharex=True, sharey="row",
                             constrained_layout=True)
    for col, (C, k) in enumerate(POINTS):
        for row, (metric, label) in enumerate(ROWS):
            ax = axes[row, col]
            for arm, name, color, ls in ARMS:
                if arm == "honest_senders" and metric != "mean_beta1":
                    continue
                sel = (df["arm"] == arm) & (df["C_fight"] == C) & ((df["kappa"] == k) | (arm == "honest_senders"))
                g = df[sel].groupby("generation")[metric]
                m, hw = g.mean(), 1.96 * g.std() / g.count() ** 0.5
                ax.fill_between(m.index, m - hw, m + hw, color=color, alpha=0.18, lw=0)
                ax.plot(m.index, m, color=color, ls=ls, lw=1.4, label=name)
            if row == 0:
                ax.set_title(f"$C_{{fight}} = {C:g}$, $\\kappa = {k:g}$", fontsize=10)
            if col == 0:
                ax.set_ylabel(label, fontsize=9)
            if row == len(ROWS) - 1:
                ax.set_xlabel("Generation")
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(OUT / "receivers.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
    receivers()
