"""Report figure: long-horizon trajectories from results/milestone4/extended.

Run from the repo root: python3 report/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXT = Path("results/milestone4/extended")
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


if __name__ == "__main__":
    main()
