"""Report figures: long-horizon trajectories, receiver co-evolution, honest-signaling effects and the
extension effects, plus copies of the result heatmaps, all written to report/figures.

Run from the repo root: python3 report/make_figures.py
"""
import shutil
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
    fig.savefig(OUT / "trajectories.pdf", metadata={"CreationDate": None})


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


BASE = Path("results/baseline_calibration/paired_effects.csv")
VARIANTS = [("default", "Default"), ("gamma1", "$\\gamma = 1$"), ("gamma5", "$\\gamma = 5$"),
            ("beta2_0", "No rank memory"), ("F0_5", "$F_0 = 5$"), ("F0_20", "$F_0 = 20$"),
            ("T250", "$T = 250$"), ("T1000", "$T = 1000$")]
COST_COLORS = {0.0: "#9ecae1", 0.5: "#6baed6", 1.5: "#2171b5", 3.0: "#08306b"}


def _dot(ax, x, y, lo, hi, color, marker="o", size=4):
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=marker, color=color, ms=size, lw=1, capsize=0)


def baseline():
    """Honest minus no signaling, paired by replicate, for every sensitivity variant. Behavior does not depend on
    C_fight, so behavioral effects are drawn once; net fitness is drawn at each fight cost."""
    df = pd.read_csv(BASE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True, constrained_layout=True)
    y = {v: -i for i, (v, _) in enumerate(VARIANTS)}
    for metric, color, off, name in (("fight_rate", "#257de0", 0.12, "Fight rate"),
                                     ("wrong_flee_rate", "#f47230", -0.12, "Wrong-flee rate")):
        g = df[(df.metric == metric) & (df.C_fight == 1.5)]
        for _, r in g.iterrows():
            _dot(axes[0], r.effect, y[r.variant] + off, r.ci95_lo, r.ci95_hi, color)
        axes[0].plot([], [], "o", color=color, ms=4, label=name)
    g = df[df.metric == "mean_F_net"]
    for i, (C, color) in enumerate(COST_COLORS.items()):
        for _, r in g[g.C_fight == C].iterrows():
            _dot(axes[1], r.effect, y[r.variant] + 0.24 - 0.16 * i, r.ci95_lo, r.ci95_hi, color)
        axes[1].plot([], [], "o", color=color, ms=4, label=f"$C_{{fight}} = {C:g}$")
    axes[0].set_yticks(list(y.values()), [lab for _, lab in VARIANTS])
    for ax, title in zip(axes, ("Change in encounter outcomes", "Change in mean net fitness")):
        ax.axvline(0, color="black", lw=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Honest minus no signaling")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    fig.savefig(OUT / "baseline_effects.pdf", metadata={"CreationDate": None})


# (heading, effects file, parameter column, values shown, label format)
EXTENSIONS = [("Eavesdropping", "results/eavesdropping/k_effects.csv", "k_bystanders", [2, 5, 10], "$k = {:g}$"),
              ("Reserve dependence", "results/reserve_dependence/beta3_effects.csv", "beta3", [1, 2, 4],
               "$\\beta_3 = {:g}$"),
              ("Death", "results/within_generation_death/death_effects.csv", "death", [True], "death")]
STARTS = [("honest", "Honest start", "#257de0", "o"), ("flat_inflated", "Flat-inflated start", "#f47230", "s"),
          ("positive_slope", "Strength-scaled start", "#2a9d8f", "^")]
EXT_METRICS = [("mean_d", "Mean deceit $\\bar d$"), ("rho_display", "Display honesty $\\rho_{display}$"),
               ("frac_net_zero", "Share at zero fitness")]


def extensions():
    """Paired effects at generation 1000 (final 20%) of each extension against its own baseline, every start."""
    rows, labels, heads, yy = [], [], [], 0
    for head, path, param, values, fmt in EXTENSIONS:
        df = pd.read_csv(path)
        df = df[df.horizon == 1000]
        heads.append((yy + 1, head))
        for (C, k), _ in df.groupby(["C_fight", "kappa"]):
            for v in values:
                rows.append((yy, df[(df.C_fight == C) & (df.kappa == k) & (df[param] == v)]))
                labels.append(f"({C:g}, {k:g}) " + fmt.format(v))
                yy -= 1
        yy -= 1
    fig, axes = plt.subplots(1, 3, figsize=(10, 6.6), sharey=True, constrained_layout=True)
    for ax, (metric, title) in zip(axes, EXT_METRICS):
        for y, g in rows:
            for j, (init, _, color, marker) in enumerate(STARTS):
                r = g[(g.metric == metric) & (g.init == init)]
                if len(r):
                    r = r.iloc[0]
                    _dot(ax, r.effect, y + 0.25 - 0.25 * j, r.ci95_lo, r.ci95_hi, color, marker, 3.5)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Change from baseline")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks([y for y, _ in rows], labels, fontsize=8)
    axes[0].set_ylim(yy + 0.5, 1.5)
    for y, head in heads:
        axes[0].text(-0.02, y, head, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=9, fontweight="bold")
    for _, name, color, marker in STARTS:
        axes[0].plot([], [], marker, color=color, ms=4, label=name)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(OUT / "extensions.pdf", metadata={"CreationDate": None})


COPIES = ["results/invasion/invasion_heatmaps.png", "results/deceit_sweep/sweep_heatmaps.png"]


if __name__ == "__main__":
    main()
    receivers()
    baseline()
    extensions()
    for f in COPIES:
        shutil.copy(f, OUT)
