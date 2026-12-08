"""Aggregation across replicates.

Two kinds of interval, never mixed:
  p05_runs / p95_runs  empirical spread of individual run-generations (how variable one run is);
  ci95_lo / ci95_hi    t confidence interval for a mean across independent replicates.
"""
import numpy as np
import pandas as pd
from scipy import stats

NAN = float("nan")


def to_frame(results):
    """{replicate: per-generation records} -> DataFrame with a replicate column."""
    return pd.DataFrame([{"replicate": r, **m} for r, recs in results.items() for m in recs])


def late_window(df, frac=0.2):
    """Final `frac` of generations (§M4 horizon reporting)."""
    G = df["generation"].max() + 1
    return df[df["generation"] >= G - max(1, int(round(frac * G)))]


def mean_ci(x, level=0.95):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return NAN, NAN, NAN, 0
    m = float(x.mean())
    if n < 2:
        return m, NAN, NAN, n
    half = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half, n


def describe_runs(df, metrics):
    """Per metric: spread across run-generations plus a CI for the mean of replicate means."""
    rows = []
    for k in metrics:
        v = df[k].to_numpy(float)
        ok = v[~np.isnan(v)]
        m, lo, hi, n_reps = mean_ci(df.groupby("replicate")[k].mean())
        q = np.quantile(ok, [0.05, 0.5, 0.95]) if len(ok) else [NAN] * 3
        rows.append({"metric": k, "n": len(v), "n_nan": len(v) - len(ok),
                     "median": q[1], "p05_runs": q[0], "p95_runs": q[2],
                     "mean": m, "ci95_lo": lo, "ci95_hi": hi, "n_reps": n_reps})
    return pd.DataFrame(rows)


def paired_effect(df_a, df_b, metric):
    """Mean per-replicate difference (b - a) with a 95% t-CI. Replicate r of a and b share random inputs."""
    d = (df_b.groupby("replicate")[metric].mean() - df_a.groupby("replicate")[metric].mean()).dropna()
    m, lo, hi, n = mean_ci(d)
    return {"metric": metric, "effect": m, "ci95_lo": lo, "ci95_hi": hi, "n_reps": n}


# ---------------------------------------------------------------- invasion (Milestone 3)
def classify(lo, hi):
    if np.isnan(lo) or np.isnan(hi):
        return "undefined"
    return "invasion-supported" if lo > 0 else "resistant" if hi < 0 else "unresolved"


def invasion_summary(df, keys, control="control", n_panel=9):
    """Per (keys, mutant): s_mut and the matched effect, s_mut minus the control's s_mut in the same replicate.

    The control (a = b = 0) has E[s_mut] = 0 by exchangeability, so the matched effect estimates the same
    quantity with the shared strength luck removed. ci95 is per mutant; sim_lo/sim_hi are Bonferroni
    intervals across the n_panel expressed mutants, for whole-panel claims.
    """
    ctrl = df[df["mutant"] == control].set_index(keys + ["replicate"])["s_mut"]
    rows = []
    for k, g in df.groupby(keys + ["mutant"], sort=False):
        s = g.set_index(keys + ["replicate"])["s_mut"]
        diff = s - ctrl.reindex(s.index)
        m, lo, hi, n = mean_ci(s)
        dm, dlo, dhi, _ = mean_ci(diff)
        _, slo, shi, _ = mean_ci(diff, 1 - 0.05 / n_panel)
        rows.append({**dict(zip(keys + ["mutant"], k)), "n": len(g), "n_undefined": int(s.isna().sum()),
                     "n_fallback": int(g["fallback"].sum()),
                     "s_mut": m, "s_ci95_lo": lo, "s_ci95_hi": hi,
                     "effect": dm, "ci95_lo": dlo, "ci95_hi": dhi, "sim_lo": slo, "sim_hi": shi,
                     "class": "neutral control" if k[-1] == control
                     else "never expressed" if g["expressed_mut"].max() == 0  # phenotypically identical to residents
                     else classify(dlo, dhi),
                     "d_mut": g["d_mut"].mean(), "expressed_mut": g["expressed_mut"].mean(),
                     "cost_mut": g["cost_mut"].mean(), "frac_net_zero": g["frac_net_zero"].mean()})
    return pd.DataFrame(rows)


def panel_classification(summary, keys, control="control"):
    """Whole-panel call per grid point from the simultaneous intervals of the expressed mutants."""
    rows = []
    for k, g in summary[~summary["class"].isin(["neutral control", "never expressed"])].groupby(keys, sort=False):
        up, down = g["sim_lo"] > 0, g["sim_hi"] < 0
        call = "invasion-supported" if up.any() else "resistant" if down.all() else "unresolved"
        rows.append({**dict(zip(keys, k)), "panel_class": call, "n_invading": int(up.sum()),
                     "n_resisted": int(down.sum()), "invaders": " ".join(g.loc[up, "mutant"])})
    return pd.DataFrame(rows)


def plot_invasion_heatmaps(summary, path, mutants, title):
    """Small multiples of the matched effect over (C_fight, kappa). Diverging blue <-> gray <-> red, centered on 0.
    Cell marks repeat the per-mutant 95% call so sign is never read from color alone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#84b9f3", "#efefef", "#f59a9a", "#b3201f"])
    Cs, ks = sorted(summary["C_fight"].unique()), sorted(summary["kappa"].unique())
    lim = min(1.0, np.nanmax(np.abs(summary.loc[summary["mutant"].isin(mutants), "effect"])))
    norm = TwoSlopeNorm(0.0, -lim, lim)
    ncol = 3
    fig, axes = plt.subplots(-(-len(mutants) // ncol), ncol, figsize=(4.2 * ncol, 3.6 * -(-len(mutants) // ncol)),
                             squeeze=False, constrained_layout=True)
    for ax, mut in zip(axes.flat, mutants):
        g = summary[summary["mutant"] == mut].set_index(["kappa", "C_fight"])
        Z = np.array([[g.loc[(k, C), "effect"] for C in Cs] for k in ks])
        im = ax.imshow(Z, origin="lower", cmap=cmap, norm=norm, aspect="auto")
        for yi, k in enumerate(ks):
            for xi, C in enumerate(Cs):
                mark = {"invasion-supported": "+", "resistant": "−"}.get(g.loc[(k, C), "class"], "")
                ax.text(xi, yi, mark, ha="center", va="center", fontsize=9, color="#191919")
        ax.set_title(mut, fontsize=10, color="#191919")
        ax.set_xticks(range(len(Cs)), [f"{C:g}" for C in Cs], fontsize=7, color="#666666")
        ax.set_yticks(range(len(ks)), [f"{k:g}" for k in ks], fontsize=7, color="#666666")
        ax.set_xlabel("fight cost C_fight", fontsize=8, color="#666666")
        ax.set_ylabel("deceit cost κ", fontsize=8, color="#666666")
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in list(axes.flat)[len(mutants):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, extend="both" if lim < 1.0 else "neither")
    cb.set_label("matched s_mut (mutant − control)", fontsize=8, color="#666666")
    cb.outline.set_visible(False)
    fig.suptitle(f"{title}\n+ invasion supported (95% CI > 0)   − resistant (95% CI < 0)   blank unresolved",
                 fontsize=10, color="#191919")
    fig.savefig(path, dpi=150)
    plt.close(fig)
