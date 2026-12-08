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
    """Final `frac` of generations (late-window horizon reporting)."""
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


# ---------------------------------------------------------------- invasion tests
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


# ---------------------------------------------------------------- deceit evolution sweep
def window(df, stop, frac=0.2):
    """Generations [stop - frac*stop, stop): the late window of a run of `stop` generations."""
    return df[(df["generation"] >= stop - int(round(frac * stop))) & (df["generation"] < stop)]


def replicate_means(df, keys, metrics):
    """Per (keys, replicate) mean of each metric over the rows given (NaN generations skipped)."""
    return df.groupby(keys + ["replicate"])[metrics].mean()


def window_change(df, keys, metric):
    """Per (keys, replicate): fitted linear change of `metric` across the rows' generation span."""
    def fit(g):
        ok = g[metric].notna()
        if ok.sum() < 2:
            return NAN
        gen = g.loc[ok, "generation"]
        return np.polyfit(gen, g.loc[ok, metric], 1)[0] * (gen.max() - gen.min())
    return df.groupby(keys + ["replicate"]).apply(fit)


def late_summary(df, keys, metrics, G, frac=0.2):
    """Per (keys, metric): late-window replicate means (mean, CI, spread), NaN share, endpoint, late change."""
    late = window(df, G, frac)
    reps = replicate_means(late, keys, metrics)
    end = df[df["generation"] == G - 1]
    rows = []
    for k, g in reps.groupby(level=list(range(len(keys)))):
        k = k if isinstance(k, tuple) else (k,)
        sel = (late[keys] == pd.Series(dict(zip(keys, k)))).all(axis=1)
        esel = (end[keys] == pd.Series(dict(zip(keys, k)))).all(axis=1)
        for m in metrics:
            mean, lo, hi, n = mean_ci(g[m])
            v = g[m].dropna()
            e = end.loc[esel, m].dropna()
            ch = mean_ci(window_change(late[sel], keys, m)) if m in ("mean_d", "rho_display", "mean_a", "mean_b", "mean_beta1") else (NAN,) * 4
            rows.append({**dict(zip(keys, k)), "metric": m, "late_mean": mean, "ci95_lo": lo, "ci95_hi": hi, "n_reps": n,
                         "p05_reps": v.quantile(0.05) if len(v) else NAN, "p95_reps": v.quantile(0.95) if len(v) else NAN,
                         "nan_frac": float(late.loc[sel, m].isna().mean()),
                         "end_mean": e.mean() if len(e) else NAN,
                         "end_p05": e.quantile(0.05) if len(e) else NAN, "end_p95": e.quantile(0.95) if len(e) else NAN,
                         "late_change": ch[0], "late_change_lo": ch[1], "late_change_hi": ch[2]})
    return pd.DataFrame(rows)


def band(lo, hi, tol):
    """'above' if the CI lies above +tol, 'below' if below -tol, 'within' if inside [-tol, tol], else 'unresolved'."""
    if np.isnan(lo) or np.isnan(hi):
        return "undefined"
    return "above" if lo > tol else "below" if hi < -tol else "within" if -tol <= lo and hi <= tol else "unresolved"


def outcome_axes(point_reps, neutral_reps, rho_honest, nan_frac, tol):
    """Separate-axis description of one grid point from its late-window replicate means (deceit sweep).

    point_reps / neutral_reps: DataFrames indexed by replicate (matched by replicate, so differences are paired).
    """
    m, lo, hi, _ = mean_ci((point_reps["mean_d"] - neutral_reps["mean_d"]).dropna())
    inflation = "elevated" if lo > tol["inflation"] else "low" if hi < tol["inflation"] else "unresolved"
    thr = rho_honest - tol["rho"]
    rm, rlo, rhi, _ = mean_ci(point_reps["rho_display"])
    rank = ("undefined" if nan_frac["rho_display"] > 0.5 else
            "retained" if rlo > thr else "degraded" if rhi < thr else "unresolved")
    cm, clo, chi, _ = mean_ci(point_reps["rho_deceit"])
    cond = ("no expression" if nan_frac["rho_deceit"] > 0.5 else
            "positive" if clo > 0 else "negative" if chi < 0 else "unresolved")
    return {"inflation": inflation, "d_minus_neutral": m, "d_minus_neutral_lo": lo, "d_minus_neutral_hi": hi,
            "rank_order": rank, "rho_display": rm, "rho_display_lo": rlo, "rho_display_hi": rhi, "rho_honest": rho_honest,
            "condition_dependence": cond, "rho_deceit": cm, "rho_deceit_lo": clo, "rho_deceit_hi": chi}


def plot_metric_heatmaps(table, specs, path, title):
    """Grid heatmaps over (C_fight, kappa), one panel per metric. table: late_summary rows.
    specs: [(metric, label, 'seq' | 'div')]. Cell text is the 95% CI half-width; hatched cells are mostly NaN."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

    seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    div = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#84b9f3", "#efefef", "#f59a9a", "#b3201f"])
    Cs, ks = sorted(table["C_fight"].unique()), sorted(table["kappa"].unique())
    ncol = 3
    nrow = -(-len(specs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.8 * nrow), squeeze=False, constrained_layout=True)
    for ax, (metric, label, kind) in zip(axes.flat, specs):
        g = table[table["metric"] == metric].set_index(["kappa", "C_fight"])
        Z = np.array([[g.loc[(k, C), "late_mean"] for C in Cs] for k in ks])
        HW = np.array([[(g.loc[(k, C), "ci95_hi"] - g.loc[(k, C), "ci95_lo"]) / 2 for C in Cs] for k in ks])
        NF = np.array([[g.loc[(k, C), "nan_frac"] for C in Cs] for k in ks])
        if kind == "div":
            lim = max(np.nanmax(np.abs(Z)), 1e-9)
            cmap, norm = div, TwoSlopeNorm(0.0, -lim, lim)
        else:
            cmap, norm = seq, Normalize(np.nanmin(Z), np.nanmax(Z))
        im = ax.imshow(np.ma.masked_invalid(Z), origin="lower", cmap=cmap, norm=norm, aspect="auto")
        for yi in range(len(ks)):
            for xi in range(len(Cs)):
                if NF[yi, xi] > 0.5 or np.isnan(Z[yi, xi]):
                    ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, hatch="///", edgecolor="#9c9c9c", lw=0))
                if not np.isnan(HW[yi, xi]):
                    light = norm(Z[yi, xi]) > 0.65 if kind == "seq" else abs(norm(Z[yi, xi]) - 0.5) > 0.35
                    ax.text(xi, yi, f"±{HW[yi, xi]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="#ffffff" if light else "#191919")
        ax.set_title(label, fontsize=10, color="#191919")
        ax.set_xticks(range(len(Cs)), [f"{C:g}" for C in Cs], fontsize=7, color="#666666")
        ax.set_yticks(range(len(ks)), [f"{k:g}" for k in ks], fontsize=7, color="#666666")
        ax.set_xlabel("fight cost C_fight", fontsize=8, color="#666666")
        ax.set_ylabel("deceit cost κ", fontsize=8, color="#666666")
        for spine in ax.spines.values():
            spine.set_visible(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, colors="#666666")
    for ax in list(axes.flat)[len(specs):]:
        ax.axis("off")
    fig.suptitle(f"{title}\ncolor = mean of replicate late-window means; cell text = 95% CI half-width; hatched = >50% NaN",
                 fontsize=10, color="#191919")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def dynamics_checks(p, inits, H_mid, H_end, tol, metrics=(("mean_d", "change_d"), ("rho_display", "change_rho"))):
    """Horizon, late-slope and initialization checks for one point. p: its rows for every init (run to H_end).
    metrics: (metric, tolerance key in tol) pairs. Every comparison is paired by replicate (same seed and
    replicate index across inits and horizons)."""
    rows = []
    for metric, key in metrics:
        t = tol[key]
        late = {i: replicate_means(window(p[p["init"] == i], H_end), [], [metric])[metric] for i in inits}
        for i in inits:
            mid = replicate_means(window(p[p["init"] == i], H_mid), [], [metric])[metric]
            for check, x in ((f"G{H_mid}->G{H_end}", late[i] - mid),
                             (f"late change G{H_end}", window_change(window(p[p["init"] == i], H_end), [], metric))):
                m, lo, hi, n = mean_ci(x.dropna())
                rows.append({"metric": metric, "check": check, "init": i, "mean": m, "ci95_lo": lo, "ci95_hi": hi,
                             "tol": t, "band": band(lo, hi, t)})
        for a_i, b_i in ((a, b) for n_a, a in enumerate(inits) for b in inits[n_a + 1:]):
            m, lo, hi, n = mean_ci((late[b_i] - late[a_i]).dropna())
            rows.append({"metric": metric, "check": f"init {b_i} - {a_i} at G{H_end}", "init": "", "mean": m,
                         "ci95_lo": lo, "ci95_hi": hi, "tol": t, "band": band(lo, hi, t)})
    return pd.DataFrame(rows)


def dynamics_label(checks):
    moved = checks["band"].isin(["above", "below"])
    is_init = checks["check"].str.startswith("init ")
    if (moved & ~is_init).any():
        return "transient"
    if (moved & is_init).any():
        return "initialization-dependent"
    return "approximately stationary" if (checks["band"] == "within").all() else "unresolved"


def plot_k_response(summary, specs, path, title):
    """Late-window mean (95% CI bars) against bystander count k, one line per (C_fight, kappa) point.
    Series carry a fixed color and a distinct marker plus the legend, so identity never rests on color; series are
    dodged sideways so their CI bars do not overlap. The numbers are in summary.csv / k_effects.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors, markers = ["#257de0", "#f47230", "#00b894", "#f2a600"], ["o", "s", "D", "^"]
    points = sorted(set(zip(summary["C_fight"], summary["kappa"])))
    ks = sorted(summary["k_bystanders"].unique())
    ncol = 3
    nrow = -(-len(specs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.8 * ncol, 3.5 * nrow), squeeze=False, constrained_layout=True)
    for ax, (metric, label) in zip(axes.flat, specs):
        for n, ((C, kp), col, mk) in enumerate(zip(points, colors, markers)):
            g = summary[(summary["metric"] == metric) & (summary["C_fight"] == C) & (summary["kappa"] == kp)]
            g = g.sort_values("k_bystanders")
            x = g["k_bystanders"].to_numpy() + 0.22 * (n - (len(points) - 1) / 2)
            y = g["late_mean"].to_numpy()
            name = f"C={C:g}, κ={kp:g}"
            ax.errorbar(x, y, yerr=[y - g["ci95_lo"].to_numpy(), g["ci95_hi"].to_numpy() - y], color=col, marker=mk,
                        ms=8, lw=2, capsize=3, mec="#ffffff", mew=1.2, label=name)
        ax.set_title(label, fontsize=10, color="#191919")
        ax.set_xticks(ks, [str(k) for k in ks], fontsize=7, color="#666666")
        ax.tick_params(axis="y", labelsize=7, colors="#666666")
        ax.set_xlim(min(ks) - 0.8, max(ks) + 0.8)
        ax.set_xlabel("bystanders per resolved encounter, k", fontsize=8, color="#666666")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9c9c9c")
    for ax in list(axes.flat)[len(specs):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(points), fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, color="#191919")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Phase 3: receiver color sensitivity
def sensitivity_band(lo, hi, start, tol, lost):
    """Late mean beta1 against its starting value: 'lost' (CI below `lost`), 'reduced' / 'increased' (CI beyond
    start -/+ tol), 'near start' (CI inside start +/- tol), else 'unresolved'."""
    if np.isnan(lo) or np.isnan(hi):
        return "undefined"
    return ("lost" if hi < lost else "reduced" if hi < start - tol else "increased" if lo > start + tol else
            "near start" if start - tol <= lo and hi <= start + tol else "unresolved")


def zigzag(x, amp):
    """Alternating moves of at least `amp` in series x (a zigzag filter).
    Returns (legs, peak indices): a monotone trend gives 1 leg, one excursion out and back 2, two full cycles 4."""
    legs, direction, hi, lo, hi_t, lo_t, peaks = 0, 0, x[0], x[0], 0, 0, []
    for t, v in enumerate(x):
        if direction == 0:
            if v > hi:
                hi, hi_t = v, t
            if v < lo:
                lo, lo_t = v, t
            if v - lo >= amp:
                direction, legs, hi, hi_t = 1, 1, v, t
            elif hi - v >= amp:
                direction, legs, lo, lo_t = -1, 1, v, t
        elif direction == 1:
            if v > hi:
                hi, hi_t = v, t
            elif hi - v >= amp:
                peaks.append(hi_t)
                direction, legs, lo, lo_t = -1, legs + 1, v, t
        else:
            if v < lo:
                lo, lo_t = v, t
            elif v - lo >= amp:
                direction, legs, hi, hi_t = 1, legs + 1, v, t
    return legs, peaks


def oscillation_screen(df, keys, metrics, amp, block=25):
    """Per (keys, metric): share of replicates whose `block`-generation means show >= 2 full cycles of amplitude
    >= amp (4 zigzag legs) and the spread of their peak-to-peak periods. A screen, not a test: read it with the
    replicate trajectories and the same screen applied to the neutral reference."""
    rows = []
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        for m in metrics:
            legs, periods = [], []
            for _, r in g.groupby("replicate"):
                x = r.groupby(r["generation"] // block)[m].mean().to_numpy()
                n, peaks = zigzag(x, amp)
                legs.append(n)
                if len(peaks) >= 2:
                    periods.append(float(np.median(np.diff(peaks))) * block)
            legs, periods = np.array(legs), np.array(periods)
            med = float(np.median(periods)) if len(periods) else NAN
            iqr = float(np.subtract(*np.percentile(periods, [75, 25]))) if len(periods) else NAN
            rows.append({**dict(zip(keys, k)), "metric": m, "amp": amp, "block": block, "n_reps": len(legs),
                         "mean_legs": float(legs.mean()), "frac_repeated": float(np.mean(legs >= 4)),
                         "n_with_period": len(periods), "period_median": med, "period_iqr": iqr,
                         "period_dispersion": iqr / med if len(periods) else NAN})
    return pd.DataFrame(rows)


def oscillating(screen, min_frac=0.5, max_dispersion=0.5):
    """Recurrent-oscillation call for one point: every metric in `screen` repeats within most runs with a
    consistent period across replicates."""
    return bool(len(screen)) and bool(((screen["frac_repeated"] >= min_frac) &
                                       (screen["period_dispersion"] <= max_dispersion)).all())


def trust_outcome(sensitivity, rank, dynamics, oscillation, beta_moved):
    """Receiver co-evolution outcome categories for one point, from per-init calls at the longest horizon.
    sensitivity, rank: lists over inits; beta_moved: any beta1 horizon/late/init check beyond tolerance."""
    if oscillation:
        return "recurrent oscillation"
    if all(x == "lost" for x in sensitivity) and not beta_moved:
        return "loss of color sensitivity"
    if (all(x == "retained" for x in rank) and all(x in ("near start", "increased") for x in sensitivity)
            and dynamics != "transient"):
        return "persistent informative signaling"
    return "transient" if dynamics == "transient" else "unresolved"


def _style(ax, title=None, xlabel=None):
    if title:
        ax.set_title(title, fontsize=9, color="#191919")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color="#666666")
    ax.tick_params(labelsize=7, colors="#666666")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")


def plot_arm_trajectories(df, panels, specs, path, title):
    """Mean across replicates (95% CI band) against generation. Rows = metrics, columns = panels.
    df has 'panel' and 'arm' columns; arms are drawn in a fixed color order with a legend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    colors = {"evolving": "#257de0", "fixed": "#f47230"}
    names = {"evolving": "receivers evolve (σ_β > 0)", "fixed": "receivers fixed at β1 = 1"}
    fig, axes = plt.subplots(len(specs), len(panels), figsize=(2.9 * len(panels), 2.4 * len(specs)),
                             squeeze=False, sharex=True, sharey="row", constrained_layout=True)
    for col, panel in enumerate(panels):
        for row, (metric, label) in enumerate(specs):
            ax = axes[row, col]
            for arm, color in colors.items():
                g = df[(df["panel"] == panel) & (df["arm"] == arm)].groupby("generation")[metric]
                if not len(g):
                    continue
                m, sd, n = g.mean(), g.std(), g.count()
                hw = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * sd / np.sqrt(n)
                ax.fill_between(m.index, m - hw, m + hw, color=color, alpha=0.18, lw=0)
                ax.plot(m.index, m, color=color, lw=2, label=names[arm])
            _style(ax, panel if row == 0 else None, "generation" if row == len(specs) - 1 else None)
            if col == 0:
                ax.set_ylabel(label, fontsize=8, color="#666666")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, color="#191919")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_replicate_trajectories(df, panels, specs, path, title, smooth=10):
    """Every replicate's trajectory (centered `smooth`-generation moving average), one thin line each, so
    within-run oscillation or single excursions are visible. Single series: no legend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(specs), len(panels), figsize=(2.9 * len(panels), 2.4 * len(specs)),
                             squeeze=False, sharex=True, sharey="row", constrained_layout=True)
    for col, panel in enumerate(panels):
        for row, (metric, label) in enumerate(specs):
            ax = axes[row, col]
            for _, r in df[df["panel"] == panel].groupby("replicate"):
                y = r.set_index("generation")[metric].rolling(smooth, center=True, min_periods=1).mean()
                ax.plot(y.index, y, color="#257de0", lw=0.7, alpha=0.35)
            _style(ax, panel if row == 0 else None, "generation" if row == len(specs) - 1 else None)
            if col == 0:
                ax.set_ylabel(label, fontsize=8, color="#666666")
    fig.suptitle(title, fontsize=10, color="#191919")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_final_distributions(final, panels, specs, path, title, bins=40):
    """Histograms of individual traits in the final population, pooled over replicates: evolving receivers as
    filled bars, fixed receivers as an outline, legend present. Rows = traits, columns = panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(specs), len(panels), figsize=(2.9 * len(panels), 2.2 * len(specs)),
                             squeeze=False, constrained_layout=True)
    for row, (trait, label) in enumerate(specs):
        vals = final[trait].to_numpy()
        lo, hi = np.nanpercentile(vals, [0.5, 99.5])
        edges = np.linspace(lo, hi if hi > lo else lo + 1, bins + 1)
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ev = final[(final["panel"] == panel) & (final["arm"] == "evolving")][trait].clip(edges[0], edges[-1])
            fx = final[(final["panel"] == panel) & (final["arm"] == "fixed")][trait].clip(edges[0], edges[-1])
            if not len(fx) and np.ptp(ev) == 0:  # trait does not vary (e.g. no deceit in honest-sender controls)
                ax.text(0.5, 0.5, f"all {label} = {ev.iloc[0]:g}", ha="center", va="center", fontsize=8,
                        color="#666666", transform=ax.transAxes)
                ax.axis("off")
                if row == 0:
                    ax.set_title(panel, fontsize=9, color="#191919")
                continue
            ax.hist(ev, edges, color="#257de0", alpha=0.85, edgecolor="#ffffff", lw=0.3,
                    label="receivers evolve (σ_β > 0)")
            if len(fx) and np.ptp(fx) == 0:  # constant trait: a line, so its spike does not flatten the histogram
                ax.axvline(fx.iloc[0], color="#f47230", lw=2, label="receivers fixed at β1 = 1")
            elif len(fx):
                ax.hist(fx, edges, histtype="step", color="#f47230", lw=1.5, label="receivers fixed at β1 = 1")
            _style(ax, panel if row == 0 else None, label)
            ax.set_yticks([])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, color="#191919")
    fig.savefig(path, dpi=150)
    plt.close(fig)
