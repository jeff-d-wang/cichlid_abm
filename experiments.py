"""Regimes, replicate runners, run records, and experiment drivers.

Run an experiment (writes results/<name>/):
    python3 experiments.py baseline_calibration | invasion | deceit_sweep | long_horizons | eavesdropping |
                           receiver_coevolution | reserve_dependence | within_generation_death
"""
import csv
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from analysis import (band, describe_runs, dynamics_checks, dynamics_label, invasion_summary, late_summary,
                      mean_ci, outcome_axes, plot_param_response, plot_metric_heatmaps, replicate_means, window, late_window, paired_effect, panel_classification,
                      plot_invasion_heatmaps, to_frame, oscillating, oscillation_screen, plot_arm_trajectories,
                      plot_final_distributions, plot_replicate_trajectories, sensitivity_band, trust_outcome)
from config import SimConfig
from model import STREAMS, CichlidSimulation


def run_replicate(cfg, seed, replicate):
    return CichlidSimulation(cfg, seed, replicate).run()


def run_configs(cfgs, seed, replicates, processes=1):
    """{name: {replicate: records}} for {name: SimConfig}. processes=None uses every core.
    Output depends only on (cfg, seed, replicate), never on scheduling."""
    tasks = [(name, r) for name in cfgs for r in replicates]
    args = ([cfgs[n] for n, _ in tasks], repeat(seed), [r for _, r in tasks])
    if processes == 1:
        out = list(map(run_replicate, *args))
    else:
        with ProcessPoolExecutor(processes) as ex:
            out = list(ex.map(run_replicate, *args))
    results = {name: {} for name in cfgs}
    for (name, r), records in zip(tasks, out):
        results[name][r] = records
    return results


def run_replicates(cfg, seed, replicates, processes=1):
    """{replicate: per-generation records} for one config."""
    return run_configs({"": cfg}, seed, list(replicates), processes)[""]


def code_version():
    here = Path(__file__).parent
    try:
        git = lambda *args: subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--", ":(glob)*.py", ":(glob)tests/*.py") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_manifest(out_dir, experiment_id, cfg, seed, **extra):
    """manifest.json: config, seed derivation, stream mapping, code and software versions, plus extras."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment_id": experiment_id,
        "config": asdict(cfg),
        "seed": seed,
        **extra,
        "seed_derivation": "numpy SeedSequence(seed, spawn_key=(replicate, stream_id, generation))",
        "streams": STREAMS,
        "code_version": code_version(),
        "software": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "pandas": pd.__version__, "platform": platform.platform()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def save_run(out_dir, cfg, seed, results, experiment_id):
    """Write manifest.json and replicate-level timeseries.csv."""
    out = write_manifest(out_dir, experiment_id, cfg, seed, replicates=sorted(results))
    rows = [{"replicate": r, **m} for r in sorted(results) for m in results[r]]
    with open(out / "timeseries.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


# ---------------------------------------------------------------- regimes
PILOT = SimConfig()  # N=50, G=100, T=500


def regime1(**kw):
    """No-signaling null: receivers ignore color, nobody deceives, no mutation."""
    return replace(PILOT, beta1=0.0, a0=0.0, b0=0.0, sigma_m=0.0, **kw)


def regime2(**kw):
    """Honest baseline: receivers attend to color, nobody deceives, no mutation."""
    return replace(PILOT, a0=0.0, b0=0.0, sigma_m=0.0, **kw)


def neutral_drift(**kw):
    """Deceit mutates but cannot affect behavior or cost: the null for Regimes 4-5."""
    return replace(PILOT, beta1=0.0, kappa=0.0, a0=0.0, b0=0.0, **kw)


def invasion_assay(cfg, a_mut, b_mut, n_mut, seed, replicates):
    """Regime 3: one generation of honest residents (a = b = 0) plus n_mut mutants (a_mut, b_mut), sigma_m = 0.

    Mutants sit at indices 0..n_mut-1. Strengths are iid across indices, so labels are independent of
    strength, and replicate r gives every mutant type the same strengths, pairings and random draws.
    s_mut = (mean F_net of mutants - mean F_net of residents) / population mean F_net; NaN if that mean is 0.
    """
    cfg = replace(cfg, sigma_m=0.0)
    a, b = np.zeros(cfg.N), np.zeros(cfg.N)
    a[:n_mut], b[:n_mut] = a_mut, b_mut
    rows = []
    for r in replicates:
        sim = CichlidSimulation(cfg, seed, r, a=a, b=b)
        m = sim.play_generation()
        F, d_mut = sim.F_net, sim.d[:n_mut]
        F_mut, F_res, F_bar = F[:n_mut].mean(), F[n_mut:].mean(), F.mean()
        rows.append({"replicate": r, "s_mut": (F_mut - F_res) / F_bar if F_bar > 0 else float("nan"),
                     "F_mut": F_mut, "F_res": F_res, "mean_F_net": F_bar, "fallback": int(sim.fallback),
                     "frac_net_zero": m["frac_net_zero"], "frac_depleted": m["frac_depleted"],
                     "skipped_rate": m["skipped_rate"], "fight_rate": m["fight_rate"],
                     "d_mut": d_mut.mean(), "expressed_mut": float(np.mean(d_mut > 0)),
                     "cost_mut": float(np.mean(cfg.kappa * d_mut / sim.s[:n_mut]))})
    return rows


# ---------------------------------------------------------------- baseline calibration
# 0.5 = R/2 is a provisional boundary candidate (symmetric-fight payoff zero); revisit after the invasion tests.
BASELINE_COSTS = {"low": 0.0, "boundary?": 0.5, "default": 1.5, "high": 3.0}
BASELINE_VARIANTS = {"default": {}, "gamma1": {"gamma": 1.0}, "gamma5": {"gamma": 5.0}, "beta2_0": {"beta2": 0.0},
               "F0_5": {"F0": 5.0}, "F0_20": {"F0": 20.0}, "T250": {"T": 250}, "T1000": {"T": 1000}}
BASELINE_METRICS = ["fight_rate", "one_sided_rate", "both_flee_rate", "resource_rate", "wrong_flee_rate",
              "mean_F_raw", "mean_F_net", "rho_true", "rho_display", "std_c", "saturation_rate",
              "frac_raw_negative", "frac_net_zero", "fallback", "n_parent", "mean_d"]
BASELINE_EFFECTS = ["fight_rate", "both_flee_rate", "resource_rate", "wrong_flee_rate", "mean_F_net", "rho_true",
              "saturation_rate", "frac_net_zero"]
DRIFT_METRICS = ["mean_d", "var_d", "mean_a", "std_a", "mean_b", "std_b"]


def run_baseline_calibration(out_dir="results/baseline_calibration", seed=20261207, M=10, processes=None):
    cfgs = {"regime1": regime1(), "regime2": regime2(), "neutral_drift": neutral_drift(),
            # provisional calibration table (plan §2.1); gamma=3, delta_c=0.2 is regime2 itself
            "calib_gamma1_dc0.5": regime2(gamma=1.0, delta_c=0.5),
            "calib_gamma1_dc0.2": regime2(gamma=1.0),
            "calib_gamma1_dc0.2_flee_color": regime2(gamma=1.0, color_after_flee=True),
            "calib_gamma5_dc0.2": regime2(gamma=5.0)}
    for C in BASELINE_COSTS.values():
        for v, kw in BASELINE_VARIANTS.items():
            cfgs[f"sens_C{C}_{v}_regime1"] = regime1(C_fight=C, **kw)
            cfgs[f"sens_C{C}_{v}_regime2"] = regime2(C_fight=C, **kw)

    results = run_configs(cfgs, seed, range(M), processes)
    out = Path(out_dir)
    for name, res in results.items():
        save_run(out / "runs" / name, cfgs[name], seed, res, f"baseline_calibration/{name}")
    frames = {name: to_frame(res) for name, res in results.items()}

    base = [describe_runs(frames[n], BASELINE_METRICS).assign(config=n) for n in cfgs if not n.startswith("sens_")]
    base.append(describe_runs(late_window(frames["neutral_drift"]), BASELINE_METRICS).assign(config="neutral_drift_late20"))
    pd.concat(base).to_csv(out / "baseline.csv", index=False)

    sens, effects = [], []
    for label, C in BASELINE_COSTS.items():
        for v in BASELINE_VARIANTS:
            r1, r2 = frames[f"sens_C{C}_{v}_regime1"], frames[f"sens_C{C}_{v}_regime2"]
            cfg = cfgs[f"sens_C{C}_{v}_regime2"]
            ctx = {"cost_point": label, "C_fight": C, "variant": v,
                   "enc_per_fish": 2 * cfg.T / cfg.N, "enc_per_pair": 2 * cfg.T / (cfg.N * (cfg.N - 1))}
            sens += [describe_runs(df, BASELINE_METRICS).assign(regime=reg, **ctx) for reg, df in (("regime1", r1), ("regime2", r2))]
            effects += [{**ctx, **paired_effect(r1, r2, k)} for k in BASELINE_EFFECTS]
    pd.concat(sens).to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "paired_effects.csv", index=False)

    g = frames["neutral_drift"].groupby("generation")[DRIFT_METRICS]
    traj = pd.concat({"mean": g.mean(), "p05_reps": g.quantile(0.05), "p95_reps": g.quantile(0.95)}, axis=1)
    traj.columns = [f"{m}_{stat}" for stat, m in traj.columns]
    traj.to_csv(out / "neutral_drift_trajectory.csv")
    return out


# ---------------------------------------------------------------- invasion tests
# (C_fight, kappa) grid shared with the deceit sweep. kappa doubles so every panel mutant's cost/benefit
# crossover falls inside it: pilot expected costs E[kappa d/s] per unit kappa run from 0.025 (cond 0.2)
# to 1.11 (flat 1.0), panel average 0.31. At kappa = 0.125 every panel cost is <= 0.14 (negligible);
# at kappa = 32 the panel-average cost (~9.8) exceeds the per-fish encounter reward (~7.7 R per generation).
GRID_C = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
GRID_KAPPA = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
PANEL_DELTAS = (0.2, 0.5, 1.0)
INVASION_PANEL = {**{f"flat_{x:g}": (x, 0.0) for x in PANEL_DELTAS},   # (a, b): flat bluffer
            **{f"weak_{x:g}": (0.0, -x) for x in PANEL_DELTAS},  # weak fish add more
            **{f"cond_{x:g}": (0.0, x) for x in PANEL_DELTAS}}   # strong fish add more (conditional signaler)
SEARCH_VALUES = [-0.5, -0.2, 0.0, 0.2, 0.5]
# (C_fight, kappa) for the single-mutant joint search, read off the M = 200 panel grid: costless deceit at the
# default fight cost; apparent panel boundaries (unresolved cells between invasion and resistance) at low,
# default and high fight cost; and a resistant point at the default fight cost.
SEARCH_POINTS = [(1.5, 0.0), (0.5, 2.0), (1.5, 4.0), (3.0, 8.0), (1.5, 16.0)]
EXTRA_REPS = 800  # extra replicates for cells left unresolved at M (selective replication)
CONTROL_BATCHES, CONTROL_SIZE = 10, 2000  # identical-mutant sanity check


def _invasion_job(job):
    cfg, name, a, b, n_mut, seed, reps = job
    return [{"C_fight": cfg.C_fight, "kappa": cfg.kappa, "mutant": name, "a_mut": a, "b_mut": b, "n_mut": n_mut, **row}
            for row in invasion_assay(cfg, a, b, n_mut, seed, reps)]


def run_invasions(jobs, processes=None):
    with ProcessPoolExecutor(processes) as ex:
        return pd.DataFrame([row for rows in ex.map(_invasion_job, jobs) for row in rows])


def joint_search(points, seed, M, values=SEARCH_VALUES, max_expansions=2, processes=None):
    """Single mutant (n_mut = 1) over a x b in values^2 at each point. If the best matched effect sits on the
    grid edge, add +/- twice the current extreme (up to max_expansions times) and rerun only the new combos."""
    vals = {pt: list(values) for pt in points}
    data, log = pd.DataFrame(), []
    for step in range(max_expansions + 1):
        jobs = []
        for C, k in vals:
            have = set() if data.empty else set(map(tuple, data.loc[(data.C_fight == C) & (data.kappa == k), ["a_mut", "b_mut"]].values))
            jobs += [(replace(PILOT, C_fight=C, kappa=k), "control" if a == b == 0 else f"a{a:+g}_b{b:+g}", a, b, 1, seed, range(M))
                     for a in vals[(C, k)] for b in vals[(C, k)] if (a, b) not in have]
        if not jobs:
            break
        data = pd.concat([data, run_invasions(jobs, processes)], ignore_index=True)
        for C, k in list(vals):
            sub = data[(data.C_fight == C) & (data.kappa == k)]
            summ = invasion_summary(sub, ["C_fight", "kappa"], n_panel=sub["mutant"].nunique() - 1)
            expressed = summ[~summ["class"].isin(["neutral control", "never expressed"])]
            if expressed.empty:
                del vals[(C, k)]
                continue
            best = expressed.sort_values("effect").iloc[-1]
            a_b = sub.loc[sub.mutant == best.mutant, ["a_mut", "b_mut"]].iloc[0]
            edge = max(abs(a_b.a_mut), abs(a_b.b_mut)) == max(vals[(C, k)])
            log.append({"C_fight": C, "kappa": k, "step": step, "extent": max(vals[(C, k)]), "best": best.mutant,
                        "best_effect": best.effect, "best_on_edge": edge})
            if edge and step < max_expansions:
                vals[(C, k)] = [-2 * max(vals[(C, k)])] + vals[(C, k)] + [2 * max(vals[(C, k)])]
            else:
                del vals[(C, k)]
    return data, pd.DataFrame(log)


def run_invasion(out_dir="results/invasion", seed=20261208, M=200, n_mut=2, processes=None):
    out = Path(out_dir)
    strategies = {**INVASION_PANEL, "control": (0.0, 0.0)}
    write_manifest(out, "invasion/regime3", PILOT, seed, replicates=M, n_mut=n_mut, C_grid=GRID_C,
                   kappa_grid=GRID_KAPPA, panel=strategies, search_points=SEARCH_POINTS,
                   search_values=SEARCH_VALUES, extra_replicates=EXTRA_REPS,
                   control_batches=[CONTROL_BATCHES, CONTROL_SIZE], mutant_indices=f"0..{n_mut - 1}")
    keys = ["C_fight", "kappa"]

    jobs = [(replace(PILOT, C_fight=C, kappa=k), name, a, b, n_mut, seed, range(M))
            for C in GRID_C for k in GRID_KAPPA for name, (a, b) in strategies.items()]
    data = run_invasions(jobs, processes)
    summary = invasion_summary(data, keys)
    summary.to_csv(out / "invasion_summary.csv", index=False)
    panel_classification(summary, keys).to_csv(out / "panel_classification.csv", index=False)

    # Selective replication: unresolved cells (and their grid point's control) get EXTRA_REPS more replicates.
    unresolved = summary[summary["class"] == "unresolved"]
    extra = range(M, M + EXTRA_REPS)
    jobs = [(replace(PILOT, C_fight=C, kappa=k), m, *strategies[m], n_mut, seed, extra)
            for C, k, m in zip(unresolved.C_fight, unresolved.kappa, unresolved.mutant)]
    jobs += [(replace(PILOT, C_fight=C, kappa=k), "control", 0.0, 0.0, n_mut, seed, extra)
             for C, k in sorted(set(zip(unresolved.C_fight, unresolved.kappa)))]
    data = pd.concat([data, run_invasions(jobs, processes)], ignore_index=True)
    data.to_csv(out / "invasion_replicates.csv", index=False)
    refined = invasion_summary(data, keys)
    refined.to_csv(out / "invasion_summary_refined.csv", index=False)
    panel_classification(refined, keys).to_csv(out / "panel_classification_refined.csv", index=False)
    plot_invasion_heatmaps(refined, out / "invasion_heatmaps.png", list(INVASION_PANEL),
                           f"Regime 3: {n_mut} mutants in N = {PILOT.N} honest residents, one generation "
                           f"(M = {M}; {M + EXTRA_REPS} where unresolved at {M})")

    # Identical-mutant sanity check at the default point: CONTROL_BATCHES independent batches of
    # CONTROL_SIZE, on replicate indices disjoint from the grid's, plus the pooled estimate.
    start = M + EXTRA_REPS
    ctrl = run_invasions([(PILOT, "control", 0.0, 0.0, n_mut, seed, range(start + i * CONTROL_SIZE, start + (i + 1) * CONTROL_SIZE))
                          for i in range(CONTROL_BATCHES)], processes)
    ctrl["batch"] = (ctrl["replicate"] - start) // CONTROL_SIZE
    rows = [dict(zip(["mean", "ci95_lo", "ci95_hi", "n"], mean_ci(g["s_mut"])), batch=b) for b, g in ctrl.groupby("batch")]
    rows.append(dict(zip(["mean", "ci95_lo", "ci95_hi", "n"], mean_ci(ctrl["s_mut"])), batch="pooled"))
    pd.DataFrame(rows).to_csv(out / "control_batches.csv", index=False)

    if SEARCH_POINTS:
        sdata, slog = joint_search(SEARCH_POINTS, seed, M, processes=processes)
        sdata.to_csv(out / "search_replicates.csv", index=False)
        slog.to_csv(out / "search_expansions.csv", index=False)
        pd.concat([invasion_summary(g, keys, n_panel=g["mutant"].nunique() - 1) for _, g in sdata.groupby(keys)]
                  ).to_csv(out / "search_summary.csv", index=False)
    return out


# ---------------------------------------------------------------- deceit evolution sweep
G_SHORT, REPS = 100, 30
G_MID, G_LONG = 500, 1000  # extended horizons; a G = 1000 run's first 500 generations are the G = 500 run
INITS = {"honest": (0.0, 0.0), "flat_inflated": (0.5, 0.0), "positive_slope": (0.0, 0.5)}  # (a0, b0)
# Practical tolerances, fixed from the 300-generation pilot (results/deceit_sweep/README.md) before the main sweep.
TOL = {"inflation": 0.2,   # late d-bar above the neutral reference by more than one color step = elevated
          "rho": 0.1,         # late rho_display more than this below the honest baseline = degraded
          "change_d": 0.1,    # change in late d-bar across horizons, inits or the late window that counts as movement
          "change_rho": 0.1}  # same for rho_display
# (C_fight, kappa) extended to G = 1000 with all three inits, chosen from the G = 100 sweep: costless deceit at
# low/default/high fight cost; a still-changing inflated point; the inflation boundary at default and high fight
# cost; resistant points with positive condition dependence (high C) and maximal deceit cost (default C).
LONG_POINTS = [(0.0, 0.0), (1.5, 0.0), (3.0, 0.0), (1.5, 1.0), (1.5, 4.0), (3.0, 4.0), (3.0, 16.0), (1.5, 32.0)]
EVO_METRICS = ["mean_d", "var_d", "mean_a", "std_a", "mean_b", "std_b", "rho_display", "rho_true", "rho_deceit",
              "resource_rate", "both_flee_rate", "fight_rate", "wrong_flee_rate", "bluff_win_rate", "mean_F_net",
              "frac_net_zero", "frac_raw_negative", "fallback", "n_parent", "saturation_rate", "std_c"]
SWEEP_HEATMAPS = [("mean_d", "mean deceit d̄", "seq"), ("mean_b", "mean slope b̄", "div"),
               ("rho_display", "ρ_display = Spearman(c̃, s)", "div"),
               ("rho_deceit", "ρ_deceit = Spearman(d, s)", "div"), ("resource_rate", "resource acquisition rate", "seq"),
               ("frac_net_zero", "fraction F_net = 0 (floor)", "seq")]


def _frame_job(job):
    labels, cfg, seed, r = job
    return pd.DataFrame(CichlidSimulation(cfg, seed, r).run()).assign(replicate=r, **labels)


def run_frames(items, seed, M, processes=None):
    """items: [(labels dict, SimConfig)]. One DataFrame of every generation of every replicate, labels as columns."""
    jobs = [(labels, cfg, seed, r) for labels, cfg in items for r in range(M)]
    with ProcessPoolExecutor(processes) as ex:
        return pd.concat(ex.map(_frame_job, jobs, chunksize=4), ignore_index=True)


def _axes_table(frame, neutral, honest_rho, keys, G):
    """Outcome axes per point from late-window replicate means, paired with the neutral reference at the same C."""
    late, nlate = window(frame, G), window(neutral, G)
    reps = replicate_means(late, keys, ["mean_d", "rho_display", "rho_deceit"])
    nreps = replicate_means(nlate, ["C_fight"], ["mean_d"])
    rows = []
    for k, g in reps.groupby(level=list(range(len(keys)))):
        point = dict(zip(keys, k))
        sel = (late[keys] == pd.Series(point)).all(axis=1)
        nan_frac = late.loc[sel, ["rho_display", "rho_deceit"]].isna().mean()
        rows.append({**point, **outcome_axes(g.droplevel(list(range(len(keys)))),
                                             nreps.loc[point["C_fight"]], honest_rho, nan_frac, TOL)})
    return pd.DataFrame(rows)


def run_deceit_sweep(out_dir="results/deceit_sweep", seed=20261209, processes=None):
    """Regimes 4 and 5: deceit evolves from a = b = 0 over the invasion-test (C_fight, kappa) grid."""
    out = Path(out_dir)
    keys = ["C_fight", "kappa"]
    write_manifest(out, "deceit_sweep/regime5", PILOT, seed, replicates=REPS, G=G_SHORT, C_grid=GRID_C,
                   kappa_grid=GRID_KAPPA, tolerances=TOL, late_window="final 20% of generations",
                   neutral_reference="beta1 = 0, kappa = 0, sigma_m as sweep, per C_fight",
                   honest_baseline="Regime 2 at C_fight = 1.5 (behavior does not depend on C_fight)")
    sweep = run_frames([({"C_fight": C, "kappa": k}, replace(PILOT, C_fight=C, kappa=k, G=G_SHORT))
                        for C in GRID_C for k in GRID_KAPPA], seed, REPS, processes)
    neutral = run_frames([({"C_fight": C, "kappa": 0.0}, neutral_drift(C_fight=C, G=G_SHORT)) for C in GRID_C], seed, REPS, processes)
    honest = run_frames([({"C_fight": 1.5, "kappa": 0.0}, regime2(G=G_SHORT))], seed, REPS, processes)
    for name, df in (("sweep", sweep), ("neutral", neutral), ("honest", honest)):
        df.to_parquet(out / f"{name}_timeseries.parquet", index=False)

    summary = late_summary(sweep, keys, EVO_METRICS, G_SHORT)
    summary.to_csv(out / "sweep_summary.csv", index=False)
    late_summary(neutral, keys, EVO_METRICS, G_SHORT).to_csv(out / "neutral_summary.csv", index=False)
    honest_rho = window(honest, G_SHORT).groupby("replicate")["rho_display"].mean().mean()
    axes = _axes_table(sweep, neutral, honest_rho, keys, G_SHORT)
    changes = summary[summary["metric"].isin(["mean_d", "rho_display"])].pivot_table(
        index=keys, columns="metric", values=["late_change_lo", "late_change_hi"])
    axes["dynamics_G100"] = [
        "transient" if any(band(changes.loc[(r.C_fight, r.kappa), ("late_change_lo", m)],
                                changes.loc[(r.C_fight, r.kappa), ("late_change_hi", m)], TOL[t]) in ("above", "below")
                           for m, t in (("mean_d", "change_d"), ("rho_display", "change_rho")))
        else "unresolved (G = 100 only)" for r in axes.itertuples()]
    axes.to_csv(out / "sweep_axes.csv", index=False)

    # Regime 4 (kappa = 0) against the neutral reference, paired by replicate, late window.
    r4, nl = replicate_means(window(sweep[sweep["kappa"] == 0], G_SHORT), ["C_fight"], EVO_METRICS), \
        replicate_means(window(neutral, G_SHORT), ["C_fight"], EVO_METRICS)
    rows = []
    for C in GRID_C:
        for m in ["mean_a", "mean_b", "mean_d", "rho_display", "resource_rate", "both_flee_rate"]:
            e, lo, hi, n = mean_ci((r4.loc[C, m] - nl.loc[C, m]).dropna())
            rows.append({"C_fight": C, "metric": m, "regime4": r4.loc[C, m].mean(), "neutral": nl.loc[C, m].mean(),
                         "effect": e, "ci95_lo": lo, "ci95_hi": hi, "n_reps": n})
    pd.DataFrame(rows).to_csv(out / "regime4_vs_neutral.csv", index=False)
    plot_metric_heatmaps(summary, SWEEP_HEATMAPS, out / "sweep_heatmaps.png",
                         f"Regime 5 sweep: deceit evolving from honesty, N = {PILOT.N}, G = {G_SHORT}, M = {REPS}, late window = final 20%")
    return out


def run_long_horizons(out_dir="results/deceit_sweep/long_horizons", seed=20261209, processes=None):
    """Long horizons (G = 500 and 1000) and three initial conditions at LONG_POINTS points."""
    out = Path(out_dir)
    keys = ["C_fight", "kappa", "init"]
    write_manifest(out, "deceit_sweep/long_horizons", PILOT, seed, replicates=REPS, horizons=[G_SHORT, G_MID, G_LONG],
                   points=LONG_POINTS, inits=INITS, tolerances=TOL)
    ext = run_frames([({"C_fight": C, "kappa": k, "init": i}, replace(PILOT, C_fight=C, kappa=k, a0=a, b0=b, G=G_LONG))
                      for C, k in LONG_POINTS for i, (a, b) in INITS.items()], seed, REPS, processes)
    Cs = sorted({C for C, _ in LONG_POINTS})
    neutral = run_frames([({"C_fight": C, "kappa": 0.0, "init": "honest"}, neutral_drift(C_fight=C, G=G_LONG)) for C in Cs],
                         seed, REPS, processes)
    honest = run_frames([({"C_fight": 1.5, "kappa": 0.0, "init": "honest"}, regime2(G=G_LONG))], seed, REPS, processes)
    for name, df in (("extended", ext), ("neutral_long", neutral), ("honest_long", honest)):
        df.to_parquet(out / f"{name}_timeseries.parquet", index=False)

    summaries, axes, checks = [], [], []
    for H in (G_SHORT, G_MID, G_LONG):
        summaries.append(late_summary(ext, keys, EVO_METRICS, H).assign(horizon=H))
        summaries.append(late_summary(neutral, keys, EVO_METRICS, H).assign(horizon=H, kappa="neutral"))
        honest_rho = window(honest, H).groupby("replicate")["rho_display"].mean().mean()
        axes.append(_axes_table(ext, neutral, honest_rho, keys, H).assign(horizon=H))
    for C, k in LONG_POINTS:
        p = ext[(ext["C_fight"] == C) & (ext["kappa"] == k)]
        c = dynamics_checks(p, list(INITS), G_MID, G_LONG, TOL).assign(C_fight=C, kappa=k)
        checks.append(c.assign(dynamics=dynamics_label(c)))
    pd.concat(summaries).to_csv(out / "extended_summary.csv", index=False)
    pd.concat(axes).to_csv(out / "extended_axes.csv", index=False)
    pd.concat(checks).to_csv(out / "extended_dynamics_checks.csv", index=False)
    return out


# ---------------------------------------------------------------- eavesdropping ablation
K_VALUES = [0, 2, 5, 10]
# (C_fight, kappa) near apparent boundaries: invasion-test panel points still unresolved at low and at C = 2
# fight cost, (0.5, 2) and (2, 8); the deceit-sweep inflation boundary at the default fight cost, (1.5, 2); and the
# deceit-sweep handicap-style point at the high fight cost, (3, 4).
EAVES_POINTS = [(0.5, 2.0), (1.5, 2.0), (2.0, 8.0), (3.0, 4.0)]
EAVES_EFFECTS = ["mean_d", "mean_a", "mean_b", "rho_display", "rho_deceit", "resource_rate", "fight_rate",
              "wrong_flee_rate", "mean_F_net", "frac_net_zero", "n_parent", "fallback"]
EAVES_PLOTS = [("mean_d", "mean deceit d̄"), ("mean_b", "mean slope b̄"),
            ("rho_display", "ρ_display = Spearman(c̃, s)"), ("rho_deceit", "ρ_deceit = Spearman(d, s)"),
            ("resource_rate", "resource acquisition rate"), ("frac_net_zero", "fraction F_net = 0 (floor)")]


def _ablation(out_dir, experiment_id, param, values, points, seed, effect_metrics, effects_file, baseline_col, plots,
              plot_file, plot_xlabel, plot_title, processes=None, metrics=EVO_METRICS, honest_C=PILOT.C_fight, **manifest):
    """One parameter swept over `values` at fixed (C_fight, kappa) points, every init, G = G_LONG. The first value
    is the baseline: effects are paired per-replicate differences (value - baseline), since replicate r shares every
    random draw across values. Writes summary, effects, axes, dynamics checks and a response plot."""
    out = Path(out_dir)
    keys = ["C_fight", "kappa", param, "init"]
    write_manifest(out, experiment_id, PILOT, seed, replicates=REPS, horizons=[G_SHORT, G_MID, G_LONG],
                   points=points, inits=INITS, tolerances=TOL, **manifest)
    runs = run_frames([({"C_fight": C, "kappa": kp, param: v, "init": i},
                        replace(PILOT, C_fight=C, kappa=kp, a0=a, b0=b, G=G_LONG, **{param: v}))
                       for C, kp in points for v in values for i, (a, b) in INITS.items()], seed, REPS, processes)
    neutral = run_frames([({"C_fight": C, "kappa": 0.0, param: v, "init": "honest"},
                           neutral_drift(C_fight=C, G=G_LONG, **{param: v}))
                          for C in sorted({C for C, _ in points}) for v in values], seed, REPS, processes)
    honest = run_frames([({param: v}, regime2(C_fight=honest_C, G=G_SHORT, **{param: v})) for v in values], seed, REPS,
                        processes)
    for name, df in (("runs", runs), ("neutral", neutral), ("honest", honest)):
        df.to_parquet(out / f"{name}_timeseries.parquet", index=False)

    summaries, effects, axes, checks = [], [], [], []
    for H in (G_SHORT, G_MID, G_LONG):
        summaries.append(late_summary(runs, keys, metrics, H).assign(horizon=H))
        reps = replicate_means(window(runs, H), keys, effect_metrics)
        base = reps.xs(values[0], level=param)
        for v in values[1:]:
            diff = reps.xs(v, level=param) - base  # paired by (point, init, replicate)
            for (C, kp, i), g in diff.groupby(level=["C_fight", "kappa", "init"]):
                for m in effect_metrics:
                    e, lo, hi, n = mean_ci(g[m].dropna())
                    effects.append({"C_fight": C, "kappa": kp, "init": i, "horizon": H, param: v, "metric": m,
                                    baseline_col: base.loc[(C, kp, i), m].mean(), "effect": e,
                                    "ci95_lo": lo, "ci95_hi": hi, "n_reps": n,
                                    "call": {"above": "increase", "below": "decrease"}.get(band(lo, hi, 0.0), "no detected change")})
        for v in values:
            honest_rho = window(honest[honest[param] == v], G_SHORT).groupby("replicate")["rho_display"].mean().mean()
            axes.append(_axes_table(runs[runs[param] == v], neutral[neutral[param] == v],
                                    honest_rho, keys, H).assign(horizon=H))
    for C, kp in points:
        for v in values:
            p = runs[(runs["C_fight"] == C) & (runs["kappa"] == kp) & (runs[param] == v)]
            c = dynamics_checks(p, list(INITS), G_MID, G_LONG, TOL).assign(C_fight=C, kappa=kp, **{param: v})
            checks.append(c.assign(dynamics=dynamics_label(c)))
    summary = pd.concat(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(effects).to_csv(out / effects_file, index=False)
    pd.concat(axes).to_csv(out / "axes.csv", index=False)
    pd.concat(checks).to_csv(out / "dynamics_checks.csv", index=False)
    plot_param_response(summary[(summary["horizon"] == G_LONG) & (summary["init"] == "honest")], param, plot_xlabel,
                        plots, out / plot_file, plot_title)
    return out


def run_eavesdropping(out_dir="results/eavesdropping", seed=20261210, processes=None):
    """Phase 2 eavesdropping ablation: k bystanders apply the Elo update after every fight or one-sided flee."""
    return _ablation(out_dir, "eavesdropping/k_ablation", "k_bystanders", K_VALUES, EAVES_POINTS, seed, EAVES_EFFECTS,
                     "k_effects.csv", "at_k0", EAVES_PLOTS, "k_response.png", "bystanders per resolved encounter, k",
                     f"Eavesdropping: late window at G = {G_LONG}, honest start, M = {REPS}; bars = 95% CI across replicates",
                     processes, k_values=K_VALUES,
                     pairing="bystander keys are drawn for every k, so replicate r shares all random streams across k")


# ---------------------------------------------------------------- reserve-dependent decisions
# Each fish adds beta3 * (F_i - F0) / F0 to its fight decision, F_i being its fitness so far this generation: with
# beta3 > 0, a fish depleted by fight costs backs down more. beta3 = 0 is the base model. Decisions use pre-drawn
# uniforms, so replicate r shares every random draw across beta3 and differences are paired. Scale: a fish that
# has lost three fights at C_fight = 1.5 sits at (F - F0) / F0 = -0.45, so beta3 = 1-4 moves z by 0.45-1.8,
# comparable to the color and rank terms.
B3_VALUES = [0.0, 1.0, 2.0, 4.0]
# The receiver co-evolution points: costless deceit at default and high fight cost, the elevated point (1.5, 1)
# and the handicap-style point (3, 4). Fight costs drain reserves most at C_fight = 3.
B3_POINTS = [(1.5, 0.0), (3.0, 0.0), (1.5, 1.0), (3.0, 4.0)]
B3_EFFECTS = EAVES_EFFECTS + ["both_flee_rate", "bluff_win_rate", "one_sided_rate"]
B3_PLOTS = EAVES_PLOTS[:5] + [("fight_rate", "fight rate")]


def run_reserve_dependence(out_dir="results/reserve_dependence", seed=20261212, processes=None):
    """Fight decisions that depend on the fish's own reserves, swept over beta3 at four points."""
    return _ablation(out_dir, "reserve_dependence/beta3_ablation", "beta3", B3_VALUES, B3_POINTS, seed, B3_EFFECTS,
                     "beta3_effects.csv", "at_beta3_0", B3_PLOTS, "beta3_response.png", "weight on own reserves, β3",
                     f"Reserve-dependent decisions: late window at G = {G_LONG}, honest start, M = {REPS}; "
                     f"bars = 95% CI across replicates", processes, beta3_values=B3_VALUES,
                     reserve_term="beta3 * (F_i - F0) / F0 added to the fight logit; F_i = fitness so far this generation",
                     pairing="decisions use pre-drawn uniforms, so replicate r shares all random streams across beta3")


# ---------------------------------------------------------------- within-generation death (targeted check)
# A fish whose running F reaches 0 sits out the rest of the generation: its encounters are skipped, not redrawn, so
# every random draw is shared with death = False and comparisons are paired by replicate. Under the fitness floor
# such a fish already leaves no offspring; death only removes recoverers and the encounters a depleted fish still
# has. A pre-run probe found both negligible at C_fight = 1.5 and large at C_fight = 3 while fish still fight, so
# the check covers the high-fight-cost side only.
DEATH_POINTS = [(3.0, 0.0), (3.0, 4.0), (3.0, 16.0)]  # costless deceit, handicap-style point, resistant point
DEATH_INVASION_C = [2.5, 3.0]
DEATH_INVASION_M = 1000  # every cell at the refined replicate count, both arms
DEATH_EXTRA = ["frac_depleted", "skipped_rate"]
DEATH_EFFECTS = B3_EFFECTS + DEATH_EXTRA
DEATH_PLOTS = [("mean_d", "mean deceit d̄"), ("mean_b", "mean slope b̄"), ("rho_display", "ρ_display = Spearman(c̃, s)"),
               ("resource_rate", "resource acquisition rate"), ("fight_rate", "fight rate"),
               ("frac_depleted", "fraction F ≤ 0 at generation end")]


def run_within_generation_death(out_dir="results/within_generation_death", seed=20261213, invasion_seed=20261208,
                                processes=None):
    """Death within a generation vs the fitness floor, at high fight cost: long runs and the rare-mutant panel."""
    out = Path(out_dir)
    _ablation(out, "within_generation_death/death_vs_floor", "death", [False, True], DEATH_POINTS, seed, DEATH_EFFECTS,
              "death_effects.csv", "at_no_death", DEATH_PLOTS, "death_response.png", "death within a generation (0 = off, 1 = on)",
              f"Within-generation death: late window at G = {G_LONG}, honest start, M = {REPS}; bars = 95% CI across replicates",
              processes, metrics=EVO_METRICS + DEATH_EXTRA + ["one_sided_rate"], honest_C=3.0,
              death_rule="F_i <= 0 during a generation: encounters involving i are skipped for the rest of it",
              pairing="skipped, not redrawn: replicate r shares every random draw across death on/off",
              honest_baseline="Regime 2 at C_fight = 3 (with death, behavior depends on C_fight)",
              invasion={"C_grid": DEATH_INVASION_C, "kappa_grid": GRID_KAPPA, "panel": {**INVASION_PANEL, "control": (0.0, 0.0)},
                        "n_mut": 2, "replicates": DEATH_INVASION_M, "seed": invasion_seed})

    keys = ["C_fight", "kappa", "death"]
    strategies = {**INVASION_PANEL, "control": (0.0, 0.0)}
    data = pd.concat([run_invasions([(replace(PILOT, C_fight=C, kappa=k, death=dv), name, a, b, 2, invasion_seed,
                                      range(DEATH_INVASION_M))
                                     for C in DEATH_INVASION_C for k in GRID_KAPPA for name, (a, b) in strategies.items()],
                                    processes).assign(death=dv) for dv in (False, True)], ignore_index=True)
    data.to_csv(out / "invasion_replicates.csv", index=False)
    summary = invasion_summary(data, keys)
    summary.to_csv(out / "invasion_summary.csv", index=False)
    panel_classification(summary, keys).to_csv(out / "invasion_panel_classification.csv", index=False)

    # Paired by replicate: (mutant - control) s_mut with death minus the same without death.
    idx = ["C_fight", "kappa", "mutant", "replicate"]
    s = data.set_index(idx + ["death"])["s_mut"].unstack("death")
    ctrl = s.xs("control", level="mutant")
    matched = s - ctrl.reindex(s.droplevel("mutant").index).set_axis(s.index)
    cls = summary.set_index(["C_fight", "kappa", "mutant", "death"])["class"].unstack("death")
    dep = data.groupby(["C_fight", "kappa", "mutant", "death"])["frac_depleted"].mean().unstack("death")
    rows = []
    for (C, k, mut), g in (matched[True] - matched[False]).groupby(level=["C_fight", "kappa", "mutant"]):
        if mut == "control":
            continue
        e, lo, hi, n = mean_ci(g.dropna())
        rows.append({"C_fight": C, "kappa": k, "mutant": mut, "effect_change": e, "ci95_lo": lo, "ci95_hi": hi, "n_reps": n,
                     "call": {"above": "increase", "below": "decrease"}.get(band(lo, hi, 0.0), "no detected change"),
                     "class_no_death": cls.loc[(C, k, mut), False], "class_death": cls.loc[(C, k, mut), True],
                     "class_changed": cls.loc[(C, k, mut), False] != cls.loc[(C, k, mut), True],
                     "frac_depleted_no_death": dep.loc[(C, k, mut), False], "frac_depleted_death": dep.loc[(C, k, mut), True]})
    pd.DataFrame(rows).to_csv(out / "invasion_death_effects.csv", index=False)
    return out


# ---------------------------------------------------------------- receiver co-evolution
# Phase 3 keeps the documented receiver rule: beta1_i = max(0, theta_i) weights the whole color difference
# (own true color - opponent display), so it is color-difference sensitivity, not opponent-specific trust.
SIGMA_BETA = 0.05  # same mutation scale as (a, b)
# Points from the deceit sweep's long horizons (all at G = 1000 there): costless deceit at the default and high fight cost; the
# still-moving elevated point (1.5, 1); the handicap-style point (3, 4) that the sweep said needs receiver tests.
RECEIVER_POINTS = [(1.5, 0.0), (3.0, 0.0), (1.5, 1.0), (3.0, 4.0)]
RECEIVER_CONTROL_C = [1.5, 3.0]  # honest senders (sigma_m = 0, a = b = 0) with evolving receivers
# Fixed from the 300-generation pilot (results/receiver_coevolution/README.md) before the main runs. Starting beta1 = 1.
RECEIVER_TOL = {"change_beta": 0.25,  # change in late mean beta1 across horizons, inits or the late window that counts as movement
          "sensitivity": 0.25,  # late mean beta1 CI beyond 1 -/+ this = reduced / increased
          "lost": 0.25,         # late mean beta1 CI entirely below this = color sensitivity lost
          "amp": 0.5}           # oscillation screen: minimum swing in 25-generation means of beta1 and d-bar
RECEIVER_METRICS = EVO_METRICS + ["mean_beta1", "std_beta1", "mean_theta", "std_theta", "beta1_q05", "beta1_q50",
                           "beta1_q95", "frac_beta1_zero", "sel_theta", "sel_a", "sel_b", "mean_cost", "one_sided_rate"]
RECEIVER_EFFECTS = ["mean_d", "mean_a", "mean_b", "rho_display", "rho_deceit", "resource_rate", "fight_rate",
              "both_flee_rate", "wrong_flee_rate", "bluff_win_rate", "mean_F_net", "mean_cost", "frac_net_zero",
              "n_parent"]
RECEIVER_CHECKS = (("mean_d", "change_d"), ("rho_display", "change_rho"), ("mean_beta1", "change_beta"))


def _trust_job(job):
    """One replicate: its per-generation frame and the final population's individual traits."""
    labels, cfg, seed, r = job
    sim = CichlidSimulation(cfg, seed, r)
    frame = pd.DataFrame(sim.run()).assign(replicate=r, **labels)
    final = pd.DataFrame({"theta": sim.theta, "beta1": sim.beta1, "a": sim.a, "b": sim.b, "d": sim.d, "s": sim.s})
    return frame, final.assign(replicate=r, **labels)


def run_receiver_coevolution(out_dir="results/receiver_coevolution", seed=20261211, processes=None):
    """Phase 3: heritable color-difference sensitivity beta1_i = max(0, theta_i) co-evolving with deceit."""
    out = Path(out_dir)
    keys = ["C_fight", "kappa", "init"]
    write_manifest(out, "receiver_coevolution/evolving_vs_fixed", PILOT, seed, replicates=REPS,
                   horizons=[G_SHORT, G_MID, G_LONG], points=RECEIVER_POINTS, inits=INITS, sigma_beta=SIGMA_BETA,
                   theta_start="cfg.beta1 = 1 for every agent", tolerances={**TOL, **RECEIVER_TOL},
                   receiver_rule="beta1_i * (own true color - opponent display): color-difference sensitivity",
                   arms="evolving (sigma_beta > 0) vs fixed (sigma_beta = 0), paired: theta mutation draws follow "
                        "(a, b) draws in the reproduction stream and are taken for every sigma_beta",
                   controls="honest senders (sigma_m = 0, a = b = 0) with evolving receivers at C_fight in "
                            f"{RECEIVER_CONTROL_C}; neutral reference beta1 = 0, kappa = 0 per C_fight")
    items = [({"C_fight": C, "kappa": kp, "init": i, "arm": arm},
              replace(PILOT, C_fight=C, kappa=kp, a0=a, b0=b, G=G_LONG, sigma_beta=sb))
             for C, kp in RECEIVER_POINTS for i, (a, b) in INITS.items()
             for arm, sb in (("evolving", SIGMA_BETA), ("fixed", 0.0))]
    items += [({"C_fight": C, "kappa": 0.0, "init": "honest", "arm": "honest_senders"},
               replace(regime2(C_fight=C, G=G_LONG), sigma_beta=SIGMA_BETA)) for C in RECEIVER_CONTROL_C]
    jobs = [(labels, cfg, seed, r) for labels, cfg in items for r in range(REPS)]
    with ProcessPoolExecutor(processes) as ex:
        done = list(ex.map(_trust_job, jobs, chunksize=4))
    runs = pd.concat([f for f, _ in done], ignore_index=True)
    final = pd.concat([x for _, x in done], ignore_index=True)
    Cs = sorted({C for C, _ in RECEIVER_POINTS})
    neutral = run_frames([({"C_fight": C, "kappa": 0.0, "init": "honest"}, neutral_drift(C_fight=C, G=G_LONG))
                          for C in Cs], seed, REPS, processes)
    for name, df in (("runs", runs), ("final_population", final), ("neutral", neutral)):
        df.to_parquet(out / f"{name}_timeseries.parquet" if name != "final_population" else out / f"{name}.parquet",
                      index=False)

    ev, fx, ctl = (runs[runs["arm"] == a].drop(columns="arm") for a in ("evolving", "fixed", "honest_senders"))
    summaries, effects, axes, checks = [], [], [], []
    for H in (G_SHORT, G_MID, G_LONG):
        for arm, df in (("evolving", ev), ("fixed", fx), ("honest_senders", ctl)):
            summaries.append(late_summary(df, keys, RECEIVER_METRICS, H).assign(arm=arm, horizon=H))
        diff = replicate_means(window(ev, H), keys, RECEIVER_EFFECTS) - replicate_means(window(fx, H), keys, RECEIVER_EFFECTS)
        base = replicate_means(window(fx, H), keys, RECEIVER_EFFECTS)
        for (C, kp, i), g in diff.groupby(level=keys):  # paired by (point, init, replicate)
            for m in RECEIVER_EFFECTS:
                e, lo, hi, n = mean_ci(g[m].dropna())
                effects.append({"C_fight": C, "kappa": kp, "init": i, "horizon": H, "metric": m,
                                "fixed": base.loc[(C, kp, i), m].mean(), "effect": e, "ci95_lo": lo, "ci95_hi": hi,
                                "n_reps": n, "call": {"above": "increase", "below": "decrease"}.get(band(lo, hi, 0.0),
                                                                                                "no detected change")})
        for C in Cs:
            honest_rho = window(ctl[ctl["C_fight"] == C], H).groupby("replicate")["rho_display"].mean().mean()
            a = _axes_table(ev[ev["C_fight"] == C], neutral, honest_rho, keys, H)
            reps = replicate_means(window(ev[ev["C_fight"] == C], H), keys, ["mean_beta1", "frac_beta1_zero", "sel_theta"])
            extra = []
            for r in a.itertuples():
                g = reps.loc[(r.C_fight, r.kappa, r.init)]
                bm, blo, bhi, _ = mean_ci(g["mean_beta1"])
                sm, slo, shi, _ = mean_ci(g["sel_theta"])
                extra.append({"sensitivity": sensitivity_band(blo, bhi, PILOT.beta1, RECEIVER_TOL["sensitivity"], RECEIVER_TOL["lost"]),
                              "mean_beta1": bm, "mean_beta1_lo": blo, "mean_beta1_hi": bhi,
                              "frac_beta1_zero": g["frac_beta1_zero"].mean(),
                              "selection_on_theta": {"above": "upward", "below": "downward"}.get(band(slo, shi, 0.0), "none detected"),
                              "sel_theta": sm, "sel_theta_lo": slo, "sel_theta_hi": shi})
            axes.append(pd.concat([a, pd.DataFrame(extra)], axis=1).assign(horizon=H))
    screen = oscillation_screen(ev, keys, ["mean_beta1", "mean_d"], RECEIVER_TOL["amp"])
    screen = pd.concat([screen.assign(arm="evolving"),
                        oscillation_screen(fx, keys, ["mean_d"], RECEIVER_TOL["amp"]).assign(arm="fixed"),
                        oscillation_screen(ctl, keys, ["mean_beta1"], RECEIVER_TOL["amp"]).assign(arm="honest_senders"),
                        oscillation_screen(neutral, keys, ["mean_d"], RECEIVER_TOL["amp"]).assign(arm="neutral")])
    axes = pd.concat(axes)
    tol = {**TOL, **RECEIVER_TOL}
    outcomes = []
    for C, kp in RECEIVER_POINTS:
        p = ev[(ev["C_fight"] == C) & (ev["kappa"] == kp)]
        c = dynamics_checks(p, list(INITS), G_MID, G_LONG, tol, RECEIVER_CHECKS).assign(C_fight=C, kappa=kp)
        label = dynamics_label(c)
        checks.append(c.assign(dynamics=label))
        last = axes[(axes["horizon"] == G_LONG) & (axes["C_fight"] == C) & (axes["kappa"] == kp)]
        osc = oscillating(screen[(screen["arm"] == "evolving") & (screen["C_fight"] == C) & (screen["kappa"] == kp)])
        moved = bool(((c["metric"] == "mean_beta1") & c["band"].isin(["above", "below"])).any())
        outcomes.append({"C_fight": C, "kappa": kp, "dynamics": label, "oscillation": osc, "beta1_moved": moved,
                         "sensitivity": "; ".join(f"{r.init}: {r.sensitivity}" for r in last.itertuples()),
                         "rank_order": "; ".join(f"{r.init}: {r.rank_order}" for r in last.itertuples()),
                         "outcome": trust_outcome(list(last["sensitivity"]), list(last["rank_order"]), label, osc, moved)})
    pd.concat(summaries).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "arm_effects.csv", index=False)
    axes.to_csv(out / "axes.csv", index=False)
    pd.concat(checks).to_csv(out / "dynamics_checks.csv", index=False)
    screen.to_csv(out / "oscillation_screen.csv", index=False)
    pd.DataFrame(outcomes).to_csv(out / "outcomes.csv", index=False)

    name = lambda C, kp: f"C={C:g}, κ={kp:g}"
    honest = runs[runs["init"] == "honest"].copy()
    honest["panel"] = [name(C, kp) if a != "honest_senders" else f"honest senders, C={C:g}"
                       for C, kp, a in zip(honest["C_fight"], honest["kappa"], honest["arm"])]
    honest["arm"] = honest["arm"].replace("honest_senders", "evolving")
    panels = [name(C, kp) for C, kp in RECEIVER_POINTS] + [f"honest senders, C={C:g}" for C in RECEIVER_CONTROL_C]
    sub = f"N = {PILOT.N}, M = {REPS}, honest start (a0 = b0 = 0, θ0 = 1), σ_β = {SIGMA_BETA}"
    plot_arm_trajectories(honest, panels, [("mean_beta1", "mean β1"), ("mean_d", "mean deceit d̄"),
                                           ("rho_display", "ρ_display"), ("resource_rate", "resource rate")],
                          out / "trajectories.png", f"Receiver co-evolution: replicate means, 95% CI band; {sub}")
    plot_replicate_trajectories(honest[honest["arm"] == "evolving"], panels,
                                [("mean_beta1", "mean β1"), ("mean_d", "mean deceit d̄")], out / "replicate_trajectories.png",
                                f"Each line one replicate (10-generation moving average), evolving receivers; {sub}")
    fin = final[final["init"] == "honest"].copy()
    fin["panel"] = [name(C, kp) if a != "honest_senders" else f"honest senders, C={C:g}"
                    for C, kp, a in zip(fin["C_fight"], fin["kappa"], fin["arm"])]
    fin["arm"] = fin["arm"].replace("honest_senders", "evolving")
    plot_final_distributions(fin, panels, [("beta1", "β1 = max(0, θ)"), ("a", "deceit intercept a"),
                                           ("b", "deceit slope b"), ("d", "deceit d")], out / "distributions.png",
                             f"Individuals in the final population (G = {G_LONG}), pooled over replicates; {sub}")
    return out


if __name__ == "__main__":
    runs = {"baseline_calibration": run_baseline_calibration, "invasion": run_invasion, "deceit_sweep": run_deceit_sweep,
            "long_horizons": run_long_horizons, "eavesdropping": run_eavesdropping,
            "receiver_coevolution": run_receiver_coevolution, "reserve_dependence": run_reserve_dependence,
            "within_generation_death": run_within_generation_death}
    name = sys.argv[1] if len(sys.argv) > 1 else "baseline_calibration"
    if name not in runs:
        sys.exit(f"unknown experiment {name!r}; choose from: {', '.join(runs)}")
    print("wrote", runs[name]())
