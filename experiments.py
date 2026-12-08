"""Regimes, replicate runners, run records, and milestone drivers.

Run a milestone:  python3 experiments.py m2   |   python3 experiments.py m3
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

from analysis import (describe_runs, invasion_summary, mean_ci, late_window, paired_effect, panel_classification,
                      plot_invasion_heatmaps, to_frame)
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
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--", "*.py") else "")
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


# ---------------------------------------------------------------- regimes (plan Milestone 2)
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
                     "frac_net_zero": m["frac_net_zero"], "fight_rate": m["fight_rate"],
                     "d_mut": d_mut.mean(), "expressed_mut": float(np.mean(d_mut > 0)),
                     "cost_mut": float(np.mean(cfg.kappa * d_mut / sim.s[:n_mut]))})
    return rows


# ---------------------------------------------------------------- Milestone 2
# 0.5 = R/2 is a provisional boundary candidate (symmetric-fight payoff zero); revisit after Milestone 3.
M2_COSTS = {"low": 0.0, "boundary?": 0.5, "default": 1.5, "high": 3.0}
M2_VARIANTS = {"default": {}, "gamma1": {"gamma": 1.0}, "gamma5": {"gamma": 5.0}, "beta2_0": {"beta2": 0.0},
               "F0_5": {"F0": 5.0}, "F0_20": {"F0": 20.0}, "T250": {"T": 250}, "T1000": {"T": 1000}}
M2_METRICS = ["fight_rate", "one_sided_rate", "both_flee_rate", "resource_rate", "wrong_flee_rate",
              "mean_F_raw", "mean_F_net", "rho_true", "rho_display", "std_c", "saturation_rate",
              "frac_raw_negative", "frac_net_zero", "fallback", "n_parent", "mean_d"]
M2_EFFECTS = ["fight_rate", "both_flee_rate", "resource_rate", "wrong_flee_rate", "mean_F_net", "rho_true",
              "saturation_rate", "frac_net_zero"]
M2_DRIFT = ["mean_d", "var_d", "mean_a", "std_a", "mean_b", "std_b"]


def milestone2(out_dir="results/milestone2", seed=20261207, M=10, processes=None):
    cfgs = {"regime1": regime1(), "regime2": regime2(), "neutral_drift": neutral_drift(),
            # provisional calibration table (plan §2.1); gamma=3, delta_c=0.2 is regime2 itself
            "calib_gamma1_dc0.5": regime2(gamma=1.0, delta_c=0.5),
            "calib_gamma1_dc0.2": regime2(gamma=1.0),
            "calib_gamma1_dc0.2_flee_color": regime2(gamma=1.0, color_after_flee=True),
            "calib_gamma5_dc0.2": regime2(gamma=5.0)}
    for C in M2_COSTS.values():
        for v, kw in M2_VARIANTS.items():
            cfgs[f"sens_C{C}_{v}_regime1"] = regime1(C_fight=C, **kw)
            cfgs[f"sens_C{C}_{v}_regime2"] = regime2(C_fight=C, **kw)

    results = run_configs(cfgs, seed, range(M), processes)
    out = Path(out_dir)
    for name, res in results.items():
        save_run(out / "runs" / name, cfgs[name], seed, res, f"milestone2/{name}")
    frames = {name: to_frame(res) for name, res in results.items()}

    base = [describe_runs(frames[n], M2_METRICS).assign(config=n) for n in cfgs if not n.startswith("sens_")]
    base.append(describe_runs(late_window(frames["neutral_drift"]), M2_METRICS).assign(config="neutral_drift_late20"))
    pd.concat(base).to_csv(out / "baseline.csv", index=False)

    sens, effects = [], []
    for label, C in M2_COSTS.items():
        for v in M2_VARIANTS:
            r1, r2 = frames[f"sens_C{C}_{v}_regime1"], frames[f"sens_C{C}_{v}_regime2"]
            cfg = cfgs[f"sens_C{C}_{v}_regime2"]
            ctx = {"cost_point": label, "C_fight": C, "variant": v,
                   "enc_per_fish": 2 * cfg.T / cfg.N, "enc_per_pair": 2 * cfg.T / (cfg.N * (cfg.N - 1))}
            sens += [describe_runs(df, M2_METRICS).assign(regime=reg, **ctx) for reg, df in (("regime1", r1), ("regime2", r2))]
            effects += [{**ctx, **paired_effect(r1, r2, k)} for k in M2_EFFECTS]
    pd.concat(sens).to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "paired_effects.csv", index=False)

    g = frames["neutral_drift"].groupby("generation")[M2_DRIFT]
    traj = pd.concat({"mean": g.mean(), "p05_reps": g.quantile(0.05), "p95_reps": g.quantile(0.95)}, axis=1)
    traj.columns = [f"{m}_{stat}" for stat, m in traj.columns]
    traj.to_csv(out / "neutral_drift_trajectory.csv")
    return out


# ---------------------------------------------------------------- Milestone 3
# (C_fight, kappa) grid shared with Milestone 4. kappa doubles so every panel mutant's cost/benefit
# crossover falls inside it: pilot expected costs E[kappa d/s] per unit kappa run from 0.025 (cond 0.2)
# to 1.11 (flat 1.0), panel average 0.31. At kappa = 0.125 every panel cost is <= 0.14 (negligible);
# at kappa = 32 the panel-average cost (~9.8) exceeds the per-fish encounter reward (~7.7 R per generation).
M3_C = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
M3_KAPPA = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
M3_DELTAS = (0.2, 0.5, 1.0)
M3_PANEL = {**{f"flat_{x:g}": (x, 0.0) for x in M3_DELTAS},   # (a, b): flat bluffer
            **{f"weak_{x:g}": (0.0, -x) for x in M3_DELTAS},  # weak fish add more
            **{f"cond_{x:g}": (0.0, x) for x in M3_DELTAS}}   # strong fish add more (conditional signaler)
M3_SEARCH_VALUES = [-0.5, -0.2, 0.0, 0.2, 0.5]
# (C_fight, kappa) for the single-mutant joint search, read off the M = 200 panel grid: costless deceit at the
# default fight cost; apparent panel boundaries (unresolved cells between invasion and resistance) at low,
# default and high fight cost; and a resistant point at the default fight cost.
M3_SEARCH_POINTS = [(1.5, 0.0), (0.5, 2.0), (1.5, 4.0), (3.0, 8.0), (1.5, 16.0)]
M3_EXTRA = 800  # extra replicates for cells left unresolved at M (selective replication)
M3_CONTROL_BATCHES, M3_CONTROL_SIZE = 10, 2000  # identical-mutant sanity check


def _invasion_job(job):
    cfg, name, a, b, n_mut, seed, reps = job
    return [{"C_fight": cfg.C_fight, "kappa": cfg.kappa, "mutant": name, "a_mut": a, "b_mut": b, "n_mut": n_mut, **row}
            for row in invasion_assay(cfg, a, b, n_mut, seed, reps)]


def run_invasions(jobs, processes=None):
    with ProcessPoolExecutor(processes) as ex:
        return pd.DataFrame([row for rows in ex.map(_invasion_job, jobs) for row in rows])


def joint_search(points, seed, M, values=M3_SEARCH_VALUES, max_expansions=2, processes=None):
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


def milestone3(out_dir="results/milestone3", seed=20261208, M=200, n_mut=2, processes=None):
    out = Path(out_dir)
    strategies = {**M3_PANEL, "control": (0.0, 0.0)}
    write_manifest(out, "milestone3/regime3_invasion", PILOT, seed, replicates=M, n_mut=n_mut, C_grid=M3_C,
                   kappa_grid=M3_KAPPA, panel=strategies, search_points=M3_SEARCH_POINTS,
                   search_values=M3_SEARCH_VALUES, extra_replicates=M3_EXTRA,
                   control_batches=[M3_CONTROL_BATCHES, M3_CONTROL_SIZE], mutant_indices=f"0..{n_mut - 1}")
    keys = ["C_fight", "kappa"]

    jobs = [(replace(PILOT, C_fight=C, kappa=k), name, a, b, n_mut, seed, range(M))
            for C in M3_C for k in M3_KAPPA for name, (a, b) in strategies.items()]
    data = run_invasions(jobs, processes)
    summary = invasion_summary(data, keys)
    summary.to_csv(out / "invasion_summary.csv", index=False)
    panel_classification(summary, keys).to_csv(out / "panel_classification.csv", index=False)

    # Selective replication: unresolved cells (and their grid point's control) get M3_EXTRA more replicates.
    unresolved = summary[summary["class"] == "unresolved"]
    extra = range(M, M + M3_EXTRA)
    jobs = [(replace(PILOT, C_fight=C, kappa=k), m, *strategies[m], n_mut, seed, extra)
            for C, k, m in zip(unresolved.C_fight, unresolved.kappa, unresolved.mutant)]
    jobs += [(replace(PILOT, C_fight=C, kappa=k), "control", 0.0, 0.0, n_mut, seed, extra)
             for C, k in sorted(set(zip(unresolved.C_fight, unresolved.kappa)))]
    data = pd.concat([data, run_invasions(jobs, processes)], ignore_index=True)
    data.to_csv(out / "invasion_replicates.csv", index=False)
    refined = invasion_summary(data, keys)
    refined.to_csv(out / "invasion_summary_refined.csv", index=False)
    panel_classification(refined, keys).to_csv(out / "panel_classification_refined.csv", index=False)
    plot_invasion_heatmaps(refined, out / "invasion_heatmaps.png", list(M3_PANEL),
                           f"Regime 3: {n_mut} mutants in N = {PILOT.N} honest residents, one generation "
                           f"(M = {M}; {M + M3_EXTRA} where unresolved at {M})")

    # Identical-mutant sanity check at the default point: M3_CONTROL_BATCHES independent batches of
    # M3_CONTROL_SIZE, on replicate indices disjoint from the grid's, plus the pooled estimate.
    start = M + M3_EXTRA
    ctrl = run_invasions([(PILOT, "control", 0.0, 0.0, n_mut, seed, range(start + i * M3_CONTROL_SIZE, start + (i + 1) * M3_CONTROL_SIZE))
                          for i in range(M3_CONTROL_BATCHES)], processes)
    ctrl["batch"] = (ctrl["replicate"] - start) // M3_CONTROL_SIZE
    rows = [dict(zip(["mean", "ci95_lo", "ci95_hi", "n"], mean_ci(g["s_mut"])), batch=b) for b, g in ctrl.groupby("batch")]
    rows.append(dict(zip(["mean", "ci95_lo", "ci95_hi", "n"], mean_ci(ctrl["s_mut"])), batch="pooled"))
    pd.DataFrame(rows).to_csv(out / "control_batches.csv", index=False)

    if M3_SEARCH_POINTS:
        sdata, slog = joint_search(M3_SEARCH_POINTS, seed, M, processes=processes)
        sdata.to_csv(out / "search_replicates.csv", index=False)
        slog.to_csv(out / "search_expansions.csv", index=False)
        pd.concat([invasion_summary(g, keys, n_panel=g["mutant"].nunique() - 1) for _, g in sdata.groupby(keys)]
                  ).to_csv(out / "search_summary.csv", index=False)
    return out


if __name__ == "__main__":
    print("wrote", {"m2": milestone2, "m3": milestone3}[sys.argv[1] if len(sys.argv) > 1 else "m2"]())
