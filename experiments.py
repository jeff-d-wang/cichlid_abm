"""Regimes, replicate runners, run records, and milestone drivers.

Run Milestone 2:  python3 experiments.py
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

from analysis import describe_runs, late_window, paired_effect, to_frame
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


def save_run(out_dir, cfg, seed, results, experiment_id):
    """Write manifest.json (config, seeds, streams, versions) and replicate-level timeseries.csv."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment_id": experiment_id,
        "config": asdict(cfg),
        "seed": seed,
        "replicates": sorted(results),
        "seed_derivation": "numpy SeedSequence(seed, spawn_key=(replicate, stream_id, generation))",
        "streams": STREAMS,
        "code_version": code_version(),
        "software": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "platform": platform.platform()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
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


if __name__ == "__main__":
    print("wrote", milestone2())
