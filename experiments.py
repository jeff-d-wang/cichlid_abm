"""Replicate runners and run records. Regimes 1-5 and invasion tests arrive in later milestones."""
import csv
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import repeat
from pathlib import Path

import numpy as np
import scipy

from model import STREAMS, CichlidSimulation


def run_replicate(cfg, seed, replicate):
    return CichlidSimulation(cfg, seed, replicate).run()


def run_replicates(cfg, seed, replicates, processes=1):
    """{replicate: per-generation records}. Output depends only on (cfg, seed, replicate), not scheduling."""
    replicates = list(replicates)
    if processes == 1:
        results = [run_replicate(cfg, seed, r) for r in replicates]
    else:
        with ProcessPoolExecutor(processes) as ex:
            results = list(ex.map(run_replicate, repeat(cfg), repeat(seed), replicates))
    return dict(zip(replicates, results))


def code_version():
    here = Path(__file__).parent
    try:
        git = lambda *args: subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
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
