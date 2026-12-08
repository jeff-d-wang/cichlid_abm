"""Seed determinism, scheduling independence, stream alignment and run-record serialization (plan §5 item 1)."""
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from config import SimConfig
from experiments import run_replicate, run_replicates, save_run
from model import CichlidSimulation

CFG = SimConfig(N=12, G=4, T=80, a0=0.1, b0=-0.1, k_bystanders=2)


def identical(r1, r2):
    """Bitwise equality of record lists, with NaN equal to NaN."""
    return len(r1) == len(r2) and all(
        m1.keys() == m2.keys() and all(np.array_equal(m1[k], m2[k], equal_nan=True) for k in m1)
        for m1, m2 in zip(r1, r2))


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_output(self):
        self.assertTrue(identical(run_replicate(CFG, 42, 0), run_replicate(CFG, 42, 0)))

    def test_different_seed_or_replicate_differs(self):
        base = run_replicate(CFG, 42, 0)
        self.assertFalse(identical(base, run_replicate(CFG, 43, 0)))
        self.assertFalse(identical(base, run_replicate(CFG, 42, 1)))

    def test_scheduling_does_not_change_replicates(self):
        serial = run_replicates(CFG, 7, [0, 1, 2], processes=1)
        parallel = run_replicates(CFG, 7, [2, 0, 1], processes=2)
        for r in serial:
            self.assertTrue(identical(serial[r], parallel[r]))

    def test_streams_aligned_across_configs(self):
        """Paired comparisons: a different config sees the same strengths and round inputs every generation."""
        sims = [CichlidSimulation(CFG, 9), CichlidSimulation(replace(CFG, C_fight=0.2), 9)]
        for _ in range(3):
            self.assertTrue(np.array_equal(sims[0].s, sims[1].s))
            for x, y in zip(sims[0].draw_round_inputs(), sims[1].draw_round_inputs()):
                self.assertTrue(np.array_equal(x, y))
            for sim in sims:
                sim.run_generation()


    def test_longer_horizon_extends_shorter_run(self):
        """Generation-keyed streams: the first G generations of a longer run equal a G-generation run."""
        short = CichlidSimulation(replace(CFG, G=3), 4).run()
        long = CichlidSimulation(replace(CFG, G=5), 4).run()
        self.assertTrue(identical(short, long[:3]))


class TestSerialization(unittest.TestCase):
    def test_save_run(self):
        results = run_replicates(CFG, 5, [0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            out = save_run(tmp, CFG, 5, results, "unit-test")
            manifest = json.loads((Path(out) / "manifest.json").read_text())
            self.assertEqual(SimConfig(**manifest["config"]), CFG)
            self.assertEqual((manifest["seed"], manifest["replicates"]), (5, [0, 1]))
            self.assertEqual(manifest["experiment_id"], "unit-test")
            self.assertIn("reproduction", manifest["streams"])
            self.assertTrue({"python", "numpy", "scipy"} <= manifest["software"].keys())
            self.assertTrue(manifest["code_version"])
            with open(Path(out) / "timeseries.csv") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2 * CFG.G)
        for row in rows:
            original = results[int(row["replicate"])][int(row["generation"])]
            for k, v in original.items():
                self.assertTrue(np.array_equal(float(row[k]), v, equal_nan=True), k)  # bitwise round trip


if __name__ == "__main__":
    unittest.main()
