"""Deterministic unit tests for the engine's rules (plan §5 items 2, 3, 5, 6, 8-11)."""
import copy
import math
import unittest
import warnings

import numpy as np

from config import SimConfig
from metrics import rate, spearman
from model import CichlidSimulation, deceit_phenotype, selection_weights, win_probability


def make_sim(seed=1, **kw):
    return CichlidSimulation(SimConfig(**{"N": 6, "G": 1, "T": 20, **kw}), seed=seed)


def sig(z):
    return 1.0 / (1.0 + math.exp(-z))


class TestConfig(unittest.TestCase):
    def test_rejects_invalid(self):
        for bad in ({"N": 1}, {"k_bystanders": 5, "N": 6}, {"R": 0}, {"kappa": -1}, {"delta_c": 0}, {"beta3": 1, "F0": 0}, {"death": True, "F0": 0}):
            with self.assertRaises(ValueError):
                SimConfig(**bad)

    def test_json_round_trip(self):
        cfg = SimConfig(C_fight=0.7, kappa=0.3, k_bystanders=2)
        self.assertEqual(SimConfig.from_json(cfg.to_json()), cfg)


class TestLogisticRule(unittest.TestCase):
    def test_win_probability_known_cases(self):
        self.assertAlmostEqual(win_probability(2.0, 2.0, 3.0), 0.5)
        self.assertAlmostEqual(win_probability(2.0, 1.0, 3.0), 8 / 9)
        self.assertAlmostEqual(win_probability(2.0, 1.0, 1.0), 2 / 3)
        self.assertAlmostEqual(win_probability(5.0, 1.0, 0.0), 0.5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no overflow on extreme strengths
            self.assertEqual(win_probability(1e300, 1e-300, 5.0), 1.0)

    def test_fight_probability_matches_formula(self):
        sim = make_sim(beta0=0.3, beta1=1.2, beta2=0.7)
        sim.c[:2], sim.d[:2] = [0.4, -0.2], [0.0, 0.5]
        sim.ranks[0, 0], sim.ranks[0, 1] = 0.4, -0.2
        z = 0.3 + 1.2 * (0.4 - (-0.2 + 0.5)) + 0.7 * (0.4 - (-0.2))
        self.assertAlmostEqual(sim.fight_probability(0, 1), sig(z))

    def test_reserves_term(self):
        """beta3 adds beta3 * (F_i - F0) / F0; depleted fish fight less when beta3 > 0; beta3 = 0 ignores F."""
        sim = make_sim(beta0=0.3, beta1=1.2, beta2=0.7, beta3=2.0, F0=10.0)
        sim.c[:2], sim.d[:2] = [0.4, -0.2], [0.0, 0.5]
        sim.ranks[0, 0], sim.ranks[0, 1] = 0.4, -0.2
        sim.F[0] = 7.0
        z = 0.3 + 1.2 * (0.4 - (-0.2 + 0.5)) + 0.7 * (0.4 - (-0.2)) + 2.0 * (7.0 - 10.0) / 10.0
        self.assertAlmostEqual(sim.fight_probability(0, 1), sig(z))
        full = sim.fight_probability(0, 1)
        sim.F[0] = 4.0
        self.assertLess(sim.fight_probability(0, 1), full)
        off = make_sim(beta3=0.0)
        p = off.fight_probability(0, 1)
        off.F[0] = 0.0
        self.assertEqual(off.fight_probability(0, 1), p)

    def test_shared_inflation_lowers_fight_probability(self):
        pairs = [(i, j) for i in range(6) for j in range(6) if i != j]
        for beta1, changes in ((1.0, True), (0.0, False)):
            sim = make_sim(beta1=beta1)
            sim.c[:] = np.linspace(-0.6, 0.4, 6)
            before = [sim.fight_probability(i, j) for i, j in pairs]
            rho = spearman(sim.c + sim.d, sim.s)
            sim.d += 0.5
            after = [sim.fight_probability(i, j) for i, j in pairs]
            if changes:
                self.assertTrue(all(x < y for x, y in zip(after, before)))
            else:
                self.assertEqual(after, before)
            self.assertAlmostEqual(spearman(sim.c + sim.d, sim.s), rho)

    def test_expected_payoff_formula(self):
        """§2.3: E[dF_i] = p_i [R - p_j((1-q_i)R + C)], checked against the engine's own resolution."""
        sim = make_sim(R=1.0, C_fight=0.8, beta0=0.2)
        sim.c[:2] = [0.3, -0.1]
        i, j = 0, 1
        p_i, p_j = sim.fight_probability(i, j), sim.fight_probability(j, i)
        q = win_probability(sim.s[i], sim.s[j], sim.cfg.gamma)

        def gain(fi, fj, u):
            s = copy.deepcopy(sim)
            s.resolve(i, j, fi, fj, u)
            return s.F[i] - sim.F[i]

        enumerated = (p_i * p_j * (q * gain(True, True, 0.0) + (1 - q) * gain(True, True, 1.0))
                      + p_i * (1 - p_j) * gain(True, False, 0.0)
                      + (1 - p_i) * p_j * gain(False, True, 0.0))
        formula = p_i * (1.0 - p_j * ((1 - q) * 1.0 + 0.8))
        self.assertAlmostEqual(enumerated, formula)


class TestResolution(unittest.TestCase):
    def test_payoff_and_color_conservation(self):
        R, C, dc = 1.0, 1.5, 0.2
        for fi, fj, dF in ((True, True, R - 2 * C), (True, False, R), (False, True, R), (False, False, 0.0)):
            sim = make_sim(R=R, C_fight=C, delta_c=dc)
            F0 = sim.F.copy()
            sim.resolve(0, 1, fi, fj, 0.5)
            self.assertAlmostEqual((sim.F - F0).sum(), dF)
            self.assertAlmostEqual(sim.c.sum(), 0.0)
            self.assertTrue(np.array_equal(sim.F[2:], F0[2:]))
        sim = make_sim(delta_c=dc)
        sim.resolve(0, 1, True, True, 0.0)  # u=0 < q: i wins
        self.assertEqual((sim.c[0], sim.c[1]), (dc, -dc))
        sim = make_sim()
        sim.resolve(0, 1, True, False, 0.0)  # one-sided: no color change
        self.assertTrue(np.all(sim.c == 0))
        sim = make_sim(delta_c=dc, color_after_flee=True)
        sim.resolve(0, 1, False, True, 0.0)  # sensitivity variant: fighter 1 gains color
        self.assertEqual((sim.c[0], sim.c[1]), (-dc, dc))

    def test_elo_updates_only_observer_rows(self):
        for fi, fj, K in ((True, True, 0.5), (True, False, 0.1), (False, True, 0.1)):
            sim = make_sim(K_fight=0.5, K_flee=0.1, k_bystanders=2)
            sim.ranks[:] = np.random.default_rng(0).normal(size=(6, 6))
            old = sim.ranks.copy()
            sim.resolve(0, 1, fi, fj, 0.0, bystanders=[3, 4])
            w, l = (0, 1) if fi else (1, 0)
            diff = sim.ranks - old
            for m in (w, l, 3, 4):
                expected = K * (1 - sig(old[m, w] - old[m, l]))
                self.assertAlmostEqual(diff[m, w], expected)
                self.assertAlmostEqual(diff[m, l], -expected)
            touched = np.zeros((6, 6), bool)
            touched[np.ix_([w, l, 3, 4], [w, l])] = True
            self.assertTrue(np.all(diff[~touched] == 0))

    def test_both_flee_changes_nothing(self):
        sim = make_sim(k_bystanders=2)
        sim.ranks[:] = 0.3
        state = (sim.F.copy(), sim.c.copy(), sim.ranks.copy())
        sim.resolve(0, 1, False, False, 0.0, bystanders=[3, 4])
        for before, after in zip(state, (sim.F, sim.c, sim.ranks)):
            self.assertTrue(np.array_equal(before, after))

    def test_bystanders_distinct_and_exclude_participants(self):
        sim = make_sim(k_bystanders=4, T=200)
        I, J, _, _, B = sim.draw_round_inputs()
        self.assertTrue(np.all(I != J))
        self.assertEqual(B.shape, (200, 4))
        for i, j, row in zip(I, J, B):
            self.assertEqual(len(set(row)), 4)
            self.assertNotIn(i, row)
            self.assertNotIn(j, row)


class TestDeath(unittest.TestCase):
    def test_depleted_fish_sit_out_only_with_death(self):
        """With death, a fish at F <= 0 takes part in no encounter; other encounters and draws are unchanged."""
        runs = {}
        for death in (False, True):
            sim = make_sim(seed=3, T=200, death=death)
            sim.F[0] = 0.0
            I, J, *_ = sim.draw_round_inputs()
            c0, rank0 = sim.c[0], sim.ranks[:, 0].copy()
            m = sim.play_generation()
            involved = int(np.sum((I == 0) | (J == 0)))
            runs[death] = (sim, m, involved, c0, rank0)
        sim, m, involved, c0, rank0 = runs[True]
        self.assertGreater(involved, 0)
        self.assertEqual(m["n_skipped"], involved)
        self.assertEqual(m["n_encounters"], 200 - involved)
        self.assertEqual((sim.F[0], sim.c[0]), (0.0, c0))
        self.assertTrue(np.array_equal(sim.ranks[:, 0], rank0))
        self.assertEqual(sim.F_net[0], 0.0)
        self.assertGreaterEqual(m["frac_depleted"], 1 / 6)
        off, m_off = runs[False][0], runs[False][1]
        self.assertEqual(m_off["n_skipped"], 0)
        self.assertEqual(m_off["n_encounters"], 200)
        self.assertNotEqual(off.F[0], 0.0)


class TestDeceitAndSelection(unittest.TestCase):
    def test_deceit_phenotype(self):
        e = math.e
        a = np.array([0.5, 0.0, 0.0, 0.2, -0.3])
        b = np.array([0.0, 1.0, -1.0, -1.0, 0.1])
        s = np.array([2.0, e, e, 1 / e, 1.0])
        np.testing.assert_allclose(deceit_phenotype(a, b, s), [0.5, 1.0, 0.0, 1.2, 0.0])

    def test_cost_charged_on_clipped_phenotype(self):
        sim = make_sim(kappa=2.0, N=3)
        sim.s[:], sim.F[:] = [0.5, 2.0, 1.0], [10.0, 10.0, 0.5]
        sim.d[:] = deceit_phenotype(np.array([0.3, -0.5, 1.0]), np.zeros(3), sim.s)  # [0.3, 0 (clipped), 1.0]
        F_raw, F_net, weights, fallback = sim.selection()
        np.testing.assert_allclose(F_raw, [10 - 2 * 0.3 / 0.5, 10.0, 0.5 - 2.0])
        np.testing.assert_allclose(F_net, [8.8, 10.0, 0.0])
        np.testing.assert_allclose(weights, [8.8 / 18.8, 10 / 18.8, 0.0])
        self.assertFalse(fallback)

    def test_selection_weights_and_fallback(self):
        w, fb = selection_weights(np.array([0.0, 1.0, 3.0]))
        np.testing.assert_allclose(w, [0, 0.25, 0.75])
        self.assertFalse(fb)
        self.assertAlmostEqual(1 / np.sum(w ** 2), 1.6)  # N_parent
        w, fb = selection_weights(np.zeros(4))
        self.assertTrue(fb)
        self.assertFalse(np.any(np.isnan(w)))
        np.testing.assert_allclose(w, 0.25)

    def test_mutation(self):
        sim = make_sim(sigma_m=0.0)
        sim.a[:], sim.b[:] = np.arange(6.0), -np.arange(6.0)
        self.assertTrue(np.all(sim.reproduce(np.eye(6)[2]) == 2))
        self.assertTrue(np.all(sim.a == 2.0) and np.all(sim.b == -2.0))  # exact: no mutation

        sim = make_sim(sigma_m=0.1, N=4000)
        sim.reproduce(np.full(4000, 1 / 4000))
        eps = np.concatenate([sim.a, sim.b])  # parents had a = b = 0, so children are pure noise
        self.assertAlmostEqual(eps.std(), 0.1, delta=0.005)
        self.assertAlmostEqual(eps.mean(), 0.0, delta=0.005)

    def test_honest_invariance(self):
        sim = CichlidSimulation(SimConfig(N=10, G=5, T=50, sigma_m=0.0), seed=3)
        for m in sim.run():
            self.assertEqual(m["mean_d"], 0.0)
            self.assertTrue(np.all(sim.d == 0) and np.all(sim.a == 0) and np.all(sim.b == 0))

    def test_zero_sensitivity_deceit_costs_but_changes_nothing_else(self):
        cfg = dict(N=10, G=1, T=200, beta1=0.0, kappa=1.0, sigma_m=0.0)
        honest = CichlidSimulation(SimConfig(**cfg), seed=5)
        bluff = CichlidSimulation(SimConfig(**cfg, a0=0.5), seed=5)
        s = honest.s.copy()
        mh, mb = honest.run_generation(), bluff.run_generation()
        for key in ("n_fights", "n_one_sided", "n_both_flee", "n_wrong_flee"):
            self.assertEqual(mh[key], mb[key])
        self.assertAlmostEqual(mh["mean_F_raw"] - mb["mean_F_raw"], np.mean(0.5 / s))


class TestMetrics(unittest.TestCase):
    def test_nan_guards(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertTrue(math.isnan(spearman(np.zeros(5), np.arange(5.0))))
            self.assertTrue(math.isnan(rate(3, 0)))
        self.assertAlmostEqual(spearman(np.arange(5.0), np.arange(5.0) ** 3), 1.0)

    def test_accounting_identities(self):
        sim = CichlidSimulation(SimConfig(N=20, G=3, T=300, a0=0.3, b0=0.2, sigma_m=0.1), seed=11)
        for m in sim.run():
            self.assertEqual(m["n_encounters"], 300)
            self.assertEqual(m["n_fights"] + m["n_one_sided"] + m["n_both_flee"], 300)
            self.assertEqual(m["n_resources"], m["n_fights"] + m["n_one_sided"])
            self.assertAlmostEqual(m["var_display"], m["var_c"] + m["var_d"] + 2 * m["cov_cd"])
            self.assertLessEqual(m["n_bluff_wins"], m["n_wrong_flee"])


class TestAnalysis(unittest.TestCase):
    def test_mean_ci_and_paired_effect(self):
        import pandas as pd
        from analysis import mean_ci, paired_effect
        m, lo, hi, n = mean_ci([1.0, 2.0, 3.0, float("nan")])
        self.assertEqual((m, n), (2.0, 3))
        self.assertAlmostEqual(hi - m, 4.302653 / math.sqrt(3), places=5)  # t(0.975, 2) * sd / sqrt(n)
        a = pd.DataFrame({"replicate": [0, 0, 1, 1], "x": [1.0, 3.0, 5.0, 5.0]})
        b = pd.DataFrame({"replicate": [0, 0, 1, 1], "x": [2.0, 4.0, 8.0, 8.0]})
        eff = paired_effect(a, b, "x")  # per-replicate differences 1 and 3
        self.assertEqual((eff["effect"], eff["n_reps"]), (2.0, 2))

    def test_invasion_classes(self):
        import pandas as pd
        from analysis import invasion_summary, panel_classification
        reps = np.arange(4)
        rows = []
        for mutant, s, expressed in (("control", [0.1, -0.1, 0.2, 0.0], 0.0), ("up", [0.6, 0.5, 0.7, 0.4], 1.0),
                                     ("hidden", [0.1, -0.1, 0.2, 0.0], 0.0), ("noisy", [0.5, -0.5, 0.6, -0.4], 1.0)):
            rows += [{"C_fight": 1.0, "kappa": 0.0, "mutant": mutant, "replicate": r, "s_mut": v, "fallback": 0,
                      "d_mut": expressed, "expressed_mut": expressed, "cost_mut": 0.0, "frac_net_zero": 0.0}
                     for r, v in zip(reps, s)]
        summ = invasion_summary(pd.DataFrame(rows), ["C_fight", "kappa"], n_panel=2).set_index("mutant")
        self.assertEqual(summ.loc["control", "class"], "neutral control")
        self.assertEqual(summ.loc["hidden", "class"], "never expressed")
        self.assertEqual(summ.loc["up", "class"], "invasion-supported")  # matched diffs 0.5, 0.6, 0.5, 0.4
        self.assertEqual(summ.loc["noisy", "class"], "unresolved")
        panel = panel_classification(summ.reset_index(), ["C_fight", "kappa"]).iloc[0]
        self.assertEqual((panel["panel_class"], panel["invaders"]), ("invasion-supported", "up"))


    def test_dynamics_labels(self):
        import pandas as pd
        from analysis import band, dynamics_label
        self.assertEqual([band(0.2, 0.5, 0.1), band(-0.5, -0.2, 0.1), band(-0.05, 0.08, 0.1), band(-0.3, 0.05, 0.1)],
                         ["above", "below", "within", "unresolved"])
        mk = lambda bands, checks: pd.DataFrame({"band": bands, "check": checks})
        self.assertEqual(dynamics_label(mk(["above", "within"], ["G500->G1000", "init a - b at G1000"])), "transient")
        self.assertEqual(dynamics_label(mk(["within", "below"], ["G500->G1000", "init a - b at G1000"])),
                         "initialization-dependent")
        self.assertEqual(dynamics_label(mk(["within", "within"], ["late change G1000", "init a - b at G1000"])),
                         "approximately stationary")
        self.assertEqual(dynamics_label(mk(["within", "unresolved"], ["late change G1000", "init a - b at G1000"])),
                         "unresolved")

    def test_oscillation_and_sensitivity_calls(self):
        from analysis import sensitivity_band, trust_outcome, zigzag
        t = np.arange(40)
        legs, peaks = zigzag(np.sin(2 * np.pi * t / 12), 0.5)
        self.assertEqual((legs, list(np.diff(peaks))), (7, [12, 12]))  # ~3 cycles, period 12
        self.assertEqual(zigzag(np.linspace(0, 3, 40), 0.5)[0], 1)  # a trend is one leg, not a cycle
        self.assertEqual(zigzag(np.r_[np.linspace(1, 0, 20), np.linspace(0, 1, 20)], 0.5)[0], 2)  # one excursion
        self.assertEqual([sensitivity_band(*ci, 1.0, 0.25, 0.25) for ci in ((0.0, 0.2), (0.3, 0.6), (1.3, 2), (0.8, 1.2), (0.5, 1.1))],
                         ["lost", "reduced", "increased", "near start", "unresolved"])
        self.assertEqual(trust_outcome(["lost"] * 3, ["degraded"] * 3, "transient", False, False), "loss of color sensitivity")
        self.assertEqual(trust_outcome(["lost"] * 3, ["degraded"] * 3, "transient", False, True), "transient")
        self.assertEqual(trust_outcome(["increased"] * 3, ["retained"] * 3, "unresolved", False, False),
                         "persistent informative signaling")


class TestReceiverEvolution(unittest.TestCase):
    def test_theta_inherited_mutated_and_clipped(self):
        fixed, evolving = make_sim(G=3, beta1=0.8), make_sim(G=3, beta1=0.8, sigma_beta=0.5)
        fixed.run(), evolving.run()
        np.testing.assert_array_equal(fixed.theta, 0.8)  # sigma_beta = 0: Phases 1-2 receivers
        self.assertGreater(np.ptp(evolving.theta), 0)
        np.testing.assert_array_equal(evolving.beta1, np.maximum(0.0, evolving.theta))
        # theta draws follow (a, b) draws, so generation 0's deceit mutations are shared across arms
        f, e = make_sim(beta1=0.8), make_sim(beta1=0.8, sigma_beta=0.5)
        f.play_generation(), e.play_generation()
        pf, pe = f.reproduce(f.weights), e.reproduce(e.weights)
        np.testing.assert_array_equal(pf, pe)
        np.testing.assert_array_equal((f.a, f.b), (e.a, e.b))


if __name__ == "__main__":
    unittest.main()
