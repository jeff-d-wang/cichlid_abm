"""Per-generation metrics (plan §2.5). Undefined quantities are NaN, never an exception."""
import numpy as np
from scipy.stats import rankdata

NAN = float("nan")


def spearman(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return NAN
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def rate(num, den):
    return num / den if den else NAN


def generation_metrics(generation, a, b, s, c, d, F_raw, F_net, weights, fallback, counts, R, theta, beta1, kappa):
    display = c + d
    var_c, var_d, var_display = float(np.var(c)), float(np.var(d)), float(np.var(display))
    n_enc = counts["fights"] + counts["one_sided"] + counts["both_flee"]
    n_res = counts["fights"] + counts["one_sided"]
    q05, q25, q50, q75, q95 = (float(v) for v in np.quantile(F_raw, [0.05, 0.25, 0.5, 0.75, 0.95]))
    b05, b50, b95 = (float(v) for v in np.quantile(beta1, [0.05, 0.5, 0.95]))
    return {
        "generation": generation,
        # genotype
        "mean_a": float(np.mean(a)), "std_a": float(np.std(a)),
        "mean_b": float(np.mean(b)), "std_b": float(np.std(b)),
        # phenotype (population variances, so var_display = var_c + var_d + 2 cov_cd)
        "mean_d": float(np.mean(d)), "var_d": var_d, "var_c": var_c, "std_c": float(np.sqrt(var_c)),
        "cov_cd": float(np.mean((c - c.mean()) * (d - d.mean()))), "var_display": var_display,
        "var_ratio_d_display": rate(var_d, var_display),
        # rank-order honesty
        "rho_display": spearman(display, s), "rho_true": spearman(c, s), "rho_deceit": spearman(d, s),
        # behavior (counts kept beside every rate)
        "n_encounters": n_enc, "n_fights": counts["fights"], "n_one_sided": counts["one_sided"],
        "n_both_flee": counts["both_flee"],
        "fight_rate": rate(counts["fights"], n_enc), "one_sided_rate": rate(counts["one_sided"], n_enc),
        "both_flee_rate": rate(counts["both_flee"], n_enc),
        "n_wrong_flee": counts["wrong_flee"], "wrong_flee_rate": rate(counts["wrong_flee"], counts["one_sided"]),
        "n_bluff_wins": counts["bluff_wins"], "bluff_win_rate": rate(counts["bluff_wins"], counts["one_sided"]),
        "n_resources": n_res, "resource_rate": rate(n_res, n_enc), "resources_per_fish": n_res * R / len(s),
        "n_decisions": 2 * n_enc, "n_saturated": counts["saturated"],
        "saturation_rate": rate(counts["saturated"], 2 * n_enc),
        # within-generation depletion: F <= 0 at generation end (dead if cfg.death), encounters skipped as a result
        "frac_depleted": counts["depleted"] / len(s), "n_skipped": counts["skipped"],
        "skipped_rate": rate(counts["skipped"], n_enc + counts["skipped"]),
        # fitness and selection
        "mean_F_raw": float(np.mean(F_raw)), "mean_F_net": float(np.mean(F_net)),
        "F_raw_q05": q05, "F_raw_q25": q25, "F_raw_q50": q50, "F_raw_q75": q75, "F_raw_q95": q95,
        "frac_raw_negative": float(np.mean(F_raw < 0)), "frac_net_zero": float(np.mean(F_net == 0)),
        "fallback": int(fallback), "n_parent": float(1.0 / np.sum(weights ** 2)),
        "mean_cost": float(np.mean(kappa * d / s)),
        # Phase 3 receivers: genotype theta, phenotype beta1 = max(0, theta)
        "mean_theta": float(np.mean(theta)), "std_theta": float(np.std(theta)),
        "mean_beta1": float(np.mean(beta1)), "std_beta1": float(np.std(beta1)),
        "beta1_q05": b05, "beta1_q50": b50, "beta1_q95": b95, "frac_beta1_zero": float(np.mean(beta1 == 0)),
        # selection differentials sum(w x) - mean(x): the change in a genotype mean that selection alone would cause
        "sel_a": float(weights @ a - a.mean()), "sel_b": float(weights @ b - b.mean()),
        "sel_theta": float(weights @ theta - theta.mean()),
    }
