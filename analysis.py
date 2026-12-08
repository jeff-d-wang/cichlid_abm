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
