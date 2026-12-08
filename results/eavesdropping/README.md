# Eavesdropping: does watching others' fights change deceit evolution?

Phase 2 ablation over the number of bystanders k.

Regenerate with `python3 experiments.py eavesdropping` (seed 20261210; about 35 min on 8 cores).

**What changes.** After every fight or one-sided flee, k distinct bystanders apply the same Elo update to their own rows of perceived ranks:
- bystanders are drawn uniformly from the fish not involved, and k ≤ N − 2;
- they use the same K as the participants;
- both-flee encounters are not seen.

Everything else is as in the deceit sweep (`../deceit_sweep/`).

**Design:**

| Element | Setting |
| :--- | :--- |
| Bystander counts | k ∈ {0, 2, 5, 10} |
| Mutation | σ_m = 0.05 |
| Replicates | M = 30 |
| Run length | G = 1000; late windows at G = 100, 500, 1000 |
| Starting genotypes | honest (0, 0), flat-inflated (0.5, 0), positive-slope (0, 0.5) |
| References | Neutral drift and honest baseline, both re-run at each k |

The deceit-sweep tolerances and dynamics checks apply unchanged.

**Pairing.** Bystander keys are drawn for every k, so replicate *r* sees the same strengths, pairings and decision/fight draws at every k. The main estimate is therefore the paired per-replicate difference (value at k) − (value at k = 0).

**Points, chosen near apparent boundaries:**

| (C_fight, κ) | Why |
| :--- | :--- |
| (0.5, 2) | Invasion-test panel unresolved at low fight cost |
| (2, 8) | Invasion-test panel unresolved at C = 2 |
| (1.5, 2) | Deceit-sweep inflation boundary at the default fight cost |
| (3, 4) | Deceit-sweep handicap-style point at high fight cost |

## Behavioral effect of eavesdropping (honest populations, G = 100)
In Regime 2, eavesdropping has a small effect that grows with k and is precisely estimated:

| k | Δ fight rate | Δ wrong-flee rate | Δ both-flee rate | Δ F̄_net | Δ N_parent | Δ ρ_true |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | −0.0007 | −0.0013 | −0.0016 | +0.038 | −0.07 | +0.000 |
| 5 | −0.0020 | −0.0030 | −0.0037 | +0.096 | −0.18 | −0.000 |
| 10 | −0.0041 [−0.0044, −0.0038] | −0.0059 [−0.0064, −0.0055] | −0.0072 [−0.0075, −0.0069] | +0.195 [+0.186, +0.204] | −0.34 [−0.36, −0.31] | −0.000 [−0.002, +0.001] |

- Baselines at k = 0: fight rate 0.219, wrong-flee 0.357, F̄_net 11.15, N_parent 44.0.
- With 10 bystanders, fish make slightly fewer mistaken retreats and win slightly more food, raising F̄_net by about 1.8%.
- Fitness variance rises a little, so N_parent falls.
- Earned color is no more honest than before (ρ_true unchanged).

## Effect on deceit evolution (`k_effects.csv`)
Paired effects at G = 1000 (late window), honest start; mean [95% CI] against k = 0:

| (C, κ) | Value at k = 0 | Δ d̄ at k = 2 / 5 / 10 | Δ ρ_display at k = 10 | Δ resource rate at k = 10 |
| :--- | :--- | :--- | :--- | :--- |
| (0.5, 2) | d̄ 0.11, ρ_display 0.69 | +0.08 / −0.02 / +0.07 (all CIs include 0) | −0.09 [−0.19, +0.02] | −0.01 [−0.04, +0.01] |
| (1.5, 2) | d̄ 0.89, ρ_display 0.83 | +0.03 / +0.07 / +0.06 (all include 0) | −0.03 [−0.12, +0.06] | −0.01 [−0.05, +0.03] |
| (2, 8) | d̄ 0.03, ρ_display 0.70 | −0.00 / −0.01 / −0.01 (all include 0) | −0.01 [−0.02, +0.01] | +0.008 [+0.004, +0.012] |
| (3, 4) | d̄ 0.84, ρ_display 0.89 | +0.02 / −0.01 / −0.02 (all include 0) | −0.00 [−0.02, +0.02] | +0.01 [−0.00, +0.03] |

**Across all 36 paired comparisons per metric at G = 1000** (4 points × 3 k × 3 inits):
- **Deceit and signal honesty: no detectable shift.**
  - d̄: 1 of 36 changed
  - ρ_display: 1 of 36
  - ρ_deceit: 3 of 36
  - resource acquisition: 4 of 36
  - At 95% per-test coverage, chance alone gives about 1.8 per 36, so these are consistent with no effect.
- **Change bounds.** Where CIs are tight, eavesdropping changed d̄ by at most a few hundredths. Elsewhere the CIs (up to ±0.17) cannot exclude changes of that size: the shifts are *null or uncertain*, not demonstrably zero.
- **Fitness rises at the low-noise points.** F̄_net increased in 11 of 36 comparisons: 8 of the 9 k × init cells at (2, 8), plus all three inits at (3, 4) with k = 10. The increases ranged +0.07 to +0.26, matching the honest-population effect above.
- **Selection diagnostics.**
  - N_parent fell in 7 of 36 comparisons, by up to 0.35.
  - The floor fraction at (2, 8) rose by 0.003 at k = 10.
  - There was no uniform fallback at any k.
- **A tentative slope pattern.** At the two low-expression points, (0.5, 2) and (2, 8), b̄ and ρ_deceit drift downward as k rises; at (2, 8) with k = 10, b̄ −0.64 [−1.21, −0.06]. But these points express almost no deceit (d̄ ≤ 0.11), and the effect reaches the 95% level in only that one cell. It is a hypothesis for follow-up, not a finding.
- **G = 100 and G = 500 broadly agree.**
  - At G = 100, fight rate fell in 8 of 36 comparisons, mostly early-phase behavior. d̄ shifted in 5 of 36, slightly above chance but of mixed sign: 4 up, 1 down, each ≤ 0.13.
  - At G = 500, d̄ and ρ_display shifted in 2 and 3 of 36, consistent with chance. Resource acquisition rose in 6 of 36, by small amounts.

## Outcome axes and dynamics (`axes.csv`, `dynamics_checks.csv`)
**Dynamics labels are identical at every k:**
- (2, 8): **approximately stationary** at k = 0, 2, 5 and 10.
- (0.5, 2), (1.5, 2) and (3, 4): **unresolved** at every k. No movement was detected, but CIs are wider than the tolerance, as in the deceit sweep.

**Rank order and condition dependence are stable across k:**
- From the honest start, rank order stays **retained** at every point and k, except (0.5, 2) with k = 10, which is unresolved: ρ_display 0.60 [0.51, 0.70].
- Across all inits, the only other non-retained calls are single-init *unresolved* cells at (0.5, 2) with k = 0 and (1.5, 2) with k = 5. Nothing is degraded.
- Condition dependence stays **positive** at (1.5, 2) and (3, 4) for every k.

**The inflation calls flip, but that is reference noise, not an eavesdropping effect.** At (1.5, 2) and (3, 4) the inflation call goes unresolved → elevated at k = 5 → unresolved at k = 10. The paired d̄ effects at those points are null (table above). What moves is the neutral reference, which is re-run at each k and is very noisy at G = 1000:

| C | Neutral late d̄ at k = 0 | k = 2 | k = 5 | k = 10 |
| :--- | :--- | :--- | :--- | :--- |
| 1.5 | 0.69 [0.42, 0.95] | 0.68 | 0.34 [0.16, 0.51] | 0.53 |
| 3 | 0.76 [0.47, 1.04] | 0.68 | 0.37 [0.17, 0.56] | 0.51 |

Read inflation-against-neutral calls at long horizons with that reference uncertainty in mind.

## Interpretation
- **Bystanders adjust behavior slightly but leave deceit unchanged.** In this model, up to 10 eavesdroppers per resolved encounter (20% of the population) slightly reduce fights and mistaken retreats and raise mean fitness. But at the boundary points tested, they do not detectably change how much deceit evolves, whether it tracks strength, or how informative displays are.
- **The handicap-style outcome at (3, 4) is robust to eavesdropping.** d̄ ≈ 0.84, ρ_deceit ≈ 0.91 and ρ_display ≈ 0.89 at every k.
- **One possible reason, not tested here.** Under the default β2 = 1, rank information spreading through bystanders mostly duplicates what earned color already conveys (baseline calibration: color carries most of the useful information). An ablation with β2 = 0 or a stronger rank weight would test this.

## Limits
- Four (C, κ) points, N = 50, fixed receivers.
- Bystanders use the participants' K. Eavesdroppers that discount observed outcomes, or see both-flee encounters, were not tested.
- With M = 30, deceit effects smaller than about ±0.1 at the high-deceit points cannot be excluded.

## Files
| File | Contents |
| :--- | :--- |
| `manifest.json` | Config, points, k values, inits, tolerances, pairing note, seeds, stream mapping, code and software versions |
| `k_effects.csv` | Paired (k − 0) effects per point × init × horizon × metric, with CI and call |
| `summary.csv` | Late-window summaries per point × k × init × horizon (100, 500, 1000) |
| `axes.csv` | Outcome axes per point × k × init × horizon, against the k-matched neutral reference and honest baseline |
| `dynamics_checks.csv` | Horizon, late-change and init checks with dynamics label per point × k |
| `k_response.png` | Late-window means against k at G = 1000 (honest start), 95% CI bars |
| `*.parquet` | Replicate × generation time series (git-ignored) |
