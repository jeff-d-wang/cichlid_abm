# Deceit Sweep: how does deceit evolve across fight cost and deceit cost?

Deceit evolution from honesty and the 2D (C_fight, κ) phase-diagram sweep, plus long-horizon runs in `long_horizons/`.

**Regenerate:**
- `python3 experiments.py deceit_sweep`: sweep, neutral reference and honest baseline. About 6 min on 8 cores.
- `python3 experiments.py long_horizons`: extended horizons (writes `long_horizons/`). About 15 min.

Both use seed 20261209.

**Design:**
- **Starting point and settings:** deceit evolves from a = b = 0 with σ_m = 0.05, N = 50, T = 500, γ = 3, β1 = β2 = 1, under fixed receivers.
- **Regime 4** is the κ = 0 row. **Regime 5** is the full (C_fight, κ) grid shared with the invasion tests (`../invasion/`).
- **Sweep:** M = 30 replicates, G = 100. Summaries use the late window (final 20% of generations), per-replicate means.
- **Intervals:**
  - **CI:** a 95% t-interval across replicates.
  - **[p05, p95]:** the replicate spread.
- **Pairing:** replicate *r* shares strengths, pairings and draws across every config, so differences from the neutral reference are paired.

**References:**
- **Neutral reference:** β1 = 0, κ = 0, σ_m = 0.05, run at each C_fight. Deceit can neither change behavior nor cost anything, so its d̄ is pure mutation, drift and clipping.
- **Honest baseline:** Regime 2 at C = 1.5 (behavior does not depend on C), with late ρ_display = 0.690.

## Pilot and prespecified tolerances
A 300-generation pilot (M = 10, seed 99) was run before the sweep, at κ = 0 (C = 0, 1.5, 3), C = 1.5 (κ = 4, 32), neutral and honest. What it showed:
- **Costless deceit keeps rising.** At C = 1.5, d̄ was 0.99 at G = 100 and 2.23 at G = 300, with replicate s.d. up to 0.5.
- **κ = 4** drives d̄ to about 0.08 with ρ_display about 0.69.
- **κ = 32** gives d̄ ≈ 0.003.

These tolerances were fixed in code (`TOL` in `experiments.py`) from the pilot, before the main sweep:

| Axis | Rule |
| :--- | :--- |
| Inflation | **elevated** if the CI of (d̄ − neutral d̄) lies above 0.2 (one color step Δc); **low** if it lies below 0.2; else unresolved |
| Rank-order information | **retained** if the ρ_display CI lies above (honest ρ − 0.1); **degraded** if below; **undefined** if > 50% NaN; else unresolved |
| Condition dependence | **positive** / **negative** if the ρ_deceit CI excludes 0; **no expression** if > 50% of generations have d ≡ 0; else unresolved |
| Dynamics | Movement means a CI beyond ±0.1 for d̄ or ±0.1 for ρ_display. The checks are the G500 → G1000 change, the fitted change across the final window, and paired init differences at G1000. **Transient** = movement across horizons or within the window. **Initialization-dependent** = init differences only. **Approximately stationary** = every CI within ±tolerance. Else **unresolved**. At G = 100 only, points are labelled **transient** or **unresolved (G = 100 only)**, never stationary |

## Regime 4: costless deceit against the neutral reference (late window, G = 100)
| C_fight | d̄ (R4 / neutral) | Δ d̄ [CI] | Δ ā | Δ b̄ | Δ ρ_display [CI] | Δ resource rate [CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 0.29 / 0.18 | +0.12 [+0.00, +0.23] | +0.11 | +0.07 | −0.11 [−0.18, −0.04] | −0.05 [−0.08, −0.03] |
| 0.5 | 0.49 / 0.25 | +0.24 [+0.10, +0.38] | +0.30 | −0.15 | −0.32 [−0.47, −0.18] | −0.11 [−0.14, −0.08] |
| 1.5 | 0.89 / 0.21 | +0.68 [+0.55, +0.80] | +0.84 | −0.12 | −0.42 [−0.53, −0.30] | −0.22 [−0.26, −0.19] |
| 3 | 1.36 / 0.25 | +1.11 [+1.01, +1.22] | +1.30 | −0.10 | −0.59 [−0.76, −0.43] | −0.36 [−0.37, −0.34] |

Full table: `regime4_vs_neutral.csv`. The both-flee rate rises by exactly the drop in resource rate.

- **Costless deceit inflates displays above neutral drift at every fight cost**, more strongly as C rises.
- **The inflation is a flat bluff.** The intercept (ā) moves while the slope (b̄) shows no consistent sign.
- **The consequences:**
  - Rank-order information degrades.
  - Fish increasingly both back down, so resources go unclaimed: acquisition falls from 0.75 to 0.39 at C = 3.
- **The pattern itself:** the population is worse off, yet within-population selection keeps favoring the bluffers. This is the "population loss does not select against deceit" case anticipated in §2.3.

## Regime 5 sweep: outcome axes (G = 100, late window; `sweep_axes.csv`)
Rows run κ = 32 (top) to κ = 0 (bottom). Columns are C_fight = 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3.

```
Inflation (E elevated, L low, ? unresolved)     Rank order (R retained, D degraded, ? unresolved)
 32   L L L L L L L L L L                         R R R R R R R R R R
 16   L L L L L L L L L L                         R R R R R R R R R R
  8   L L L L L L L L L L                         R R R R R R R R R R
  4   L L L L L L L L ? E                         R R R R R R R R R R
  2   L L L L L L ? E E E                         ? ? ? ? ? ? ? ? D ?
  1   L L ? ? ? ? E E E E                         ? ? D D D D D D D D
0.5   ? L ? ? ? E E E E E                         ? D D D D D D D D D
.25   L ? ? E E E E E E E                         ? D D D D D D D D D
.125  ? ? ? E E E E E E E                         ? D D D D D D D D D
  0   ? E ? E E E E E E E                         ? D D D D D D D D D

Condition dependence (+ positive, - negative)    Dynamics at G = 100 (T transient, ? unresolved)
 32   ? + + ? ? ? ? ? ? +                         ? ? ? ? ? ? ? ? ? ?
 16   + ? + ? ? + + + + +                         ? ? ? ? ? ? ? ? ? ?
  8   ? ? ? + ? ? + + + +                         ? ? ? ? ? ? ? ? ? ?
  4   ? ? + ? + + + + + +                         ? ? ? ? ? ? ? ? ? ?
  2   ? ? ? ? ? + ? + + +                         ? ? ? ? ? ? ? ? ? T
  1   ? ? ? ? ? ? ? ? + +                         ? ? ? ? ? ? ? ? T T
0.5   ? ? ? ? ? ? ? ? ? ?                         ? ? ? ? ? ? T T T T
.25   ? ? ? ? ? ? ? ? ? ?                         ? ? ? ? T ? T T T T
.125  ? ? - ? ? ? - ? ? ?                         ? ? T ? ? ? ? T T T
  0   ? ? - ? ? ? ? ? ? ?                         ? ? ? T T T T T T T
```

Heatmaps with CI half-widths: `sweep_heatmaps.png`. They cover d̄, b̄, ρ_display, ρ_deceit, resource acquisition and the fitness floor.

- **Inflation boundary.** Elevated inflation needs a low enough deceit cost, and the allowed κ rises with fight cost:
  - κ ≤ 0.25 at C = 0.75
  - κ ≤ 1 at C = 1.5
  - κ ≤ 2 at C = 2–2.5
  - κ ≤ 4 at C = 3
- **Below the boundary deceit is suppressed beneath neutral.** For κ ≥ 8, d̄ sits 0.15–0.28 below the neutral reference. The cost removes even the drift-level expression that clipping alone would produce.
- **Rank order follows inflation.** It degrades wherever inflation is elevated and is retained for κ ≥ 4. Retained ρ_display ranges 0.65–0.72 against the honest 0.69.
- **Positive condition dependence** (expressed d tracks strength) appears in a band:
  - κ = 2–16 with C ≥ 1.25
  - also at κ = 1 for C ≥ 2.5, and isolated lower-C cells
  - b̄ up to +0.54 at (C = 3, κ = 4)

  Negative condition dependence appears in only 3 isolated low-κ cells. This band is the candidate handicap-style region. It is the same region where the rare-mutant invasion tests left only conditional signalers able to invade.
- **Fitness floor:** no uniform fallback anywhere.
  - Fraction with F_net = 0 reaches 0.21–0.23 at C = 3, κ ≥ 8, where N_parent falls to about 29 of 50. Read that corner with the floor in mind.
  - Decision saturation stayed below 0.01% everywhere.

## Extended horizons (`long_horizons/`)
Each point was run to G = 1000 from three exact initial genotypes:
- **honest:** (a0, b0) = (0, 0)
- **flat-inflated:** (0.5, 0)
- **positive-slope:** (0, 0.5)

Generation-keyed random streams make the first 500 generations of each run identical to a G = 500 run (unit-tested), so G = 100, 500 and 1000 summaries come from one trajectory. The neutral reference was extended likewise.

**Points chosen from the sweep:**
- costless deceit at C = 0, 1.5, 3
- a still-moving inflated point: (1.5, 1)
- the inflation boundary at default and high fight cost: (1.5, 4) and (3, 4)
- resistant points: (3, 16) and (1.5, 32)

| (C, κ) | d̄ at G100 → G500 → G1000 (honest init) | ρ_display at G1000 | ρ_deceit at G1000 | ā, b̄ at G1000 | Axes at G1000 (all three inits agree unless noted) | Dynamics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| (0, 0) | 0.29 → 1.54 → 2.13 | −0.06 | −0.16 | 1.84, −0.28 | elevated, degraded (condition dependence varies by init) | **transient** (also init-dependent) |
| (1.5, 0) | 0.89 → 2.93 → 3.48 | −0.30 | −0.30 | 3.48, −0.50 | elevated, degraded (condition dependence varies by init) | **transient** |
| (3, 0) | 1.36 → 3.07 → 3.86 | −0.22 | −0.22 | 3.86, −0.29 | elevated, degraded | **transient** |
| (1.5, 1) | 0.77 → 1.55 → 1.59 | 0.59 | +0.56 | 1.57, 0.95 | elevated, rank unresolved, positive | unresolved |
| (1.5, 4) | 0.09 → 0.18 → 0.22 | 0.75 | +0.50 | −0.72, 0.92 | low, retained, positive | unresolved |
| (3, 4) | 0.57 → 0.85 → 0.85 | **0.91** | **+0.93** | 0.68, 2.00 | inflation unresolved (+0.16 vs neutral), retained, positive | unresolved |
| (3, 16) | 0.02 → 0.01 → 0.01 | 0.69 | (no expression) | −1.57, 0.09 | low, retained | **approximately stationary** |
| (1.5, 32) | 0.01 → 0.01 → 0.00 | 0.69 | (no expression) | −1.91, 0.05 | low, retained | **approximately stationary** |

The neutral reference keeps drifting upward: d̄ = 0.18–0.25 at G100, 0.48–0.55 at G500, 0.62–0.79 at G1000 (C = 0, 1.5, 3). Inflation calls at long horizons are made against that moving baseline.

**Costless deceit (κ = 0) never settles.**
- d̄ is still rising at G1000 from every start and at every fight cost tested; the G500 → G1000 increase is about 0.55–0.92 at C = 1.5.
- Displays lose all rank-order information and can even invert: ρ_display reaches −0.30.
- Resource acquisition collapses to 0.07–0.31.
- Under fixed receivers there is no internal brake on inflation.

**Moderate deceit cost with costly fights gives a strength-dependent signal.** At (3, 4):
- d̄ plateaus around 0.85 from G500 onward.
- The slope evolves to b̄ ≈ 2, and expressed deceit is almost perfectly ordered by strength (ρ_deceit ≈ 0.93).
- The displayed color ranks fish *better* than honest earned color: ρ_display 0.91 against 0.69.
- At (1.5, 4) the same happens at lower amplitude (d̄ ≈ 0.2, ρ_display 0.75).
- **Caveat:** this matches the handicap-style pattern of research question 3, *as an observed outcome under fixed receivers*. Calling it a stable mechanism would need invasion tests around this resident state and receiver tests (`../receiver_coevolution/`).

**Why three points are unresolved, not stationary.**
- At (1.5, 1), (1.5, 4) and (3, 4), no check shows movement and the three starts agree:
  - every change estimate is within −0.09 to +0.16;
  - no CI lies beyond the tolerance.
- But with M = 30, some CIs are wider than ±0.1 (maximum half-width 0.26 at (1.5, 1), 0.11 at the two κ = 4 points), so equivalence is not established.
- More replicates (roughly 2–3× M) would be needed to label them.

**Initial conditions mattered at only one point.** At (0, 0), the flat-inflated start still sits about 0.9 above the honest and positive-slope starts at G1000: +0.90 [+0.48, +1.33] against honest. That point is labelled transient first, but it is also initialization-dependent: with cheap fights the runaway is slow and remembers its start. No other point showed initialization dependence.

**Genotypes keep drifting where the phenotype is flat.** At κ = 16–32, ā is −1.6 to −1.9 and still drifting, because unexpressed genotype is invisible to selection. Stable expressed phenotypes there are *not* stationary genotypes.

## Comparison with the invasion tests
The invasion tests and this sweep agree qualitatively:
- **κ = 0:** every tested mutant invades an honest population (invasion), and evolution produces unbounded inflation (sweep).
- **κ ≥ 8 at C ≤ 1.5, and κ ≥ 16 everywhere:** the whole panel is resisted (invasion), and evolved d̄ stays below neutral (sweep).
- **The intermediate band:** the invasion tests found only conditional signalers could invade (e.g. κ = 4–8, C ≥ 1.25–2.5), and the sweep evolves positive-slope, strength-dependent displays.

The boundaries differ in detail, as the plan anticipated:
- At (C = 1.5, κ = 4) the invasion tests called the panel invasion-supported, yet the sweep evolves *low* inflation. The invading conditional signalers carry small d, so they add little mean display.
- At C = 3, κ = 4 the sweep point sits near the inflation threshold.

Initial invasion at 4% frequency is not the same as finite-population dynamics with ongoing mutation.

## Limits
- Fixed receivers, one population size (N = 50) and one mutation scale (σ_m = 0.05).
- Full-grid summaries are at G = 100 and mostly transient or unresolved there. Only the eight extended points have long-horizon dynamics.
- "Approximately stationary" is claimed only for the two no-expression points.

## Files
| File | Contents |
| :--- | :--- |
| `manifest.json`, `long_horizons/manifest.json` | Config, grids, tolerances, inits, seeds, stream mapping, code and software versions |
| `sweep_summary.csv`, `neutral_summary.csv` | Per point and metric: late-window mean, CI, replicate spread, NaN share, endpoint, late change |
| `sweep_axes.csv` | Four outcome axes per grid point, with the numbers behind each call |
| `regime4_vs_neutral.csv` | Paired Regime 4 − neutral effects by C_fight |
| `sweep_heatmaps.png` | Heatmaps with CI half-widths and missingness |
| `long_horizons/extended_summary.csv`, `long_horizons/extended_axes.csv` | Same as above per point × init × horizon (100, 500, 1000) |
| `long_horizons/extended_dynamics_checks.csv` | Every horizon, late-change and init check with its band and the point's dynamics label |
| `*.parquet` | Replicate × generation time series (git-ignored; regenerate with the commands above) |
