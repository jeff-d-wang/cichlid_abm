# Receiver Co-evolution: does honest signaling survive when receivers' color sensitivity evolves?

Phase 3: heritable receiver color sensitivity co-evolving with deceit.

Regenerate with `python3 experiments.py receiver_coevolution` (seed 20261211; about 12 min on 8 cores).

## Decision before implementation: what evolves
The receiver rule is unchanged from the documented baseline:

P(fight) = σ(β0 + **β1,i (c_i − c̃_j)** + β2 (R_ii − R_ij))

β1,i multiplies the *whole* color difference, own true color minus opponent display. Lowering it removes reliance on **both** cues. We therefore call it **color-difference sensitivity**, not opponent-specific trust: a fall in β1 is not pure skepticism about opponents' displays.

A model where receivers discount only the opponent's display would need a separate own-history coefficient, P = σ(β0 + β_own c_i − β_trust c̃_j + …). That is a different research question and was **not** implemented. Every result below is about color-difference sensitivity. (The archived bluffer/skeptic model used the same structure: its "trust" also scaled display − own color.)

**Heritability.** β1,i = max(0, θ_i):
- θ starts at β1 = 1 for every fish.
- Mutation: θ ← θ_parent + N(0, σ_β²) with σ_β = 0.05, the same scale as (a, b). The genotype is never clipped.
- θ mutation draws come after the (a, b) draws in the reproduction stream and are taken whatever σ_β is. A fixed-receiver run (σ_β = 0) therefore shares every random input with its evolving-receiver partner. With σ_β = 0 the model is exactly Phases 1–2. A pre-commit comparison gave identical trajectories to the eavesdropping-era code, and a unit test checks that θ stays at β1 and that both arms share the (a, b) mutation draws.

## Design
| Element | Setting |
| :--- | :--- |
| Points (C_fight, κ) | (1.5, 0) and (3, 0): costless deceit; (1.5, 1): elevated deceit, rank unresolved; (3, 4): the deceit-sweep handicap-style point that needed receiver tests |
| Arms | Evolving receivers (σ_β = 0.05) vs fixed receivers (σ_β = 0); paired by replicate |
| Controls | Honest senders (σ_m = 0, a = b = 0) with evolving receivers at C = 1.5 and 3; neutral deceit reference (β1 = 0, κ = 0) per C |
| Replicates | M = 30 |
| Run length | G = 1000; late windows (final 20%) at G = 100, 500, 1000 |
| Starting genotypes | Deceit-sweep inits: honest (0, 0), flat-inflated (0.5, 0), positive-slope (0, 0.5); θ0 = 1 in all |

**New per-generation metrics:**
- mean, s.d. and 5/50/95% quantiles of β1;
- share of fish with β1 = 0;
- mean θ and its s.d.;
- expressed cost κd/s;
- selection differentials Σ w_i x_i − x̄ for θ, a and b. This is the change in a genotype mean that selection alone would produce in one generation, an estimate of residual selection that does not depend on any threshold for mean trust.

**Tolerances, fixed from a 300-generation pilot (8 replicates, 6 configs) before the main run.**
- Replicate s.d. of late mean β1 was about 0.5 in the pilot, so with M = 30 a ±0.1 tolerance could not be resolved. β1 therefore uses ±0.25 (a quarter of its starting value). The deceit-sweep tolerances are unchanged for d̄ and ρ_display.

| Name | Value | Use |
| :--- | :--- | :--- |
| `sensitivity` | 0.25 | late mean β1 CI above 1.25 = **increased**, below 0.75 = **reduced**, inside [0.75, 1.25] = **near start** |
| `lost` | 0.25 | late mean β1 CI entirely below 0.25 = **lost** |
| `change_beta` | 0.25 | movement in β1 across horizons, inits or the late window |
| `amp` | 0.5 | oscillation screen: minimum swing |

**Outcome categories** (`outcomes.csv`; from the plan, applied at G = 1000):
1. **Recurrent oscillation** if the oscillation screen passes (below).
2. **Loss of color sensitivity** if sensitivity is *lost* from all three inits and no β1 check moves.
3. **Persistent informative signaling** if rank order is *retained* and sensitivity is *near start* or *increased* from all inits, and the dynamics label is not transient.
4. Otherwise **transient** or **unresolved**.

Rank order is judged against the honest-sender control at the same C (evolving receivers, no deceit), the model's own honest baseline.

**Oscillation screen.** It is applied to 25-generation means of each run's β̄1 and d̄. A zigzag filter counts alternating swings of at least 0.5. A point is called oscillating only if both conditions hold, for *both* β̄1 and d̄ and from every init:
- at least half the runs show 2 or more full cycles (4 swings);
- peak-to-peak periods are consistent across runs (interquartile range ≤ 0.5 × median).

The same screen is applied to the fixed-receiver arm and to the neutral reference to show its background rate.

## Results at a glance (G = 1000, honest start)
| (C, κ) | β̄1 (share at 0) | d̄ evolving / fixed | ρ_display evolving / fixed | Resource rate evolving / fixed | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| (1.5, 0) | 0.02 (91%) | 2.64 / 3.55 | 0.38 / 0.13 | 0.74 / 0.08 | **loss of color sensitivity** |
| (3, 0) | 0.45 (41%) | 4.69 / 3.85 | 0.00 / −0.02 | 0.50 / 0.06 | **transient**: sensitivity reduced, deceit still rising |
| (1.5, 1) | 0.49 (43%) | 0.67 / 1.54 | 0.72 / 0.51 | 0.69 / 0.37 | **transient**: sensitivity reduced, deceit pulled back |
| (3, 4) | 2.25 (0%) | 0.69 / 0.85 | 0.81 / 0.90 | 0.48 / 0.58 | **persistent informative signaling** (dynamics unresolved) |
| Honest senders, C = 1.5 | 4.37 (0%) | 0 | 0.63 | 0.84 | sensitivity still rising |
| Honest senders, C = 3 | 5.47 (0%) | 0 | 0.62 | 0.85 | sensitivity still rising |

All three inits agree on the sensitivity call at every point (`axes.csv`). Effects below are paired (evolving − fixed) late-window differences with 95% CIs (`arm_effects.csv`).

## Findings
**1. With honest senders, color sensitivity keeps rising.**
- β̄1 climbs from 1 to 4.4 (C = 1.5) and 5.5 (C = 3) by G = 1000 and is still rising.
- The selection differential on θ is positive at every horizon: +0.0032 [+0.0024, +0.0040] per generation at G = 1000, C = 1.5. That matches the observed rise of about +0.003 per generation between G = 500 and 1000, so the climb is selection, not drift.
- Resource acquisition and mean fitness rise with it.
- Earned color becomes slightly *less* informative as receivers lean on it: ρ_true 0.68 → 0.63. Decisions also start to saturate: 4–7% of decisions fall outside [0.01, 0.99].
- This is the reference for the other points. Any fall in β1 below happens *against* a standing upward pressure from honest color.

**2. Costless deceit at the default fight cost destroys color sensitivity: (1.5, 0).**
- Deceit inflates first. β1 then falls: selection on θ is downward at G = 100 (−0.007 [−0.009, −0.004] per generation).
- By G = 500, β1 is lost from every start: β̄1 0.02–0.07, 77–91% of fish at exactly 0, 95th percentile 0.08 at G = 1000. No small sensitive minority hides behind the mean.
- Once receivers ignore color, fights come back: resource rate 0.74 vs 0.08 with fixed receivers (+0.66 [+0.64, +0.68]). Both-flee standoffs collapse.
- Deceit now has no behavioral effect and no cost, so it drifts. d̄ is lower than with fixed receivers (−0.91 [−1.51, −0.30]) but still rising (G500 → G1000: +0.62 [+0.22, +1.03]). The label is "loss of color sensitivity" because every β1 check is stable; the d̄ drift is the expected neutral wandering, read with Risk 8 of the plan.
- Mean F_net is slightly *lower* (−0.47) because more fights are paid for, and selection is stronger (N_parent −4.8).

**3. At high fight cost, sensitivity is reduced but not lost, and deceit keeps escalating: (3, 0).**
- β̄1 settles near 0.4 from all inits, every β1 check within tolerance. But this mean hides a split population: 41% of fish at β1 = 0 and the rest spread to about 1.2 at the 95th percentile (`distributions.png`).
- When fights cost 3R, some reliance on color still pays: color-driven retreats avoid costly losses.
- The remaining responders keep deceit profitable. d̄ ends *higher* than with fixed receivers (+0.84 [+0.43, +1.25]) and is still rising from every start.
- Displays carry no rank information (ρ_display ≈ 0, degraded).

**4. Moderately costly deceit (κ = 1) is pushed back by receiver adjustment: (1.5, 1).**
- β1 falls to about 0.3–0.5, with 43–50% of fish at 0; sensitivity is reduced from all inits.
- Deceit then pays less than it costs. d̄ falls back from its peak of about 1 near G = 200 to 0.67, against 1.54 with fixed receivers (−0.87 [−1.08, −0.66]). Expressed cost drops by 0.96.
- Inflation against the neutral reference becomes low or unresolved (−0.13 to −0.15).
- Rank order is retained from all inits (ρ_display 0.72–0.81). Resource rate roughly doubles.
- The point is still moving: d̄ is creeping back up in the late window (+0.37 [+0.17, +0.57], honest start), and β1 partly recovers from G500 to G1000 (+0.25 [+0.04, +0.47]). That is the first half of a possible cycle, but it does not repeat within G = 1000 (below).

**5. The handicap-style point survives receiver evolution and receivers become *more* sensitive: (3, 4).**
- β̄1 rises to 2.2 from all inits; at most 0.1% of fish are at 0.
- Deceit stays low and strength-dependent: d̄ 0.69, ρ_deceit 0.80, condition dependence positive.
- Displays stay informative: ρ_display 0.81, retained, well above the honest-sender baseline of 0.62.
- Compared with fixed receivers, the slope is shallower (b̄ −1.12 [−1.43, −0.81]) and displays are slightly less ordered (ρ_display −0.10 [−0.14, −0.05]). Receivers fight less and stand off more (resource rate −0.10). But fewer fish hit the fitness floor (−0.04), and mean F_net rises by +1.54 [+1.26, +1.82].
- Label: **persistent informative signaling**. **Caveat:** the dynamics are unresolved, not stationary. β1 may still be rising (G500 → G1000 +0.37 [+0.08, +0.65], CI wider than the ±0.25 tolerance).
- High sensitivity with low, honest deceit is a *descriptive* outcome. An evolutionary-stability claim would also need rare receiver mutants and joint sender/receiver mutants around this state, which were not run.

**6. No recurrent oscillation anywhere (`oscillation_screen.csv`).**
- No point passes the screen from any init.
- The closest cases are not co-evolutionary cycles:
  - At (1.5, 1), d̄ shows 2 or more cycles in 37–50% of runs, but so does the *fixed-receiver* arm (33–43%). The background wandering of d̄ is the same whether receivers evolve or not.
  - At (3, 4), β̄1 repeats in 47–63% of runs, but d̄ does not move with it (0–3%), and period dispersion reaches 0.86.
  - The neutral reference gives repeated d̄ swings in 13–17% of runs, the screen's background rate.
- The replicate trajectories (`replicate_trajectories.png`) show single excursions and drift, not repeated in-phase cycles.

## Comparison with the archived bluffer/skeptic model (qualitative)
The archive used on/off bluffer and skeptic alleles with replicator-style dynamics:
- Its replicator analysis found an interior rest point with complex eigenvalues of small negative real part, a slowly damped spiral.
- Its four stochastic runs (n = 60, 400 generations) saw skeptics near fixation and bluffer frequency swinging between 0% and 100%.

The current model agrees in kind, not in numbers:
- When deceit is costless, receivers abandon color (≈ skeptic fixation).
- Deceit then wanders without constraint (≈ free bluffer swings), because it no longer affects behavior.
- Neither shows persistent repeated cycles in long individual runs here.

Mechanics, trait types and population size differ, so frequencies are not comparable.

## Limits
- Color-difference sensitivity only. Opponent-specific trust, with separate own-color and display weights, may behave differently and was not tested.
- Four (C, κ) points, N = 50, M = 30, σ_β = 0.05, one β0 and β2.
- No receiver or joint-mutant invasion tests, so there is no stability claim at (3, 4).
- β1 is unbounded and still rising with honest senders and possibly at (3, 4). Decision saturation (up to 13% at (3, 0) and 7% in the C = 3 honest-sender control) limits how far further increases matter.
- The oscillation screen is a prespecified heuristic. A cycle with a period much longer than about 300 generations, or one smaller than 0.5 in amplitude, would not be detected in G = 1000.

## Files
| File | Contents |
| :--- | :--- |
| `manifest.json` | Config, points, inits, σ_β, tolerances, receiver-rule note, pairing, seeds, stream mapping, code and software versions |
| `outcomes.csv` | Per point: dynamics label, oscillation call, per-init sensitivity and rank calls, outcome category |
| `axes.csv` | Evolving receivers: deceit-sweep axes plus sensitivity band, β̄1 CI, share at 0 and selection on θ, per point × init × horizon |
| `arm_effects.csv` | Paired (evolving − fixed) effects per point × init × horizon × metric |
| `summary.csv` | Late-window summaries per arm × point × init × horizon (100, 500, 1000) |
| `dynamics_checks.csv` | Horizon, late-change and init checks for d̄, ρ_display and β̄1 |
| `oscillation_screen.csv` | Swings, share of runs with 2 or more cycles, and period spread per arm × point × init × metric; includes fixed-arm and neutral background |
| `trajectories.png` | β̄1, d̄, ρ_display and resource rate against generation, evolving vs fixed (95% CI bands) |
| `replicate_trajectories.png` | Every replicate's β̄1 and d̄, for checking oscillation within runs |
| `distributions.png` | Final-population β1, a, b and d, evolving vs fixed |
| `*.parquet` | Replicate × generation time series and final-population individuals (git-ignored) |
