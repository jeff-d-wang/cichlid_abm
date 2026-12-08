# Reserve Dependence: does deciding by your own reserves change deceit evolution?

Fight decisions that depend on how much fitness a fish has left, swept over the weight β3.

Regenerate with `python3 experiments.py reserve_dependence` (seed 20261212; about 22 min on 8 cores).

**What changes.** Each fish adds one term to its fight logit:

z += β3 · (F_i − F0) / F0

Here F_i is the fish's fitness so far this generation: F0 at the start, plus resources won, minus fight costs paid. With β3 > 0 a fish drained by fights backs down more, and a fish that has gained reserves fights more. Most fish end a generation above F0, so the term works as a winner effect as well as a caution effect. β3 = 0 is the base model. Fish do not die within a generation here; death is checked separately in `../within_generation_death/`.

**Earlier "health" in `archive/`.** The archived notebook gave each fish `health = 1`, charged `fight_cost` per fight, and weighted reproduction by `health + resource`, floored at 1e-9. That is the same accounting as F here, with its floor at 0. Health there never affected decisions or killed a fish, so this term is new behavior, not a port.

Everything else is as in the deceit sweep (`../deceit_sweep/`).

**Design:**

| Element | Setting |
| :--- | :--- |
| Reserve weight | β3 ∈ {0, 1, 2, 4} |
| Scale | A fish that has lost three fights at C_fight = 1.5 sits at (F − F0)/F0 = −0.45, so β3 = 1–4 moves its logit by 0.45–1.8, comparable to the color and rank terms |
| Mutation | σ_m = 0.05; receivers fixed (β1 = 1) |
| Replicates | M = 30 |
| Run length | G = 1000; late windows at G = 100, 500, 1000 |
| Starting genotypes | honest (0, 0), flat-inflated (0.5, 0), positive-slope (0, 0.5) |
| References | Neutral drift and the honest baseline are re-run at each β3 |

The deceit-sweep tolerances and dynamics checks apply unchanged.

**Pairing.** Decisions use pre-drawn uniforms, so replicate *r* sees the same strengths, pairings and random draws at every β3. The main estimate is the paired per-replicate difference (value at β3) − (value at β3 = 0).

**Points (the receiver co-evolution points):**

| (C_fight, κ) | Why |
| :--- | :--- |
| (1.5, 0) | Costless deceit at the default fight cost |
| (3, 0) | Costless deceit at high fight cost, where fights drain reserves fastest |
| (1.5, 1) | Elevated deceit, rank order unresolved |
| (3, 4) | The deceit-sweep handicap-style point |

## Behavioral effect in honest populations (Regime 2, G = 100)
Reserve dependence has a small, precisely estimated effect:

| β3 | Δ fight rate | Δ wrong-flee rate | Δ both-flee rate | Δ resource rate | Δ F̄_net | Δ N_parent |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | +0.004 | −0.010 | −0.008 | +0.008 | −0.05 | +0.06 |
| 2 | +0.007 | −0.016 | −0.010 | +0.010 | −0.12 | +0.13 |
| 4 | +0.009 [+0.007, +0.010] | −0.020 [−0.023, −0.018] | −0.009 [−0.010, −0.007] | +0.009 [+0.007, +0.010] | −0.17 [−0.21, −0.14] | +0.38 [+0.30, +0.47] |

- Baselines at β3 = 0: fight rate 0.219, wrong-flee 0.357, F̄_net 11.14, N_parent 44.0.
- Fewer mistaken retreats. Reserves track past wins, and past wins track strength, so a fish's own reserves are an extra cue to its own strength.
- Slightly more fights, so mean F̄_net is lower, but fitness is spread more evenly (N_parent up).

## Results at a glance (G = 1000, honest start)
| (C, κ) | d̄ at β3 = 0 → 4 | Paired Δd̄ at β3 = 4 | ρ_display at β3 = 0 → 4 | Fraction at fitness floor, β3 = 0 → 4 | Dynamics (all β3) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| (1.5, 0) | 3.68 → 4.18 | +0.50 [+0.10, +0.89] | −0.09 → 0.01 (degraded) | 0 → 0 | transient |
| (3, 0) | 3.77 → 4.03 | +0.27 [−0.11, +0.64] | 0.06 → −0.02 (degraded) | 0 → 0 | transient |
| (1.5, 1) | 1.64 → 2.23 | **+0.60 [+0.49, +0.71]** | 0.71 → 0.64 (retained → unresolved) | 0 → 0.001 | transient / unresolved |
| (3, 4) | 0.82 → 0.78 | −0.04 [−0.16, +0.08] | 0.90 → 0.87 (retained) | **0.067 → 0.005** | unresolved |

Across all 36 paired comparisons per metric at G = 1000 (4 points × 3 β3 > 0 × 3 inits), d̄ increased in 15, decreased in 1 and showed no detected change in 20 (`beta3_effects.csv`).

## Findings
**1. Moderately costly deceit rises with reserve dependence: (1.5, 1).**
- d̄ climbs steadily with β3 (honest start): +0.14 [+0.01, +0.27] at β3 = 1, +0.29 [+0.20, +0.38] at 2, +0.60 [+0.49, +0.71] at 4.
- All three inits agree at β3 = 4 (+0.60 to +0.75).
- From the honest start, rank order moves from *retained* at β3 = 0 to *unresolved* at β3 ≥ 1. Selection concentrates (N_parent −2.0 to −2.5) and F̄_net falls (−0.2 to −0.6).
- This is the clearest effect in the experiment. Why it happens is not tested here.

**2. Costless deceit is mostly unchanged: (1.5, 0) and (3, 0).**
- Deceit is still inflating at every β3 (transient), as in the deceit sweep.
- At (1.5, 0) only β3 = 4 raises d̄ (+0.50 honest, +0.67 positive-slope; flat-inflated null).
- At (3, 0) the one significant call (β3 = 2, honest, +0.49 [+0.01, +0.96]) is not repeated at β3 = 4 or in other inits; read it as noise against a moving target.

**3. The handicap-style point survives, and depleted fish stop hitting the floor: (3, 4).**
- d̄ is unchanged (−0.04 [−0.16, +0.08]); displays stay informative (ρ_display 0.87–0.90, retained) and deceit stays strength-dependent (ρ_deceit 0.85–0.94, positive).
- The deceit slope steepens in two inits (b̄ +0.76 honest, +1.24 positive-slope).
- Reserve dependence does what was expected where fights are costly: fish at the fitness floor fall from 6.7% to 0.5% (−0.06 in every init). Mean F_net rises by +0.6 to +0.9, N_parent by +1.2 to +1.6, and resource acquisition by +0.06.
- Fewer bluffs pay off (bluff win rate −0.07 to −0.08) and wrong flees fall in two inits.

## Interpretation
- **Rationing fights by reserves helps most where fights are expensive.** At (3, 4) it keeps weak, depleted fish out of fights they would lose, so fewer end with zero fitness, without changing how much deceit evolves or how honest displays are.
- **It is not a general brake on deceit.** At the moderately costly point (1.5, 1) it raises deceit, and at costless points it leaves inflation running.
- **The term is two-sided.** Because fish gain reserves from resources, β3 > 0 also makes successful fish bolder. The (1.5, 1) increase could come from either side; separating them would need a term that only penalizes depletion, e.g. β3 · min(0, F_i − F0)/F0.

## Limits
- Four (C, κ) points, N = 50, fixed receivers, M = 30.
- Reserves are fitness so far this generation; there is no separate health pool, no recovery, and no death within a generation.
- Reserves are relative to F0, not to the population; a population-relative term would remove the shared upward drift in F across a generation.
- Neutral references are re-run at each β3 and are noisy at G = 1000, as in the eavesdropping ablation.

## Files
| File | Contents |
| :--- | :--- |
| `manifest.json` | Config, points, β3 values, inits, tolerances, reserve term, pairing note, seeds, stream mapping, code and software versions |
| `beta3_effects.csv` | Paired (β3 − 0) effects per point × init × horizon × metric, with CI and call |
| `summary.csv` | Late-window summaries per point × β3 × init × horizon (100, 500, 1000) |
| `axes.csv` | Outcome axes per point × β3 × init × horizon, against the β3-matched neutral reference and honest baseline |
| `dynamics_checks.csv` | Horizon, late-change and init checks with dynamics label per point × β3 |
| `beta3_response.png` | Late-window means against β3 at G = 1000 (honest start), 95% CI bars |
| `*.parquet` | Replicate × generation time series (git-ignored) |
