# Within-Generation Death: do the high-fight-cost results survive if depleted fish die?

A targeted robustness check of the fitness floor at high fight cost: long runs and the rare-mutant invasion panel, with and without death.

Regenerate with `python3 experiments.py within_generation_death` (seeds 20261213 for long runs, 20261208 for the invasion panel; about 15 min on 8 cores).

**What changes.** With `death = True`, a fish whose running fitness F reaches 0 during a generation sits out the rest of it: every later encounter involving it is skipped. It cannot recover, and its end-of-generation F_net is 0.

**Why only high fight cost.** Under the fitness floor, a fish that ends a generation at F_net = 0 already leaves no offspring. Death changes only two things: fish that dip to F ≤ 0 and then recover (they now die), and the encounters a depleted fish still has (they no longer happen). A probe of the base model before this run, over the last 100 of 300 generations from honesty, found:

| Point | Fish dipping to F ≤ 0 | Recoverers (fate would change) | Encounters involving a fish at F ≤ 0 |
| :--- | :--- | :--- | :--- |
| Any point at C_fight = 1.5 | ≤ 0.1% | ≤ 0.03% | ≤ 0.05% |
| Honest senders, C_fight = 3 | 28% | 5.0% | 16% |
| (3, 4) | 4.8% | 0.45% | 2.5% |
| (3, 16) | 28% | 4.8% | 15% |

At C_fight = 3 fights always cost: the winner gains R − C = −2. So death can only matter at high fight cost, and the check is confined there.

**Design:**

| Element | Setting |
| :--- | :--- |
| Death rule | F_i ≤ 0 at any point in a generation: encounters involving i are skipped for the rest of it |
| Pairing | Skipped, not redrawn, so replicate *r* shares every random draw with and without death; effects are paired (death − no death) |
| Long-run points | (3, 0) costless deceit; (3, 4) handicap-style point; (3, 16) resistant point |
| Long runs | G = 1000, late windows at 100, 500, 1000; M = 30; inits honest, flat-inflated, positive-slope; σ_m = 0.05; fixed receivers |
| References | Neutral drift re-run with and without death; honest baseline at C_fight = 3 (with death, behavior depends on C_fight) |
| Invasion panel | C_fight ∈ {2.5, 3}, all 10 κ values, the 9-mutant panel plus control, n_mut = 2, M = 1000 per cell in both arms |

The deceit-sweep tolerances and dynamics checks apply unchanged. The no-death invasion arm uses the invasion experiment's seed, so its first 200 replicates are the original ones. Its classes agree with `../invasion/invasion_summary_refined.csv` in 199 of 200 cells. The exception is (3, 4) `weak_1`, which was resistant at the original 200 replicates and is unresolved at 1000.

## Invasion panel (`invasion_death_effects.csv`)
- **No substantive class changes.** 1 of 180 mutant cells changes class: (3, 4) `weak_1`, unresolved → resistant. That cell was already called resistant in the original 200-replicate run, so the flip reflects the extra replicates, not death. Panel-level calls (`invasion_panel_classification.csv`) are unchanged at every grid point.
- **Death makes deceit slightly less profitable, never more.** Of 180 paired changes in the matched effect (mutant minus control s_mut), 48 are decreases, 0 increases and 132 show no detected change.
- **The decreases sit at C_fight = 3 and in flat or weak-fish bluffers.** At C = 3, κ ≤ 2, flat bluffers lose 3–4% of their advantage: `flat_1` drops by −0.035 [−0.054, −0.016] from about 1.0. At κ = 4 they lose 10–15%. Conditional signalers are not detectably affected anywhere. At C = 2.5 only 9 of 90 cells change, all flat bluffers at κ ≥ 2.
- **The invasion finding that costlier fights make bluffing more profitable holds.** Under death, `flat_1` at κ = 0 has matched effect 0.72 at C = 2.5 and 0.99 at C = 3.

## Long runs (G = 1000)
| (C, κ) | d̄ no death / death (honest start) | Paired Δd̄, three inits | ρ_display no death / death | Encounters skipped | Dynamics (both arms) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| (3, 0) | 4.12 / 4.13 | all CIs include 0 | −0.04 / −0.16 (both degraded) | 0% | transient |
| (3, 4) | 0.81 / 0.84 | all CIs include 0 | 0.90 / 0.91 (both retained) | 3.6% | unresolved |
| (3, 16) | 0.010 / 0.006 | all CIs include 0 | 0.69 / 0.66 | 17% | approximately stationary |

- **Deceit evolution is unchanged.** d̄ shows no detected change at any point from any init (9 of 9 comparisons). Inflation, rank-order and condition-dependence calls are identical in every cell of `axes.csv`, and so are the dynamics labels.
- **The handicap-style point survives death.** At (3, 4): d̄ 0.84, slope b̄ 2.15, ρ_display 0.91, ρ_deceit 0.93, retained and positive from all inits.
- **Costless deceit at C = 3 inflates exactly as before.** Fights have almost stopped by G = 1000 (fight rate 0.001), so no fish is depleted and death is inert late. Early on (generations 0–50, honest start) it skips 8% of encounters but leaves d̄ unchanged.
- **The one consistent long-run effect is small and at the resistant point.** At (3, 16), ρ_display falls by 0.02–0.03 in every init, from 0.69 to 0.66. Dead fish stop earning color, so earned color carries slightly less rank information. The honest baseline at C = 3 shows the same thing: ρ_true −0.023 [−0.026, −0.021] with 17% of encounters skipped.

**Behavior in honest populations at C = 3 (G = 100):** death skips 17% of encounters, raises the fight rate by +0.011 and wrong flees by +0.020, and lowers mean F_net by −0.06. Resource acquisition and N_parent show no detected change.

## Interpretation
- **The study's conclusions do not depend on how depletion is modelled.** Death changes behavior substantially at high fight cost (up to 1 in 6 encounters removed), but no invasion class, outcome axis or dynamics label.
- **Where it acts, death penalizes bluffers slightly.** A bluffer that is challenged anyway and loses risks dying, not just paying C_fight. The effect is a few percent of the bluffing advantage, too small to change any call.
- **Keep the fitness floor as the default.** It gives the same answers with fewer assumptions, and death stays available as a switch (`SimConfig(death=True)`).

## Limits
- Only C_fight ≥ 2.5. The probe shows death is nearly inert at C = 1.5, but it was not rerun there.
- The death threshold is F = 0 with F0 = 10. A higher threshold, or a smaller F0, would make death bite more often.
- Encounters with dead fish are lost rather than redrawn among survivors. A redraw variant would keep each survivor's encounter count up but break the pairing with the no-death arm.
- No receiver evolution or reserve dependence in combination with death.

## Files
| File | Contents |
| :--- | :--- |
| `manifest.json` | Config, points, inits, tolerances, death rule, pairing, honest-baseline and invasion-panel settings, seeds, code and software versions |
| `death_effects.csv` | Paired (death − no death) long-run effects per point × init × horizon × metric, with CI and call |
| `summary.csv` | Late-window summaries per point × death × init × horizon (100, 500, 1000), including `frac_depleted` and `skipped_rate` |
| `axes.csv` | Outcome axes per point × death × init × horizon, against arm-matched neutral and honest references |
| `dynamics_checks.csv` | Horizon, late-change and init checks with dynamics label per point × death |
| `death_response.png` | Late-window means with and without death at G = 1000 (honest start), 95% CI bars |
| `invasion_summary.csv` | Invasion summary per C × κ × death × mutant (M = 1000) |
| `invasion_panel_classification.csv` | Panel-level class per C × κ × death |
| `invasion_death_effects.csv` | Paired change in each mutant's matched effect, class with and without death, depleted share |
| `invasion_replicates.csv`, `*.parquet` | Replicate-level data (git-ignored) |
