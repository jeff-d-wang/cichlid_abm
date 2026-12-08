# Baseline Calibration: does honest signaling help, and is the pilot calibrated?

Regenerate with `python3 experiments.py baseline_calibration` (seed 20261207, M = 10 replicates, N = 50, G = 100, T = 500; about 85 s on 8 cores).
Regimes 1 and 2 are monomorphic with zero mutation, so each of the 1000 run-generations per configuration is an independent single generation.

Interval conventions (also in `analysis.py`):
- **[p05, p95]**: empirical 5th–95th percentile across the 1000 run-generations, which shows how variable one run is.
- **CI**: 95% t-interval across the 10 replicate means, which measures uncertainty in a mean or a paired effect.

Regime 1 and Regime 2 replicate *r* share strengths, pairings and random draws, so effects are paired.

## Files
| File | Contents |
| :--- | :--- |
| `baseline.csv` | Regime 1, Regime 2, neutral drift (all generations and final 20%), calibration configs: every metric with median, [p05, p95], mean, CI, NaN count |
| `paired_effects.csv` | Regime 2 − Regime 1 paired effects with CI at every sensitivity point |
| `sensitivity.csv` | Per-regime summaries at every sensitivity point, with encounters per fish and per pair |
| `neutral_drift_trajectory.csv` | Per-generation mean and [p05, p95] across replicates of d̄, Var(d), ā, Std(a), b̄, Std(b) |
| `runs/<config>/` | `manifest.json` (config, seed, stream mapping, code and software versions) and `timeseries.csv` (replicate × generation, every §2.5 metric) |

## Hypotheses (C_fight = 1.5, defaults)
| | Regime 1 (no signaling) | Regime 2 (honest) | Paired effect, CI | Provisional pilot |
| :--- | :--- | :--- | :--- | :--- |
| Fight rate | 0.245 | 0.219 | −0.026 [−0.027, −0.025] | 0.25 vs 0.22 |
| F̄_net | 10.14 | 11.17 | +1.02 [+1.00, +1.05] | 10.0 vs 11.1 |
| Both-flee rate | 0.252 | 0.227 | −0.025 [−0.026, −0.024] | — |
| Wrong-flee rate | 0.434 | 0.357 | −0.078 [−0.079, −0.076] | ≈ 0.36 (Regime 2) |
| ρ_true, median [p05, p95] | 0.71 [0.58, 0.80] | 0.69 [0.57, 0.79] | −0.013 [−0.016, −0.010] | 0.67 [0.56, 0.76] |

- **Supported:** Regime 2 lowers the fight rate, raises F̄_net, and has median ρ_true above 0.5. All three match the provisional pilot.
- **Small difference to note:** Regime 1's F̄_net is 10.14, not the pilot's 10.0.
- **Not a hypothesis, but worth knowing:** ρ_true is slightly *lower* under honest signaling (Std(c) 0.54 vs 0.62). Color-guided avoidance means fewer fights, so less color is earned. Reading color does not make earned color more honest.

## Provisional calibration table (§2.1), Regime 2
| Setting | ρ_true mean [p05, p95] here | Provisional pilot |
| :--- | :--- | :--- |
| γ = 1, Δc = 0.5 | 0.39 [0.19, 0.59] | 0.40 [0.23, 0.57] |
| γ = 1, Δc = 0.2 | 0.41 [0.21, 0.59] | — |
| γ = 1, Δc = 0.2, color also updated after flees | 0.22 [−0.01, 0.44] | 0.22 to 0.30 |
| γ = 3, Δc = 0.2 (default) | 0.69 [0.57, 0.79] | 0.67 [0.56, 0.76] |
| γ = 5, Δc = 0.2 | 0.75 [0.65, 0.83] | 0.75 [0.69, 0.82] |

- All four pilot rows are reproduced within run-to-run spread. Our 5–95% intervals come from 1000 run-generations, where the pilot had 40 runs, so they are somewhat wider.
- The flee-color comparison is now confirmed against a matched control: at γ = 1, updating color after flees lowers ρ_true from 0.41 to 0.22. It stays a labeled sensitivity switch (`color_after_flee`), off by default.

## Saturation, color spread, selection diagnostics
- **Decision saturation:** at most 0.09% of decision probabilities fall outside [0.01, 0.99] in any configuration (mean per configuration).
- **Std(c):** 0.54 under Regime 2 by default. It ranges from 0.36 (T = 250) to 0.79 (T = 1000).
- **No uniform fallback:** zero all-zero-fitness fallbacks occurred.
- **Flooring depends on fight cost** (means across run-generations):

| C_fight | Regime 1 frac F_net = 0 | Regime 2 frac F_net = 0 | Regime 2 N_parent (of 50) |
| :--- | :--- | :--- | :--- |
| 0.0 / 0.5 | 0 | 0 | 47 |
| 1.5 | 0.003 | 0.001 | 44 |
| 3.0 | 0.33 | 0.23 | 29 |
| 3.0 with F0 = 5 | 0.66 | 0.55 | 16 |
| 3.0 with T = 1000 | 0.70 | 0.42 | 20 |

**Flag for the deceit sweep:** the C_fight ≈ 3 corner is dominated by flooring at default F0, and more so with low F0 or high T.

## Targeted sensitivity: Regime 2 − Regime 1 paired effects (full table in `paired_effects.csv`)
Fish decide without reference to C_fight or F0. Behavioral effects are therefore identical at every cost point, and these two parameters change only fitness and selection.

| Variant | Fight rate | Wrong-flee rate | ρ_true (Regime 2 median) | F̄_net effect at C = 0 / 0.5 / 1.5 / 3.0 |
| :--- | :--- | :--- | :--- | :--- |
| default (γ = 3, β2 = 1, T = 500) | −0.026 | −0.078 | 0.69 | +0.25 / +0.51 / +1.02 / +1.25 |
| γ = 1 | −0.022 | −0.042 | 0.42 | +0.20 / +0.42 / +0.86 / +1.02 |
| γ = 5 | −0.028 | −0.086 | 0.75 | +0.26 / +0.54 / +1.10 / +1.38 |
| β2 = 0 (no rank memory) | −0.015 | −0.108 | 0.71 | +0.16 / +0.31 / +0.62 / +0.84 |
| F0 = 5 | −0.026 | −0.078 | 0.69 | +0.25 / +0.51 / +0.99 / +0.69 |
| F0 = 20 | −0.026 | −0.078 | 0.69 | +0.25 / +0.51 / +1.03 / +1.77 |
| T = 250 (10 enc/fish, 0.20/pair) | −0.014 | −0.047 | 0.57 | +0.07 / +0.13 / +0.27 / +0.42 |
| T = 1000 (40 enc/fish, 0.82/pair) | −0.043 | −0.103 | 0.79 | +0.83 / +1.69 / +3.39 / +2.83 |

Every CI half-width is ≤ 0.06 and excludes zero for the behavioral and F̄_net effects.

- The direction of the signaling benefit holds under every variant.
- Its size grows with γ, T and C_fight.
- Without rank memory (β2 = 0), color does relatively more to prevent wrong flees but less to prevent fights.
- At C_fight = 3, F̄_net effects are partly shaped by flooring. The T = 1000 effect is smaller at C_fight = 3 than at 1.5 for this reason.

Cost points:
- 0.0 = low, 1.5 = default, 3.0 = high.
- 0.5 = R/2 stands in for the "apparent boundary" until the invasion tests locate a real one. Re-run these checks there.

## Neutral-drift reference (β1 = 0, κ = 0, σ_m = 0.05)
| Generation | d̄ mean [p05, p95 across replicates] | ā | Std(a) | b̄ | Std(b) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 9 | 0.07 [0.03, 0.13] | 0.01 | 0.13 | 0.01 | 0.12 |
| 49 | 0.15 [0.00, 0.44] | −0.05 | 0.27 | 0.07 | 0.23 |
| 99 | 0.16 [0.02, 0.43] | −0.15 | 0.34 | 0.09 | 0.31 |

- Final-20% d̄ = 0.18 [0.01, 0.50]. Clipping alone gives positive d̄ while genotype means wander around zero.
- Genotype spread is still growing at G = 100, so this reference is **not stationary**. Regimes 4 and 5 should be compared with it at matched horizons.
- Behavior is bit-for-bit identical to Regime 1, since deceit has no channel to act through. This also confirms the paired-stream design.

## Provenance
- Each manifest records the git commit of the code that produced it; `-dirty` would mean uncommitted `.py` changes.
