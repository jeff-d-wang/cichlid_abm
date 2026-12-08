# Cichlid Signaling & Costly Deceit ABM: Implementation & Testing Plan

## 1. Project Overview & Objective
- **Goal:** Implement, verify, and run a reproducible, multi-generation agent-based model (ABM) of cichlid dominance hierarchies to measure the resistance of honest color signaling to specified mutations under costly combat and costly/costless deceit, then investigate receiver co-evolution.
- **Core Research Questions:**
  1. Under fixed receiver behavior, which tested sender mutations can invade an honest population when combat is costly? (Regime 3 provides evidence of invasion resistance within the tested strategy set, not a proof of evolutionary stability.)
  2. How do the immediate incentives for costless deceit ($\kappa = 0$) translate into invasion, signal inflation, and longer-term population outcomes?
  3. Does a strength-dependent physiological cost for deceit ($\kappa > 0$) suppress bluffing and restore signal honesty, including by making deceit itself strength-dependent (handicap-style honesty)?
  4. *(Phase 3)* When receivers can evolve how much they trust color, does the system settle at honest signaling or cycle between bluffing and skepticism, as the archived model did?
- **Primary Output:** A Python simulation package, automated unit/sanity test suite, invasion-fitness tables, and phase-diagram datasets mapping $(C_{\text{fight}}, \kappa)$ to finite-horizon and late-window deceit, signal honesty, resource acquisition, fight rate, and mean net fitness across $M = 30$ Monte Carlo replicates. Use equilibrium labels only after the convergence checks in Milestone 4.
- **Scope:** Preserve the encounter mechanics and reaction norm below as the primary model. Phases 1 and 2 assume fixed receivers that do not recalibrate inflated displays. Phase 3 currently evolves sensitivity to the entire color difference; the distinction from opponent-specific trust must be discussed before implementing that phase. Scientific outcomes are hypotheses, not software acceptance requirements.

---

## 2. Formal Model Specification

### 2.1 Population & Simulation Parameters
| Parameter | Symbol | Type / Domain | Default (Pilot) | Description |
| :--- | :--- | :--- | :--- | :--- |
| Population size | $N$ | `int` ($> 1$) | $50$ | Number of agents per generation |
| Generations | $G$ | `int` ($\ge 1$) | $100$ | Number of evolutionary generations |
| Rounds per gen | $T$ | `int` ($\ge 1$) | $500$ | Number of pairwise encounters per generation |
| Strength dist. | $P(s)$ | Distribution | $\text{LogNormal}(0, 0.5)$ | i.i.d. draw per agent per generation ($s_i > 0$) |
| Fight decisiveness | $\gamma$ | `float` ($\ge 0$) | $3.0$ | Exponent in the win probability (§2.3); retain $\gamma = 1$ as a sensitivity comparison |
| Baseline energy | $F_0$ | `float` ($\ge 0$) | $10.0$ | Fitness each agent starts a generation with |
| Resource reward | $R$ | `float` ($> 0$) | $1.0$ | Fitness gained by winning or uncontested claim |
| Fight cost | $C_{\text{fight}}$ | `float` ($\ge 0$) | $1.5$ (sweep $[0, 3R]$) | Fitness penalty paid by both fighters |
| Deceit cost coeff. | $\kappa$ | `float` ($\ge 0$) | $0.0$ (sweep) | Scaling factor for strength-dependent deceit cost |
| Baseline contest | $\beta_0$ | `float` | $0.0$ | Logistic intercept for fight probability |
| Color weight | $\beta_1$ | `float` ($\ge 0$) | $1.0$ | Logistic weight on color difference (per-agent and heritable in Phase 3) |
| Rank weight | $\beta_2$ | `float` ($\ge 0$) | $1.0$ | Logistic weight on perceived rank difference |
| Color step | $\Delta c$ | `float` ($> 0$) | $0.2$ | True color increment/decrement after combat |
| Elo step (fight) | $K_{\text{fight}}$ | `float` ($> 0$) | $0.5$ | Perceived rank update rate after a fight |
| Elo step (flee) | $K_{\text{flee}}$ | `float` ($\ge 0$) | $0.1$ | Perceived rank update rate after submission |
| Mutation std. dev. | $\sigma_m$ | `float` ($\ge 0$) | $0.05$ | Gaussian mutation noise on deceit genotype $(a_i, b_i)$ |
| Trust mutation (Phase 3) | $\sigma_\beta$ | `float` ($\ge 0$) | $0.05$ | Gaussian mutation noise on trust genotype $\theta_i$ |
| Bystanders (Phase 2) | $k$ | `int` ($0 \le k \le N-2$) | $0$ | Number of distinct eavesdropping bystanders per contested encounter |
| Replicates | $M$ | `int` ($\ge 1$) | $30$ | Independent Monte Carlo runs per config |

Reported rationale for defaults moving from the first draft (pilot: 40 single-generation runs, $d = 0$, $\beta_1 = 1$). The revised pilot implementation and reproducible run records were not found in the two existing notebooks during review; the values below and other pilot figures in this plan are provisional until reproduced. Choosing $\gamma$ to obtain informative signals is exploratory calibration, not biological validation.

| Setting | Spearman$(c, s)$ mean [5%, 95%] |
| :--- | :--- |
| $\gamma = 1$, $\Delta c = 0.5$ (first draft) | 0.40 [0.23, 0.57] |
| $\gamma = 1$, $\Delta c = 0.2$, color also updated after flees | 0.22 to 0.30 (worse: early lucky wins snowball) |
| $\gamma = 3$, $\Delta c = 0.2$ (new default) | 0.67 [0.56, 0.76] |
| $\gamma = 5$, $\Delta c = 0.2$ | 0.75 [0.69, 0.82] |

At $C_{\text{fight}} = R/2 = 0.5$, the expected payoff of a symmetric fight, conditional on both fish fighting, is zero. This is not a general fight-or-flee indifference boundary: fighting can still earn an uncontested resource when the opponent flees. Whether signaling improves population fitness is an experimental question.

### 2.2 Agent State Space (Vectorized NumPy Arrays)
For each generation $g \in \{1, \dots, G\}$:
- `strength`: $\mathbf{s} \in \mathbb{R}_{>0}^N$, redrawn i.i.d. at the start of every generation.
- `deceit_intercept`, `deceit_slope`: genotype $(\mathbf{a}, \mathbf{b}) \in \mathbb{R}^N \times \mathbb{R}^N$, inherited with mutation and **never clipped**.
- `deceit` (phenotype): $d_i = \max(0,\ a_i + b_i \ln s_i)$, computed once per generation after $\mathbf{s}$ is drawn.
  - $b_i > 0$: within this genotype, strong fish add more pigment. This can carry strength information, but does not by itself establish a stable handicap mechanism.
  - $b_i < 0$: weak fish add more, a true bluff.
  - $a_i$: a flat bluff paid by everyone carrying it.
  - Because $d$ is expressed after $s$ is known, the strength-dependent cost in §2.4 can select on the slope. With a fixed heritable $d$ it would reduce to a flat cost $\kappa\, d\, \mathbb{E}[1/s] \approx 1.13\,\kappa d$.
- `true_color`: $\mathbf{c} \in \mathbb{R}^N$, initialized to $0$ each generation.
- `displayed_color`: $\tilde{\mathbf{c}} = \mathbf{c} + \mathbf{d}$.
- `fitness`: $\mathbf{F} \in \mathbb{R}^N$, initialized to $F_0$ each generation.
- `perceived_ranks`: $\mathbf{R} \in \mathbb{R}^{N \times N}$, where $R_{i,j}$ is agent $i$'s perceived rank of agent $j$, initialized to $0$ each generation. $R_{i,i}$ acts as self-confidence (a winner/loser effect).
- *(Phase 3)* `trust` (working name for color-difference sensitivity): genotype $\boldsymbol{\theta} \in \mathbb{R}^N$, phenotype $\beta_{1,i} = \max(0, \theta_i)$. In Phases 1 and 2, $\beta_{1,i} = \beta_1$ for all $i$. See Milestone 6 for the interpretation decision.

### 2.3 Encounter Mechanics (Per Round $t = 1, \dots, T$)
1. **Pair Sampling:** Sample two distinct indices $(i, j)$ uniformly at random without replacement.
2. **Simultaneous Fight-or-Flee Decision:** Each fish compares its **own true color** (it knows its own history) with the opponent's **displayed** color:
   $$P(a_i = 1 \mid i, j) = \sigma\!\left(\beta_0 + \beta_{1,i}(c_i - \tilde{c}_j) + \beta_2(R_{i,i} - R_{i,j})\right), \quad \sigma(z) = \frac{1}{1 + e^{-z}}$$
   Sample $a_i \sim \text{Bernoulli}(P(a_i = 1))$ and $a_j \sim \text{Bernoulli}(P(a_j = 1))$ independently.
   *Why not $\tilde{c}_i - \tilde{c}_j$:* with displayed-versus-displayed comparison, deceit that every fish shares cancels out. Comparing against one's own true color means shared inflation lowers fight probabilities at a fixed state and increases both-flee outcomes. Resources then go unclaimed, but this population-level loss does not automatically select against deceit under within-population relative-fitness reproduction.
   *Immediate incentive implied by this rule:* holding current colors, ranks, and strengths fixed, write $p_i$ and $p_j$ for fight probabilities and $q_i$ for $i$'s probability of winning a fight. Before physiological costs, $i$'s expected encounter payoff is
   $$\mathbb{E}[\Delta F_i] = p_i\left[R-p_j\big((1-q_i)R+C_{\text{fight}}\big)\right].$$
   Increasing $d_i$ lowers $p_j$ when the opponent attends to color and does not directly alter $p_i$, giving an immediate benefit when the relevant factors are positive. Combat cost itself does not punish bluffing here. Later rank/color feedback can alter lifetime consequences; test those rather than treating costless invasion as an unconstrained prediction.
3. **Resolution:**
   - **Both Fight ($a_i = 1, a_j = 1$):**
     - Sample winner $w \in \{i, j\}$ with $P(w = i) = \dfrac{s_i^\gamma}{s_i^\gamma + s_j^\gamma}$; let $l$ be the loser.
     - Fitness: $F_w \leftarrow F_w + R - C_{\text{fight}}$; $F_l \leftarrow F_l - C_{\text{fight}}$.
     - True color: $c_w \leftarrow c_w + \Delta c$; $c_l \leftarrow c_l - \Delta c$.
     - Perceived ranks (Elo-style update for each observer $m \in \{w, l\}$):
       $$E_{m}(w, l) = \sigma(R_{m,w} - R_{m,l})$$
       $$R_{m,w} \leftarrow R_{m,w} + K_{\text{fight}}(1 - E_{m}(w, l)), \quad R_{m,l} \leftarrow R_{m,l} - K_{\text{fight}}(1 - E_{m}(w, l))$$
   - **One Fights, One Flees ($a_w = 1, a_l = 0$):**
     - Fitness: $F_w \leftarrow F_w + R$; $F_l$ unchanged.
     - True color: unchanged. The provisional pilot suggested that updating color here creates a rich-get-richer loop that lowers color honesty; reproduce that comparison before treating it as established.
     - Perceived ranks: apply the Elo update with $K_{\text{flee}}$ for both $w$ and $l$.
   - **Both Flee ($a_i = 0, a_j = 0$):**
     - No changes to fitness, color, or perceived ranks.
   - **Phase 2 Eavesdropping ($k > 0$):** After any fight or one-sided flee, sample $k$ distinct bystanders $b \notin \{w, l\}$ and apply the same Elo update (same $K$ as the participants) to row $R_{b, \cdot}$. Bystanders do not see both-flee encounters.

### 2.4 End-of-Generation Selection & Reproduction
1. **Deceit Cost:** $C_{\text{deceit}}(i) = \dfrac{\kappa \, d_i}{s_i}$, charged on the expressed phenotype $d_i$.
2. **Net Fitness:** Record raw net fitness $F_i^{\text{raw}} = F_i - C_{\text{deceit}}(i)$, then set $F_i^{\text{net}} = \max(0, F_i^{\text{raw}})$.
3. **Parent Sampling:** Sample $N$ parent indices with replacement using probabilities $p_i = F_i^{\text{net}} / \sum_j F_j^{\text{net}}$ (with fallback to uniform sampling if $\sum_j F_j^{\text{net}} = 0$).
4. **Inheritance & Mutation (genotype, unclipped):**
   $$a_{\text{child}} = a_{\text{parent}} + \epsilon_a, \quad b_{\text{child}} = b_{\text{parent}} + \epsilon_b, \quad \epsilon_a, \epsilon_b \sim \mathcal{N}(0, \sigma_m^2)$$
   *(Phase 3)* $\theta_{\text{child}} = \theta_{\text{parent}} + \epsilon_\theta$, $\epsilon_\theta \sim \mathcal{N}(0, \sigma_\beta^2)$.
5. **Reset:** Redraw $\mathbf{s}$ i.i.d., recompute $\mathbf{d}$, reset $\mathbf{c} = \mathbf{0}$, $\mathbf{F} = F_0 \mathbf{1}$, $\mathbf{R} = \mathbf{0}$.

Use this same selection rule throughout the primary sweep. Flag configurations dominated by flooring or uniform fallback. Softmax, if needed, is a separate sensitivity experiment with a specified selection-intensity parameter, never an automatic replacement at selected grid points. $F_0$ affects selection intensity even without flooring, so include it in sensitivity checks.

### 2.5 Metrics (per generation, recorded at end of generation)
- **Genotype:** $\bar{a}$, $\bar{b}$, and their standard deviations. *(Phase 3)* $\bar{\beta}_1$.
- **Phenotype:** $\bar{d}$, $\text{Var}(d)$, $\text{Var}(c)$, $\text{Cov}(c,d)$, and $\text{Var}(\tilde{c})$. If reporting $\text{Var}(d) / \text{Var}(\tilde{c})$, call it a variance ratio, not a share: it may exceed one because $\text{Var}(c+d)=\text{Var}(c)+\text{Var}(d)+2\text{Cov}(c,d)$.
- **Rank-order honesty:** use Spearman to measure monotonic ordering without assuming a linear relation to strength.
  - $\rho_{\text{display}} = \text{Spearman}(\tilde{c}, s)$: does displayed color rank fish by strength? Interpret jointly with signal inflation $\bar{d}$ and behavioral outcomes, not as a standalone measure of signaling success.
  - $\rho_{\text{true}} = \text{Spearman}(c, s)$: is earned color honest?
  - $\rho_{\text{deceit}} = \text{Spearman}(d, s)$: is the deceit itself strength-dependent?
- **Behavior:** fight rate, one-sided flee rate, both-flee rate.
  - Wrong-flee rate: share of one-sided outcomes won by the weaker fish.
  - Bluff-associated win rate: share of one-sided outcomes won by a weaker fish with $d_w > 0$. This is descriptive; a causal claim about bluff success requires a matched counterfactual without deceit.
  - Resource-acquisition rate: fraction of encounters awarding $R$, equal to one minus both-flee rate. Also report total resources acquired per fish per generation.
- **Fitness and selection:** means of $F^{\text{raw}}$ and $F^{\text{net}}$, raw-fitness quantiles, fraction with $F^{\text{raw}}<0$, fraction with $F^{\text{net}}=0$, all-zero fallback indicator, and effective number of parents $N_{\text{parent}}=1/\sum_i p_i^2$. Retain the fallback indicator even though uniform fallback gives $N_{\text{parent}}=N$.
- **Interpretation and missingness:** A constant addition to all $d_i$ preserves the displayed-color ordering at a fixed state but changes decisions. High correlation can therefore coexist with inflation and wasted resources. Positive $\rho_{\text{deceit}}$ indicates association, not proof of an evolutionarily stable handicap mechanism. Record numerator/denominator counts for rates; return and log `NaN` for undefined correlations, variance ratios, and rates with zero denominators.

---

## 3. Repository Architecture
```text
cichlid_abm/
├── archive/                       # Earlier attempts, kept for reference only, never imported
│   ├── Cichlid_Evolution.ipynb
│   └── New_Cichlid_Simulation.ipynb
├── cichlid_signaling_abm_plan.md
├── config.py          # SimConfig dataclass; JSON round-trip via dataclasses.asdict
├── model.py           # Core ABM engine (encounter loop, Elo updates, deceit phenotype, reproduction)
├── metrics.py         # Per-generation metrics (§2.5), NaN-guarded
├── experiments.py     # Regimes 1-5, invasion tests, 2D sweeps, Phase 2 eavesdropping, Phase 3 trust
├── analysis.py        # Aggregation across M replicates (means, 90% empirical intervals, plotting)
└── tests/
    ├── test_mechanics.py   # Unit tests for logistic rule, payoffs, Elo updates, deceit phenotype, mutation
    ├── test_invariants.py  # Statistical sanity checks & edge-case tests
    └── test_repro.py       # Seed determinism & serialization checks
```

---

## 4. Implementation Milestones

### Milestone 0: Archive Earlier Attempts
- Move `Cichlid_Evolution.ipynb` and `New_Cichlid_Simulation.ipynb` into `archive/` and commit. They are reference material only; nothing in the new package imports them.
- **Worth porting (as ideas, rewritten):**
  - From `Cichlid_Evolution.ipynb`:
    - the selection-coefficient measure `_advantage` (mean carrier fitness minus mean non-carrier fitness, divided by population mean);
    - the fixed-mix `selection_grid` pattern;
    - the replicator-dynamics and rest-point analysis (for Phase 3);
    - the wrong-flee and bluff-success counters;
    - the own-true-color versus displayed-color comparison.
  - Its reported result provides qualitative context for Phase 3: bluffers and skeptics cycled around 28% / 74% with no honest equilibrium found in that analysis, and finite runs swung between fixation states. These frequencies are not acceptance targets for the revised mechanics.
- **Do not port:**
  - The q1–q5 and q15–q21 analysis cells in `New_Cichlid_Simulation.ipynb`. They call parameters that `System` does not accept (`flee_sharpness`, `color_midpoint`, `flee_sharpness_mutation`).
  - The Q1 output: fitness and flee rate were identical at every eavesdrop rate.
  - The intransitivity measure, which compares scalar scores and therefore can never detect a cycle.

### Milestone 1: Core Engine & Unit Tests
- Implement `SimConfig` in `config.py` and `CichlidSimulation` in `model.py` using `numpy.random.Generator` (explicit `seed` per replicate).
- Implement `metrics.py` to record the §2.5 time series per generation.
- Derive independent replicate seeds reproducibly (for example, with `SeedSequence`). For paired comparisons, use aligned pre-sampled draws indexed by generation/round and separate streams for strengths, encounters, fight outcomes, observers, and reproduction. Identical seed values alone do not preserve pairing if branches consume different numbers of draws.
- Save a run manifest with full configuration, seed/stream mapping, code version, software versions, and experiment identifier, together with replicate-level time series and invasion results. Aggregated CSV/Parquet summaries supplement these records.
- **Acceptance Criteria:** All unit tests in `test_mechanics.py` and `test_repro.py` pass; identical seeds and configurations produce bitwise-identical outputs within the recorded software environment, including when replicate scheduling changes.

### Milestone 2: Pilot Calibration & Baseline Verification
- Run on pilot scale ($N = 50, G = 100, M = 10$). In the monomorphic, zero-mutation Regimes 1 and 2, genotypes stay fixed, so these are repeated single generations. Zero mutation alone does not stop selection in a polymorphic population.
  - **Regime 1 (No-Signaling Null):** $\beta_1 = 0$, $a = b = 0$, $\sigma_m = 0$.
  - **Regime 2 (Honest Baseline):** $\beta_1 > 0$, $a = b = 0$, $\sigma_m = 0$.
  - **Neutral-drift reference:** $\beta_1 = 0$, $\kappa = 0$, $\sigma_m > 0$. Deceit has no effect on behavior here, so the drift of $\bar{d}$ is the null that Regimes 4 and 5 are compared against. Phenotype clipping alone gives $\bar{d} > 0$.
- **Hypotheses to assess:** Regime 2 lowers fight rate and increases $\bar{F}^{\text{net}}$ relative to Regime 1, and its median end-of-generation $\rho_{\text{true}}$ exceeds 0.5. Provisional pilot figures were fight rate 0.22 vs 0.25, $\bar{F}$ 11.1 vs 10.0, and $\rho_{\text{true}}=0.67$ [0.56, 0.76]. Unexpected results are valid scientific outcomes once implementation checks pass.
- **Acceptance Criteria:** Reproduce or document differences from the provisional pilot, report paired effect estimates with uncertainty, and record $\text{Std}(c)$, decision-probability saturation, and selection diagnostics. Distinguish empirical 5th–95th percentile intervals across runs from confidence intervals for mean effects.
- **Targeted sensitivity checks:** At representative low-cost, high-cost, and apparent-boundary points, compare $\gamma\in\{1,3,5\}$ and $\beta_2\in\{0,1\}$; vary $F_0$ and $T$ around their defaults one at a time. Record encounters per fish $2T/N$ and per pair $2T/[N(N-1)]$. Deceit cost is paid once per generation while encounter benefits accumulate with $T$, so changing $T$ changes the cost-benefit balance as well as learning. Keep these checks targeted rather than expanding the full grid over every parameter.

### Milestone 3: Invasion Tests (restricted strategy set, fixed receivers)
- **Regime 3 (Rare-Mutant Invasion):** An honest resident population ($a = b = 0$) with an explicitly recorded integer number of mutants of one type, played for a single generation with $\sigma_m = 0$. Use $n_{\text{mut}}=2$ at $N=50$ (4%, rather than an ambiguous 5%) for the initial grid. The initial mutant panel is:
  - flat bluffer $(a, b) = (\delta, 0)$;
  - weak-bluffer $(0, -\delta)$;
  - conditional signaler $(0, +\delta)$;
  - with $\delta \in \{0.2, 0.5, 1.0\}$.
- Measure the mutant selection coefficient $s_{\text{mut}} = (\bar{F}^{\text{net}}_{\text{mut}} - \bar{F}^{\text{net}}_{\text{res}}) / \bar{F}^{\text{net}}$ with an initial $M = 200$ independent replicates over the same $(C_{\text{fight}}, \kappa)$ grid as Milestone 4. Assign mutant labels independently of strength and use matched random inputs for comparisons. If population mean fitness is zero, log $s_{\text{mut}}$ as undefined and the uniform fallback separately; expected frequency change under that fallback is zero.
- At representative points and apparent boundaries, repeat with a single mutant ($n_{\text{mut}}=1$) and search joint intercept/slope combinations, initially $a,b\in\{-0.5,-0.2,0,0.2,0.5\}$. Include positive-slope conditional signalers in all invasion assessments. Record the exact strategy set and expand it locally if maxima occur at its edge; a finite search cannot establish resistance to every genotype in $\mathbb{R}^2$.
- A one-generation assay matches the ecological reset in this model. It estimates expected initial selection at the tested frequency, not fixation probability or unrestricted evolutionary stability. Increase replication selectively for boundary points with unresolved effects.
- **Acceptance Criteria:**
  - A table and heatmap of mean $s_{\text{mut}}$ with 95% confidence intervals estimated across independent replicates. Report replicate counts and undefined cases; use simultaneous intervals across the tested mutant panel for claims about resistance to the whole panel at a grid point.
  - Classify as invasion-supported if a tested mutant has an interval entirely above zero; resistant to the tested expressed mutants if all their intervals lie below zero; otherwise unresolved. Phenotypically identical controls are neutral controls, not grounds for requiring strict resistance. Negative point estimates whose intervals cross zero are inconclusive.
  - Sanity check: an identical mutant ($\delta=0$) has no systematic advantage across replicate batches. A confidence interval can miss zero at its nominal error rate; do not make every stochastic interval a mandatory passing unit test.

### Milestone 4: Deceit Evolution & 2D Phase-Diagram Sweep
- **Regime 4 (Costless Deceit):** $\kappa = 0$, $\sigma_m > 0$, starting from $a = b = 0$. Estimate changes in $\bar{a}$, $\bar{b}$, $\bar{d}$, $\rho_{\text{display}}$, resource acquisition, and both-flee rate relative to the neutral-drift reference. A negative slope or degraded rank correlation is a hypothesis, not a required outcome; common inflation can preserve ordering.
- **Regime 5 (Costly Deceit Sweep):** 2D grid with $C_{\text{fight}} \in [0, 3R]$ and $\kappa \in [0, \kappa_{\max}]$. Choose $\kappa_{\max}$ using pilot costs $\mathbb{E}[\kappa d/s]$ for a documented reference panel of expressed phenotypes, spanning negligible costs through costs comparable to measured per-generation encounter rewards. $F_0$ is baseline fitness, not an encounter gain. Use $M = 30$ replicates per grid point and retain all §2.5 selection diagnostics. Save replicate records plus means and 5th/95th percentiles to CSV/Parquet.
- **Horizon and convergence:** Treat $G=100$ as a pilot. Report endpoints and within-run averages over the final 20% of generations, plus trajectories and late-window slopes. Extend representative and still-changing points to $G=500$, then $1000$ if necessary, and compare honest, flat-inflated, and positive-slope initial conditions (record exact values). Prespecify practical tolerances after the pilot and before the main sweep. Use an approximately stationary label only when late-window summaries are stable with longer horizons; report dependence on initialization, continued drift, or insufficient evidence explicitly. Do not equate stable expressed phenotypes with stationary unclipped genotypes.
- **Acceptance Criteria:** Produce heatmaps with uncertainty and missingness for $\bar{d}$, $\bar{b}$, $\rho_{\text{display}}$, $\rho_{\text{deceit}}$, resource acquisition, and fitness-floor diagnostics. Describe outcomes on separate axes:
  - inflation: low or elevated relative to a prespecified practical threshold and the neutral reference;
  - rank-order information: retained, degraded, or undefined;
  - condition dependence: positive, negative, or unresolved association between $d$ and $s$;
  - dynamics: approximately stationary, transient, initialization-dependent, or unresolved.
- **Interpretation:** Positive condition dependence is a candidate handicap-style outcome, not proof of a stable mechanism; stronger claims require invasion tests around the candidate resident state and appropriate receiver tests. Do not require three distinct regimes to appear.
- Compare these outcomes with Milestone 3, but do not require matching boundaries. Initial invasion into an honest resident differs from finite-population dynamics with ongoing mutation, frequency dependence, and potentially different resident states.

### Milestone 5: Phase 2 Eavesdropping Ablation
- Enable $k \in \{0, 2, 5, 10\}$ bystanders across selected $(C_{\text{fight}}, \kappa)$ points near apparent invasion boundaries, subject to $k\le N-2$.
- **Acceptance Criteria:** Quantify changes in late-window $\bar{d}$, $\bar{b}$, $\rho_{\text{display}}$, resource acquisition, and selection diagnostics as a function of $k$, using the same horizon checks and paired-input design as above. Report null or uncertain shifts as valid outcomes.

### Milestone 6: Phase 3 Receiver Trust Co-evolution
- **Decision before implementation:** In the current equation, $\beta_{1,i}$ weights both own true color and opponent display. Call this evolving color-difference sensitivity; reducing it removes reliance on both cues. Discuss whether the research question instead requires opponent-specific trust with a separate own-history coefficient. Keep the current equation as the documented baseline; do not silently introduce an alternative or interpret sensitivity changes as pure opponent skepticism.
- Make $\beta_{1,i} = \max(0, \theta_i)$ heritable (start $\theta_i = \beta_1$, mutation $\sigma_\beta$) at selected $(C_{\text{fight}}, \kappa)$ points from Milestone 4, including $\kappa = 0$.
- **Acceptance Criteria:**
  - Time series and distributions of $\beta_{1,i}$, $a_i$, $b_i$, $d_i$, plus $\rho_{\text{display}}$ and behavioral outcomes.
  - Assess persistent informative signaling, loss of color sensitivity, recurrent oscillation, or unresolved/transient behavior; do not force every point into one of the first three categories. Apply Milestone 4 horizon and initialization checks.
  - For a cycling claim, require repeated oscillations within individual long runs and reproducible temporal structure across replicates, not a pooled average or a single excursion. Compare qualitatively with the archived bluffer/skeptic model; changed mechanics mean its numerical frequencies are not a reproduction target.
  - High sensitivity and low deceit are descriptive outcomes. A stronger evolutionary-stability claim also needs rare receiver mutations and, where relevant, joint sender/receiver mutations around the candidate state.

---

## 5. Verification & Testing Strategy
1. **Determinism Test:** Two runs with the same configuration and `seed` must produce identical trajectories in the recorded environment. Serial and parallel replicate scheduling must preserve each replicate's outputs; verify configuration serialization and seed mapping.
2. **Payoff Conservation Test:** For a single fight, $\Delta F_w + \Delta F_l = R - 2 C_{\text{fight}}$; for one-sided flee, $\Delta F_w + \Delta F_l = R$; for mutual flee, $\Delta F_w + \Delta F_l = 0$.
3. **Zero-Mutation / Honest Invariance:** If $a_i(0) = b_i(0) = 0$ and $\sigma_m = 0$, then $d_i(g) = 0$ for all $i, g$.
4. **Strength-Win Calibration:** Across $10{,}000$ simulated fights between fixed $(s_i, s_j)$, compare the empirical win rate with $q=s_i^\gamma/(s_i^\gamma+s_j^\gamma)$ using the binomial standard error $\sqrt{q(1-q)/10{,}000}$. Use $3$ standard errors as a diagnostic threshold with a nonzero false-alarm rate; test the probability formula itself deterministically on known cases.
5. **Deceit Phenotype:** $d = \max(0, a + b \ln s)$ for hand-picked $(a, b, s)$, including the clipped case. The cost charged equals $\kappa d / s$ on the clipped value.
6. **Own-Color Rule and Inflation Metric:** At a fixed state, raising every agent's $d$ by the same constant lowers fight probabilities for agents with positive color sensitivity (unchanged at zero sensitivity), while leaving Spearman$(\tilde c,s)$ unchanged when defined. Check the analytical expected-payoff formula in §2.3 against enumerated encounter outcomes.
7. **Invasion Sanity:** Identical mutants ($\delta=0$), assigned independently of strength, show no systematic advantage across replicate batches. Keep stochastic calibration diagnostics separate from deterministic unit assertions and account for their nominal false-positive rates.
8. **Edge-Case Handling:**
   - When all $F_i^{\text{net}} = 0$, sampling weights contain no `NaN`.
   - When $\text{Var}(\tilde{\mathbf{c}}) = 0$ or $\text{Var}(\mathbf{d}) = 0$, correlations return `NaN` that is logged, not a crash.
   - Rates with zero denominators and invasion coefficients with zero population mean fitness are logged as undefined; all-zero fallback is tracked explicitly.
9. **Elo and Observer Invariants:** Compute each observer's expected outcome once from the pre-update ranks, then apply equal/opposite updates. Only participant and selected bystander rows change; non-observer rows do not. Bystanders are distinct, exclude participants, and obey $0\le k\le N-2$. Both-flee events update no rows.
10. **Selection and Cost Accounting:** Verify raw fitness, flooring, normalized reproduction weights, fallback, and $N_{\text{parent}}$ on hand-calculated cases. With all receiver sensitivities zero, changing deceit leaves decisions unchanged but still incurs $\kappa d/s$ when $\kappa>0$.
11. **Metric Accounting:** Verify the variance/covariance identity in §2.5, encounter-type counts summing to $T$, and resource awards matching fights plus one-sided outcomes. Retain numerator/denominator and missingness counts in aggregation.

---

## 6. Hypothesized Development Gaps & Risks to Keep in Mind
Other agents or developers implementing this plan should actively monitor and resolve the following potential pitfalls:

1. **Fitness Floor & Selection Collapse ($F_i^{\text{net}} = 0$):**
   - *Gap:* If $C_{\text{fight}}$ or $\kappa$ is large relative to accumulated rewards and $F_0$, many agents may end a generation with $F_i^{\text{net}} = 0$. Reproduction can become highly concentrated, or all-zero fallback can erase selection for that generation.
   - *Mitigation:* Keep the §2.4 selection rule throughout the primary sweep; record raw fitness, zero-fitness fractions, fallback frequency, and $N_{\text{parent}}$. Flag affected regions and check sensitivity to $F_0$. If softmax is examined, use a separately labeled experiment with specified selection intensity, not a configuration-dependent replacement.
   - *Checked:* a within-generation death variant (agents at $F_i \le 0$ sit out the rest of the generation) changed no invasion class or evolutionary outcome at $C_{\text{fight}} \ge 2.5$; see `results/within_generation_death/`.

2. **Unbounded True Color Drift vs. Deceit Scale:**
   - *Gap:* Because $c_i$ changes by $\pm \Delta c$ per fight without decay or bounds, its variance grows with $T$. If $d$ grows without limit under $\kappa = 0$, then $c_i - \tilde{c}_j$ may saturate $\sigma(\cdot)$ at 0 or 1.
   - *Mitigation:* $\Delta c$ is lowered to $0.2$. Monitor $\text{Std}(c_i)$, $\bar{d}$, and the fraction of decision probabilities below 0.01 or above 0.99. Use numerically stable logistic evaluation (including win probability $\sigma(\gamma[\ln s_i-\ln s_j])$). Report saturation or continuing inflation as outcomes. Bounds or decay would change the model; discuss them before adding a separately labeled sensitivity variant.

3. **Memory ($\beta_2$) Masking Color Signaling ($\beta_1$):**
   - *Gap:* If $T$ is high relative to $\binom{N}{2}$, repeated rank observations may reduce the additional effect of color; the extent must be measured. Self-confidence $R_{i,i}$ also drives decisions even against unfamiliar opponents. The provisional pilot reported a wrong-flee rate around 0.36 despite informative earned color.
   - *Mitigation:* Use 0.2 to 1.0 expected encounters per pair as the initial design range (default 0.41), without treating it as a guarantee of independent color effects. Report $\beta_2=0$ ablations at several representative points, especially near apparent boundaries, and the targeted $T$ sensitivity in Milestone 2.

4. **Phenotype Clipping Bias at $d = 0$:**
   - *Gap:* The genotype $(a, b)$ is unclipped, so mutation no longer ratchets it upward. The phenotype $\max(0, \cdot)$ still gives $\bar{d} > 0$ for any genotype spread around 0.
   - *Mitigation:* Compare phenotype and genotype distributions against the neutral-drift reference (Milestone 2), together with invasion evidence. Genotype means alone do not establish selection, and unexpressed negative genotypes can drift while phenotypes remain similar. The neutral reference also changes receiver behavior; use it to characterize mutation/drift, not as the sole causal estimate of deceit's effect.

5. **Signal Honesty Metric Undefined (`NaN`):**
   - *Gap:* At $t = 0$, or when no fights occur (e.g., $\beta_0 \ll 0$), $\mathbf{c} = \mathbf{0}$ and correlations are undefined. In honest regimes $\mathbf{d} = \mathbf{0}$, so $\rho_{\text{deceit}}$ is always undefined there.
   - *Mitigation:* Guard `metrics.py` against zero-variance arrays and log `NaN` counts separately when aggregating across replicates.

6. **Compute Bottleneck in 2D Sweeps:**
   - *Gap:* A $10 \times 10$ grid $\times\ 30$ replicates $\times\ 100$ generations $\times\ 500$ rounds is $1.5 \times 10^8$ encounter steps. The initial nine-mutant invasion panel adds $100\times9\times200\times500=9\times10^7$ steps; frequency checks, joint-mutant searches, and longer horizons add further work. The inner loop is sequential because each encounter depends on the state left by the previous one.
   - *Mitigation:*
     - Pre-sample pair indices and uniform draws per generation in NumPy.
     - Parallelize replicates across CPU cores with `multiprocessing`.
     - Benchmark representative replicates, including eavesdropping, before projecting total runtime or considering `numba`. No wall-clock estimate is established yet. Allocate additional mutant searches and extended runs adaptively near uncertain boundaries and representative outcomes.

7. **Reaction-Norm Scale:**
   - *Gap:* $\ln s$ spans roughly $[-1.25, 1.25]$ for $N = 50$, so a unit of $b$ moves $d$ about as much as a unit of $a$ at the extremes, but much less near the median. With equal $\sigma_m$ on both, the slope may evolve more slowly than the intercept.
   - *Mitigation:* Report $\bar{a}$ and $\bar{b}$ trajectories separately. If $\bar{b}$ is still moving at $G = 100$, extend $G$ for the affected grid points instead of reading the end state as an equilibrium.

8. **Trust Collapse Masks Deceit (Phase 3):**
   - *Gap:* If every receiver has $\beta_{1,i}=0$, deceit has no behavioral effect. It is neutral through this channel only when $\kappa=0$; at $\kappa>0$, expressed deceit still incurs a physiological cost. A small mean sensitivity can conceal a subset of responsive receivers, and large displays can matter even with small positive sensitivity.
   - *Mitigation:* Read deceit trajectories alongside the full sensitivity distribution, expressed costs, and realized decisions. Estimate residual selective effects rather than declaring neutrality at an arbitrary mean-trust threshold. Resolve the interpretation of color-difference sensitivity versus opponent-specific trust before Phase 3 (Milestone 6).

9. **Inference Beyond the Tested Model:**
   - *Gap:* A finite mutant panel, a short evolutionary run, or a positive deceit–strength correlation cannot establish unrestricted evolutionary stability, equilibrium, or a handicap mechanism. Calibration for informative color also does not validate the model against cichlid biology.
   - *Mitigation:* State the tested receiver rule, strategy set, mutant frequencies, horizons, and uncertainty with each conclusion. Retain unresolved and unexpected results. Interpret costs through incentives to deviate as well as realized expenditure; see [Lachmann, Szamado & Bergstrom (2001), Cost and conflict in animal signals and human language](https://pubmed.ncbi.nlm.nih.gov/11687618/). Biological claims would require independent empirical validation beyond this implementation plan.
