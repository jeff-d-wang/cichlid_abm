# Invasion Tests: can rare deceptive mutants invade an honest population?

Restricted strategy set, fixed receivers.

Regenerate with `python3 experiments.py invasion` (seed 20261208; about 9 min on 8 cores).

**Design.** Each run is one generation with honest residents (a = b = 0) and σ_m = 0. The defaults are N = 50, T = 500, γ = 3, β1 = β2 = 1.
- Mutants occupy slots 0..n_mut−1. Strengths are i.i.d. across slots, so mutant labels are independent of strength.
- Replicate *r* gives every strategy at every grid point the same strengths, pairings and random draws.

**Estimand.** s_mut = (F̄_net,mut − F̄_net,res) / F̄_net.
- **Matched effect:** s_mut minus the identical-mutant control's s_mut in the same replicate. Exchangeability gives the control E[s_mut] = 0, so the matched effect estimates the same quantity with the shared strength luck removed.
- **Classification uses the matched effect.**
  - *invasion-supported*: 95% CI > 0
  - *resistant*: 95% CI < 0
  - *unresolved*: otherwise
  - *never expressed*: the strategy expresses d = 0 in every replicate, so it is phenotypically identical to the residents (a neutral control)
- **Whole-panel calls** per grid point use Bonferroni-simultaneous intervals across the expressed mutants.
  - *invasion-supported*: any interval > 0
  - *resistant*: all intervals < 0
  - *unresolved*: otherwise
- Raw s_mut with its own CI is also in the tables.
- No undefined s_mut and no uniform fallback occurred anywhere.

## Grid (shared with the deceit sweep)
- C_fight ∈ {0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3}.
- κ ∈ {0, 0.125, 0.25, …, 32}, doubling.
- **Reference panel and pilot costs.** Expected deceit cost E[κ d/s] per unit κ:

| Mutant (a, b) | δ = 0.2 | δ = 0.5 | δ = 1.0 |
| :--- | :--- | :--- | :--- |
| flat (δ, 0) | 0.22 | 0.55 | 1.11 |
| weak-bluffer (0, −δ) | 0.08 | 0.19 | 0.38 |
| conditional (0, +δ) | 0.03 | 0.06 | 0.12 |

- **How the κ range was chosen:**
  - At κ = 0.125 every panel cost is ≤ 0.14, which is negligible.
  - At κ = 32 the panel-average cost (≈ 9.8) exceeds the per-fish encounter reward (≈ 7.7 R per generation; F0 is not counted).
  - Doubling steps put every mutant's pilot cost/benefit crossover inside the grid.

## Rare-mutant panel (n_mut = 2, i.e. 4% of N)
- M = 200 replicates per cell.
- The 113 cells unresolved at M = 200 got 800 more replicates (1000 total), as did the controls at their 39 grid points.
- **Caveat on the extra replication:** adding replicates only where results were unresolved is a form of optional stopping, which slightly favors reaching a call. The pre-extension calls are kept in `invasion_summary.csv` / `panel_classification.csv`.
- Extra replication resolved 71 of 113 unresolved cells: 56 became invasion-supported and 15 resistant. No call made at M = 200 changed.

**Whole-panel classification** (simultaneous intervals; `panel_classification_refined.csv`):

| κ \ C_fight | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.25 | 1.5 | 2 | 2.5 | 3 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 – 1 | INV | INV | INV | INV | INV | INV | INV | INV | INV | INV |
| 2 | ? | ? | ? | INV | INV | INV | INV | INV | INV | INV |
| 4 | RES | RES | RES | RES | ? | INV | INV | INV | INV | INV |
| 8 | RES | RES | RES | RES | RES | RES | RES | ? | INV | INV |
| 16, 32 | RES | RES | RES | RES | RES | RES | RES | RES | RES | RES |

Here "RES" means resistant to the *tested expressed mutants*, not to every possible genotype.

**Per-mutant pattern** (`invasion_summary_refined.csv`; heatmaps in `invasion_heatmaps.png`):
- **Costless deceit (κ = 0) invades at every fight cost, and the gain grows with C_fight.** Combat cost does not protect honesty under fixed receivers. It makes bluffing *more* profitable, because a bluff lets the bluffer avoid costlier fights.
  - Matched s_mut for flat δ = 1: +0.07 at C = 0, +0.31 at C = 1.5, +0.97 at C = 3.
  - Conditional signalers gain essentially nothing when fights are nearly free (at most +0.001 at C = 0). At κ = 0 they need C ≥ 0.25 (δ = 0.5, 1) or C ≥ 0.5 (δ = 0.2) to invade.
- **As κ rises, weak-bluffers are suppressed first and conditional signalers last.**
  - At κ = 4: every weak-bluffer is resistant at every C; flat bluffers still invade at C ≥ 2; conditional signalers invade at C ≥ 1.25–1.5.
  - At κ = 8: only conditional signalers (all three δ) still invade, at C ≥ 2.5.
  - At κ ≥ 16: every panel mutant is resisted at every C.
- **Why the order:** the strength-dependent cost κ d/s is the selective force making deceit strength-dependent. This is the handicap-style pattern of research question 3. It is evidence about initial invasion only, not a demonstrated stable mechanism.
- **The boundary moves with fight cost.** The κ needed for whole-panel resistance is about 4 for C ≤ 0.75 and 8 for C = 1–1.5. For C ≥ 2 it lies between 8 and 16; C = 2 is still unresolved at κ = 8.

## Joint intercept/slope search (n_mut = 1, M = 200)
- **Points:** (C, κ) = (1.5, 0) costless default; (0.5, 2), (1.5, 4), (3, 8) apparent panel boundaries; (1.5, 16) resistant default.
- **Strategy set:** a, b ∈ {−0.5, −0.2, 0, 0.2, 0.5}.
- **Expansion rule:** if the best *expressed* strategy sat on the edge, ±(2 × extent) was added, up to twice: first to ±1, then to ±2.
- **Multiple testing:** simultaneous intervals are Bonferroni across all non-control combos at a point, never-expressed ones included, which is conservative.
- Full log in `search_expansions.csv`; results in `search_summary.csv`.

| Point | Strategies (never expressed) | 95% calls | Simultaneous: invade / resist | Best expressed strategy |
| :--- | :--- | :--- | :--- | :--- |
| C = 1.5, κ = 0 | 80 (16) | 56 inv, 8 unres. | 49 / 0 | a = +2, b = −0.5: +0.60 [+0.54, +0.66]. Still on the edge after 2 expansions; gain rises with intercept throughout the tested range |
| C = 0.5, κ = 2 | 24 (4) | 2 res, 18 unres. | 0 / 0 | ≈ 0 (barely-expressed strategies); no invader found |
| C = 1.5, κ = 4 | 80 (16) | 2 inv, 37 res, 25 unres. | 0 / 26 | a = +0.2, b = +1: +0.017 [−0.005, +0.039]; interior after expansion |
| C = 3, κ = 8 | 80 (16) | 3 inv, 40 res, 21 unres. | 0 / 35 | a = +0.2, b = +1: +0.060 [−0.014, +0.135]; interior after expansion |
| C = 1.5, κ = 16 | 24 (4) | 16 res, 4 unres. | 0 / 16 | ≈ 0 (barely-expressed strategies) |

- **Near the boundaries, the best candidates are positive-slope strategies** (b = +1 or +2, intercept ≤ +0.2). Those express color mostly in strong fish and so pay little of the κ d/s cost. The panel showed the same thing.
- **The few 95% "invasion-supported" calls at (1.5, 4) and (3, 8) do not survive simultaneous intervals.** With 64 expressed strategies, 2–3 such calls are about what chance alone produces.
- **Unresolved points stay unresolved.** At (0.5, 2) the best strategies are those that barely express any color. More replication or a finer strategy grid would be needed to settle them.

## Identical-mutant sanity check (`control_batches.csv`)
- **Setup:** the identical mutant (δ = 0, n_mut = 2) at the default point. 10 independent batches of 2000 replicates, on replicate indices 1000–20999, disjoint from the grid's.
- **Batch results:** all 10 batch CIs include zero. Batch means range from −0.003 to +0.010.
- **Pooled result:** +0.0042 [+0.0005, +0.0079], which just excludes zero.
- **Independent check:** a separate 20,000-replicate run with another seed found no advantage: +0.0013 [−0.0024, +0.0050], p = 0.49. Per-slot relative fitness showed no slot effect across all 50 slots (ANOVA p = 0.22). That run was ad hoc, but it reproduces with `invasion_assay(PILOT, 0, 0, 2, 31337, range(20000))`.
- **Code review:** pair sampling, roles, win draws and Elo updates are symmetric in agent index.
- **Reading:** the pooled interval most likely reflects the nominal 5% error rate, not a systematic advantage.
- **Why classifications are unaffected:** they use the matched effect, which subtracts the control in the same slots, strengths and replicate. Any slot effect cancels.

## Limits of these results
- This is a one-generation assay at one mutant frequency (4%, or 2% in the search), with fixed receivers. It estimates initial selection on rare mutants, not fixation probability or unrestricted evolutionary stability.
- Resistance is claimed only against the tested strategy set.
- At κ = 0 the most profitable deceit lies beyond the searched range (a > 2).

## Files
| File | Contents |
| :--- | :--- |
| `manifest.json` | Config, grids, panel, search set, seeds, stream mapping, code and software versions |
| `invasion_summary.csv` / `panel_classification.csv` | Panel results at M = 200, before extra replication |
| `invasion_summary_refined.csv` / `panel_classification_refined.csv` | After selective replication (used above) |
| `invasion_heatmaps.png` | Matched s_mut per panel mutant over (C, κ), with per-mutant calls |
| `search_summary.csv`, `search_expansions.csv` | Joint search results and expansion log |
| `control_batches.csv` | Identical-mutant batches and pooled estimate |
| `*_replicates.csv` | Replicate-level rows (git-ignored; regenerate with the command above) |
