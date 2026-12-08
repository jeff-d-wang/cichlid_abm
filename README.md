# Bluffing Fish: honesty and deceit in cichlid hierarchies

An agent-based model of how color signals stay honest (or stop being honest) in cichlid dominance hierarchies.

Cichlids settle many contests with color instead of combat. A fish that sees a brighter, stronger-looking rival can back down, and both fish skip a costly fight. That only works while color tracks strength. If a weak fish can fake bright color, bluffing pays, more fish bluff, and color stops carrying information. This project simulates that tension over many generations and asks what it takes to keep the signal honest.

The full specification is in [cichlid_signaling_abm_plan.md](cichlid_signaling_abm_plan.md). The written report is in [report/](report/).

## Results

Every analysis in the plan has been run, plus an extension beyond it (reserve dependence) and a robustness check (within-generation death). Each folder under `results/` holds one experiment and a README with its design, findings, intervals and caveats.

| Folder | Question it tests |
| :--- | :--- |
| [results/baseline_calibration/](results/baseline_calibration/README.md) | Does honest color signaling help, and is the pilot calibration sound? Baselines, sensitivity variants, neutral drift |
| [results/invasion/](results/invasion/README.md) | Can rare deceptive mutants invade an honest population, across fight cost and deceit cost? |
| [results/deceit_sweep/](results/deceit_sweep/README.md) | How does deceit evolve from honesty across the (fight cost, deceit cost) grid? Long-horizon runs in `long_horizons/` |
| [results/eavesdropping/](results/eavesdropping/README.md) | Does letting bystanders learn from others' fights change deceit evolution? |
| [results/receiver_coevolution/](results/receiver_coevolution/README.md) | Does honest signaling survive when receivers' color sensitivity also evolves? |
| [results/reserve_dependence/](results/reserve_dependence/README.md) | Does deciding to fight by your own remaining reserves change deceit evolution? |
| [results/within_generation_death/](results/within_generation_death/README.md) | Do the high-fight-cost results survive if depleted fish die mid-generation? (robustness check) |

The engine, metrics and unit tests are in the repository root and [tests/](tests/). Earlier notebooks are in [archive/](archive/).

## Research questions

1. With receivers that always read color the same way, which sender mutations can invade an honest population when fights are costly?
2. When deceit costs nothing, how does the short-term payoff of bluffing play out as invasion, signal inflation, and long-run population outcomes?
3. Does a deceit cost that falls harder on weak fish suppress bluffing and restore honesty, possibly by making deceit itself track strength (handicap-style honesty)?
4. (Phase 3) If receivers can evolve how strongly they respond to color, does the population settle on honest signaling or cycle between bluffing and skepticism?

## The model

Each generation, a population of N = 50 fish plays T = 500 pairwise encounters.

- Every fish gets a hidden strength, drawn fresh each generation from LogNormal(0, 0.5).
- Every fish carries a heritable deceit genotype (a, b). Its expressed deceit is d = max(0, a + b ln s), so `a` is a flat bluff and `b` sets how deceit scales with strength. Negative `b` means weak fish bluff harder; positive `b` means strong fish add more color.
- A fish's displayed color is its earned color plus its deceit.
- In each encounter, both fish decide at the same time whether to fight or flee. The decision is a logistic function of their own earned color against the opponent's displayed color, plus their memory of the opponent's rank (Elo-style).
  - Both fight: the stronger fish usually wins. The winner takes the resource and gains color, the loser loses color, and both pay the fight cost C_fight.
  - One fights, one flees: the fighter takes the resource unopposed.
  - Both flee: nobody gets anything.
- At the end of a generation, each fish pays a deceit cost of κd/s, which is steeper for weak fish. Parents are then sampled in proportion to net fitness, and offspring inherit (a, b) with small Gaussian mutations.

The plan defines five regimes: no signaling (1), honest signaling (2), rare-mutant invasion (3), costless deceit (4), and costly deceit swept over C_fight and κ (5).

Three extensions and one robustness switch build on this base model:

- **Eavesdropping (Phase 2):** after every fight or one-sided flee, k bystanders apply the same Elo update to their own memory of the two fish. Standoffs where both flee are not observed.
- **Receiver co-evolution (Phase 3):** each fish's weight on the color difference becomes heritable, β1 = max(0, θ), with θ mutating alongside (a, b). Because β1 weights the whole difference between own earned color and the opponent's display, it models color sensitivity rather than trust in the opponent specifically.
- **Reserve dependence:** each fish adds β3·(F_i − F0)/F0 to its fight decision, where F_i is its fitness so far this generation. With β3 > 0, fish drained by fight costs back down more and fish that have gained reserves fight more.
- **Within-generation death (robustness switch, off by default):** a fish whose running F reaches 0 sits out the rest of the generation. Under the default fitness floor it would already leave no offspring, so death only removes fish that would have recovered and the encounters a depleted fish still has.

## Findings

All results use N = 50 and mutation σ_m = 0.05, with fixed receivers unless stated. Each results README gives intervals, replicate counts, and caveats.

**Honest signaling helps (baseline calibration):** At the default fight cost (C_fight = 1.5), reading color cuts the fight rate from 0.245 to 0.219, cuts wrong flees from 0.434 to 0.357, and raises mean net fitness from 10.14 to 11.17. The benefit holds under every sensitivity variant tested, and it grows with fight decisiveness, encounters per generation, and fight cost. These numbers reproduce the earlier pilot.

**Costless bluffing invades at every fight cost (invasion):** With κ = 0, every tested bluffer invades an honest population, and costlier fights make bluffing more profitable, not less, because a bluff lets the bluffer avoid those fights. As κ rises, weak-fish bluffers are suppressed first and strength-scaled signalers last. For κ ≥ 16, every tested mutant is resisted at every fight cost.

**Without a deceit cost, inflation never stops (deceit sweep):** Under κ = 0, mean deceit is still rising at generation 1000 from every starting point. Displays lose their rank information and can even invert (ρ_display down to −0.30). Fish back down from each other more and more, and resource acquisition falls to 0.07 to 0.31. The population ends up worse off while selection within it keeps favoring the bluffers.

**A moderate deceit cost with costly fights produces a strength-scaled signal (deceit sweep):** At C_fight = 3 and κ = 4, deceit plateaus, its slope evolves to about b = 2, and displayed color ranks fish by strength better than earned color alone (ρ_display 0.91 against 0.69 under honest signaling). This matches the handicap-style pattern in question 3, but only as an outcome observed under fixed receivers. It is not yet shown to be a stable mechanism.

**Eavesdropping changes behavior slightly but not deceit (eavesdropping):** With up to 10 bystanders per resolved encounter, fish make slightly fewer mistaken retreats and mean net fitness rises by about 1.8%, but at the four boundary points tested, deceit, its strength dependence, and display honesty do not detectably change. The strength-scaled outcome at C_fight = 3, κ = 4 holds at every k.

**When receivers evolve, costless deceit makes them stop reading color (receiver co-evolution):** At the default fight cost with κ = 0, color sensitivity is lost (91% of fish at β1 = 0) and fights return. At C_fight = 3, κ = 4, receivers instead become more sensitive (β̄1 ≈ 2.2) and displays stay informative. No point shows recurrent oscillation within 1000 generations.

**Rationing fights by reserves protects weak fish but is no brake on deceit (reserve dependence):** At C_fight = 3, κ = 4, fish that back down when depleted almost never end at zero fitness (6.7% → 0.5% at β3 = 4), and the strength-scaled signal is unchanged. At C_fight = 1.5, κ = 1, deceit instead rises with β3 (+0.60 at β3 = 4), and at κ = 0 inflation continues at every β3.

**Letting depleted fish die changes no conclusion (within-generation death):** At C_fight = 3, death removes up to 1 in 6 encounters but changes no invasion class, outcome axis or dynamics label. It trims bluffers' invasion advantage by a few percent, and the strength-scaled signal at C_fight = 3, κ = 4 survives unchanged. At C_fight = 1.5 fewer than 1 fish in 500 ever reaches zero, so death is nearly inert there.

Main limits:
- Only eight sweep points were run past generation 100, and only two of them were labelled approximately stationary.
- Resistance is claimed only against the sender strategies that were tested. No receiver mutants or joint sender/receiver mutants were tested for invasion, so the strength-scaled state at C_fight = 3, κ = 4 is an observed outcome, not a proven stable one.
- Eavesdropping, receiver co-evolution and reserve dependence were each run at four (C_fight, κ) points with N = 50 and M = 30 replicates.

## Requirements

Python 3.9 or later with:

- numpy
- scipy
- pandas
- pyarrow (for the Parquet time series)
- matplotlib (for the heatmaps and report figures)

```bash
pip install numpy scipy pandas pyarrow matplotlib
```

Building the report also needs a LaTeX distribution with `latexmk`.

## Usage

Run the tests:

```bash
python3 -m unittest discover tests
```

Regenerate a results folder; the argument names the folder it writes. Times are for 8 cores.

```bash
python3 experiments.py baseline_calibration   # baselines and sensitivity, about 85 s
python3 experiments.py invasion               # rare-mutant invasion tests, about 9 min
python3 experiments.py deceit_sweep           # sweep, neutral and honest references, about 6 min
python3 experiments.py long_horizons          # deceit_sweep/long_horizons (G = 1000), about 15 min
python3 experiments.py eavesdropping          # bystander ablation, about 35 min
python3 experiments.py receiver_coevolution   # evolving receivers, about 12 min
python3 experiments.py reserve_dependence     # reserve-dependent decisions, about 22 min
python3 experiments.py within_generation_death  # death vs fitness floor at high fight cost, about 15 min
python3 report/make_figures.py                # report figures, plus copies of the result heatmaps (needs every experiment above)
```

With no argument, `experiments.py` runs `baseline_calibration`. Each run writes a `manifest.json` with the full config, seeds, random-stream mapping, git commit, and package versions. Identical seeds and configs give bitwise-identical output. Replicate-level CSV and Parquet files are git-ignored, so regenerate them with the commands above.

Build the report (reads figures from `report/figures/`):

```bash
cd report && latexmk -pdf report.tex
```

## Project layout

```text
cichlid_abm/
├── cichlid_signaling_abm_plan.md  # Model specification and implementation plan
├── config.py         # SimConfig dataclass with JSON round-trip
├── model.py          # Simulation engine: encounters, Elo updates, deceit, reproduction
├── metrics.py        # Per-generation metrics, NaN-guarded
├── experiments.py    # Regimes, invasion assays, sweeps, experiment drivers
├── analysis.py       # Aggregation across replicates, tables, heatmaps
├── tests/
│   ├── test_mechanics.py  # Decision rule (incl. reserves), payoffs, Elo, bystanders, death, deceit, selection, receivers, analysis calls
│   └── test_repro.py      # Seed determinism and serialization
├── results/
│   ├── baseline_calibration/  # Baselines, calibration, sensitivity, neutral drift
│   ├── invasion/              # Invasion tables, heatmaps, joint strategy search
│   ├── deceit_sweep/          # Phase-diagram sweep; long_horizons/ for G = 1000 runs
│   ├── eavesdropping/         # Bystander-count ablation
│   ├── receiver_coevolution/  # Heritable receiver color sensitivity
│   ├── reserve_dependence/    # Fight decisions weighted by own reserves (β3 ablation)
│   └── within_generation_death/  # Death vs fitness floor at high fight cost (robustness check)
├── report/
│   ├── report.tex         # Project report (report.pdf is the built copy)
│   ├── make_figures.py    # Draws the report figures and copies the result heatmaps into figures/
│   ├── figures/           # Report figures
│   └── tables/            # LaTeX tables included by report.tex
└── archive/          # Earlier notebooks, kept for reference and never imported
```

## Roadmap

- Invasion tests of rare receiver mutants and joint sender/receiver mutants around the strength-scaled state at C_fight = 3, κ = 4, to test whether it is stable.
- Receivers with separate weights on their own record and on the rival's display, to model skepticism directly.
- Add replicates (roughly 2 to 3 times M = 30) at the three extended points that are currently unresolved.
- Eavesdropping with β2 = 0 or a stronger rank weight, to test whether bystander information matters when it does not duplicate color.
- Bystanders who discount what they observe or also learn from standoffs.
- A depletion-only reserve term, β3·min(0, F_i − F0)/F0, to separate caution in depleted fish from boldness in fish with surplus reserves.

## References

- Lachmann, M., Szamado, S. & Bergstrom, C. T. (2001). Cost and conflict in animal signals and human language. [PubMed](https://pubmed.ncbi.nlm.nih.gov/11687618/)
