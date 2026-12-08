# Bluffing Fish: honesty and deceit in cichlid hierarchies

An agent-based model of how color signals stay honest (or stop being honest) in cichlid dominance hierarchies.

Cichlids settle many contests with color instead of combat. A fish that sees a brighter, stronger-looking rival can back down, and both fish skip a costly fight. That only works while color tracks strength. If a weak fish can fake bright color, bluffing pays, more fish bluff, and color stops carrying information. This project simulates that tension over many generations and asks what it takes to keep the signal honest.

The full specification is in [cichlid_signaling_abm_plan.md](cichlid_signaling_abm_plan.md). The written report is in [report/](report/).

## Status

Milestones 0 through 4 of the plan are done. Phase 2 (eavesdropping) and Phase 3 (receiver co-evolution) are not started.

| Milestone | What it covers | Status | Results |
| :--- | :--- | :--- | :--- |
| 0 | Archive the earlier notebooks | Done | [archive/](archive/) |
| 1 | Core engine, metrics, run records, unit tests | Done | [tests/](tests/) |
| 2 | Pilot calibration and baseline verification | Done | [results/milestone2/](results/milestone2/README.md) |
| 3 | Rare-mutant invasion tests | Done | [results/milestone3/](results/milestone3/README.md) |
| 4 | Deceit evolution and the (fight cost, deceit cost) sweep | Done | [results/milestone4/](results/milestone4/README.md) |
| 5 | Eavesdropping bystanders | Not started | |
| 6 | Evolving receiver trust | Not started | |

## Research questions

1. With receivers that always read color the same way, which sender mutations can invade an honest population when fights are costly?
2. When deceit costs nothing, how does the short-term payoff of bluffing play out as invasion, signal inflation, and long-run population outcomes?
3. Does a deceit cost that falls harder on weak fish suppress bluffing and restore honesty, possibly by making deceit itself track strength (handicap-style honesty)?
4. (Phase 3) If receivers can evolve how much they trust color, does the population settle on honest signaling or cycle between bluffing and skepticism?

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

## Results so far

All results below assume fixed receivers, N = 50, and mutation σ_m = 0.05. Each milestone README gives intervals, replicate counts, and caveats.

**Honest signaling helps (Milestone 2):** At the default fight cost (C_fight = 1.5), reading color cuts the fight rate from 0.245 to 0.219, cuts wrong flees from 0.434 to 0.357, and raises mean net fitness from 10.14 to 11.17. The benefit holds under every sensitivity variant tested, and it grows with fight decisiveness, encounters per generation, and fight cost. These numbers reproduce the earlier pilot.

**Costless bluffing invades at every fight cost (Milestone 3):** With κ = 0, every tested bluffer invades an honest population, and costlier fights make bluffing more profitable, not less, because a bluff lets the bluffer avoid those fights. As κ rises, weak-fish bluffers are suppressed first and strength-scaled signalers last. For κ ≥ 16, every tested mutant is resisted at every fight cost.

**Without a deceit cost, inflation never stops (Milestone 4):** Under κ = 0, mean deceit is still rising at generation 1000 from every starting point. Displays lose their rank information and can even invert (ρ_display down to −0.30). Fish back down from each other more and more, and resource acquisition falls to 0.07 to 0.31. The population ends up worse off while selection within it keeps favoring the bluffers.

**A moderate deceit cost with costly fights produces a strength-scaled signal (Milestone 4):** At C_fight = 3 and κ = 4, deceit plateaus, its slope evolves to about b = 2, and displayed color ranks fish by strength better than earned color alone (ρ_display 0.91 against 0.69 under honest signaling). This matches the handicap-style pattern in question 3, but only as an outcome observed under fixed receivers. It is not yet shown to be a stable mechanism.

Main limits: only eight sweep points were run past generation 100, only two were labelled approximately stationary, and resistance is claimed only against the strategies that were tested.

## Requirements

Python 3.9 or later with:

- numpy
- scipy
- pandas
- pyarrow (for the Parquet time series)
- matplotlib (for the heatmaps)

```bash
pip install numpy scipy pandas pyarrow matplotlib
```

## Usage

Run the tests:

```bash
python3 -m unittest discover tests
```

Regenerate each milestone's results. Times are for 8 cores.

```bash
python3 experiments.py m2      # Milestone 2 baselines and sensitivity, about 85 s
python3 experiments.py m3      # Milestone 3 invasion tests, about 9 min
python3 experiments.py m4      # Milestone 4 sweep, neutral and honest references, about 6 min
python3 experiments.py m4ext   # Milestone 4 extended horizons (G = 1000), about 15 min
```

With no argument, `experiments.py` runs Milestone 2. Each run writes a `manifest.json` with the full config, seeds, random-stream mapping, git commit, and package versions. Identical seeds and configs give bitwise-identical output. Replicate-level CSV and Parquet files are git-ignored, so regenerate them with the commands above.

## Project layout

```text
cichlid_abm/
├── cichlid_signaling_abm_plan.md  # Model specification and milestone plan
├── config.py         # SimConfig dataclass with JSON round-trip
├── model.py          # Simulation engine: encounters, Elo updates, deceit, reproduction
├── metrics.py        # Per-generation metrics, NaN-guarded
├── experiments.py    # Regimes, invasion assays, sweeps, milestone drivers
├── analysis.py       # Aggregation across replicates, tables, heatmaps
├── tests/
│   ├── test_mechanics.py  # Decision rule, payoffs, Elo, deceit phenotype, selection
│   └── test_repro.py      # Seed determinism and serialization
├── results/
│   ├── milestone2/   # Baselines, calibration, sensitivity, neutral drift
│   ├── milestone3/   # Invasion tables, heatmaps, joint strategy search
│   └── milestone4/   # Phase-diagram sweep and extended-horizon runs
├── report/           # LaTeX project report and generated tables
└── archive/          # Earlier notebooks, kept for reference and never imported
```

## Roadmap

- **Milestone 5:** let k ∈ {0, 2, 5, 10} bystanders watch fights and update their rank memory, at points near the invasion boundaries.
- **Milestone 6:** make receiver color sensitivity heritable and test whether populations keep informative signaling, stop attending to color, or cycle. Before implementing this, the plan requires deciding whether evolving sensitivity to the whole color difference is the right model or whether trust should apply only to the opponent's display.
- Add replicates (roughly 2 to 3 times M = 30) at the three extended points that are currently unresolved.

## References

- Lachmann, M., Szamado, S. & Bergstrom, C. T. (2001). Cost and conflict in animal signals and human language. [PubMed](https://pubmed.ncbi.nlm.nih.gov/11687618/)
