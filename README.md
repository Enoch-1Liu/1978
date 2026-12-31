# Solving 1978: A Quantitative Study of Card Equity, Markov Tax Economies, and Strategic Play

A simulation, statistical analysis, and reinforcement learning framework for **1978**, a shedding-type card game featuring a non-standard rank hierarchy, draw-order dynamics, and a multi-game loser-to-winner card-trading economy.

## Overview

**1978** is played with a standard 54-card deck (52 cards + Black & White Joker + Colored Joker) where the card hierarchy is reordered so that `1` (Ace), `9`, `7`, and `8` sit at the very top:

$$\text{2} < \text{3} < \text{4} < \text{5} < \text{6} < \text{10} < \text{J} < \text{Q} < \text{K} < \text{B \& W Joker} < \text{Colored Joker} < \text{8} < \text{7} < \text{9} < \text{A}$$

While the core loop revolves around shedding cards via singles, pairs, triplets, and quadruplets, the game's most distinctive quantitative features are:
1. **Dynamic Refill & Positional Advantage:** Players refill to 5 cards at the end of each round starting with the round winner and proceeding in turn order, creating asymmetric information and hand-size advantages as the deck approaches exhaustion.
2. **The Multi-Game Tax Economy:** The overall loser must trade their best cards to the overall winner at the start of the next game.
3. **The "Fake Turn" Dampener:** On the final turn, if the loser can cover the second-to-last player's exit play, they may dump cards to reduce their tax burden.

## Research Pillars

This repository investigates **1978** across four quantitative dimensions:

1. **Card-Strength & Power Value Modeling:** Quantifying the marginal win-probability (equity) of every rank and combination (e.g., *Pair of 2s* vs. *Single Ace*) across Early, Mid, and Endgame phases, alongside seat-position advantage relative to the round winner.
2. **Multi-Game Markov Dynamics:** Modeling player ranks across consecutive games as a Markov chain to estimate the transition matrix $P_{ij}$, hierarchy "stickiness" ($\lambda_2$), and the exact dampening effect of the **fake turn** rule on losing streaks.
3. **Bot Arena & Optimal Strategy:** Benchmarking rule-based heuristic agents (`Random`, `Greedy`, `ComboPreserver`, `EndgameHoarder`, `CardCounter`) via round-robin Elo tournaments, and training a **MaskablePPO** reinforcement learning agent to discover optimal pass/play policies.
4. **Game Balance & Rule-Tweaking:** Conducting sensitivity sweeps over starting hand size, Joker inclusion, draw order, and player count to measure game length variance and the **skill-vs-luck ratio**.

## Repository Structure

```text
1978-quant-project/
├── README.md                 # Project overview and setup
├── RULES.md                  # Formalized ruleset and engine edge-case spec
├── PROJECT_OUTLINE.md        # Internal roadmap, architecture, and milestones
├── engine/
│   ├── game.py               # Headless state machine, deck, rounds, trading
│   ├── rules_config.py       # Configurable rule toggles for experiments
│   └── logger.py             # Event logging to Parquet/CSV
├── agents/
│   ├── base.py               # Abstract Agent interface
│   ├── heuristics.py         # Rule-based strategy bots
│   └── rl_agent.py           # Gymnasium wrapper & MaskablePPO training
├── analysis/
│   ├── 01_card_equity.ipynb  # Card power values & positional equity
│   ├── 02_bot_arena.ipynb    # Elo ratings & strategy comparisons
│   ├── 03_markov_tax.ipynb   # Transition matrices & fake-turn ablation
│   └── 04_rule_sweep.ipynb   # Balance metrics & skill-vs-luck analysis
└── tests/
    └── test_engine.py        # Unit tests for rules and edge cases
```

## Getting Started

### Prerequisites
* Python 3.10+
* Recommended libraries: `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `pytest`, `gymnasium`, `sb3-contrib`

### Installation
```bash
git clone https://github.com/<your-username>/1978.git
cd 1978
pip install -r requirements.txt
```

### Running Tests & Benchmarks
```bash
# Verify core engine rules and edge cases
pytest tests/

# Run a 10,000-game baseline simulation
python -m engine.benchmark --games 10000 --players 4 --seed 42
```
