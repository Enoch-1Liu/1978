# Solving 1978: A Quantitative Study of Card Equity, Markov Tax Economies, and Strategic Play

A simulation, statistical analysis, and reinforcement learning framework for **1978**, a shedding-type card game featuring a non-standard rank hierarchy, draw-order dynamics, and a multi-game loser-to-winner card-trading economy.

## Overview

**1978** is played with a standard 54-card deck (52 cards + Black & White Joker + Colored Joker) where the card hierarchy is reordered so that `1` (Ace), `9`, `7`, and `8` sit at the very top:

$$\text{2} < \text{3} < \text{4} < \text{5} < \text{6} < \text{10} < \text{J} < \text{Q} < \text{K} < \text{B/W Joker} < \text{Colored Joker} < \text{8} < \text{7} < \text{9} < \text{A}$$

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
1978/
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
│   ├── card_equity.ipynb  # Card power values & positional equity
│   ├── bot_arena.ipynb    # Elo ratings & strategy comparisons
│   ├── markov_tax.ipynb   # Transition matrices & fake-turn ablation
│   └── rule_sweep.ipynb   # Balance metrics & skill-vs-luck analysis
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

# Part 2

# Solving 1978: A Quantitative Study of Card Equity, Markov Tax Economies, and RL Strategy

A full-stack quantitative analysis of **1978**, a shedding-type card game featuring a non-standard 15-tier rank hierarchy, clockwise refill draws, a loser-to-winner card-tax economy, and a "fake turn" tax-reduction mechanic.

Using a custom headless Python simulation engine (**5,144 games/sec**), this project investigates four pillars:
1. **Card Power & Positional Equity** (Monte Carlo + Streaming Ridge-OLS across 25,000 games)
2. **Multi-Game Markov Tax Economy** (60,000 consecutive match games, eigenvalues, MFPT, and Fake-Turn ablation)
3. **Optimal Strategy & Bot Arena** (5 heuristic archetypes + a **MaskablePPO** self-play RL agent)
4. **Game Balance & Rule-Tweaking Sensitivity** (12-variant controlled sweep & player-count scaling)

---

## Game Rules Summary

* **Deck & 15-Tier Hierarchy (Weakest → Strongest):**
  `2 < 3 < 4 < 5 < 6 < 10 < J < Q < K < BW_JOKER < C_JOKER < 8 < 7 < 9 < A` (54 cards)
* **Core Loop:** Players start with 5 cards and play singles, pairs, triplets, or quadruplets of matching rank. Covering requires strictly higher rank and identical multiplicity; players may pass voluntarily.
* **Clockwise Refill:** When a round ends, players refill up to 5 cards in seating order starting from the round winner until the draw pile is exhausted.
* **Shedding, Fake Turn & Card Tax:** Once the deck hits 0, players shed cards until one loser remains. If the loser can cover the 2nd-to-last player's final play, they take one **"fake turn"** to dump cards and reduce their remaining hand. Before the next game, the loser surrenders their highest-ranked cards equal to their remaining hand size to the winner, who returns an equal number of cards of their choice.

See [`RULES.md`](RULES.md) for the complete edge-case specification.

---

## Executive Summary of Findings

1. **Tempo Locks Beat Low Pairs (`Single_A` crushes `Pair_2` by +43.1 pp):** Controlling for hand size in the endgame, a `Single_A` adds **+32.60 pp** to game win probability while a `Pair_2` is a **-10.48 pp** liability. The endgame break-even floor is **`Single_9` (+4.10 pp)**—every card and combo ranked `7` or below carries negative marginal equity.
2. **The Deck Cliff & Seating Bias (+11.8 pp swing):** On the exact round the draw pile empties, the round winner (`d=0`, 30.19% win rate) and the seat immediately clockwise (`d=1`, 29.02% win rate) heavily outperform the last seat to draw (`d=3`, 18.40% win rate, short-drawn to 4.11 cards). Even on Round 1 with equal 5-card hands, leading first grants a **+4.56 pp** pure first-mover edge.
3. **75% of the Snowball Is Card Tax, 25% Is Lead Advantage:** Under standard rules, the previous winner repeats **37.36%** of the time (+12.36 pp over 25% parity) with Markov stickiness **`|λ₂| = 0.214`** (vs. `0.043` with trading disabled). Enabling the **Fake Turn** triggers in **27.5%** of games, cutting average tax from `1.92` to `1.61` cards and lowering repeat-loser risk by **1.93 pp**.
4. **MaskablePPO Independently Discovers the Exact Mathematical Cutoff (+100 Elo):** Trained via curriculum + self-play for 200,000 steps, `MaskablePPO` hits **1650.0 Elo** (**45.9%** mixed Arena win rate, **50.2%** vs. 3× `EndgameHoarder`). Policy inspection reveals a razor-sharp step function: it plays `BW_JOKER` through `7` aggressively while the deck is alive (0–6% pass rate) and hoards exclusively **`9` (89.3% pass)** and **`A` (98.4% pass)**—matching Pillar 1's exact break-even line.
5. **Standard 4-Player (`Hand=5`) Is on the Pareto Frontier:** `Hand=5` captures **98%** of `Hand=7`'s skill ceiling (`0.742` vs. `0.755`) with **42% less** hierarchy stickiness (`0.207` vs. `0.357`). Removing voluntary passing (`Forced Cover`) is the single largest skill killer (**-0.158** Skill Index), whereas **`Pass Locks Out Round`** is the strictest design upgrade (**+0.025** Skill Index, **-9.4** turns/game, zero stickiness penalty).

---

## Pillar 1: Card Power & Positional Equity (`outputs/phase3/`)

Simulated across **25,000 mirror matches** (4× `EndgameHoarder`) using a streaming Ridge-OLS estimator controlling for hand size and seat distance.

### Marginal Game Win-Rate Lift (pp) by Game Phase

| Combo | Early (`deck ≥ 18`) | Mid (`1–17`) | Endgame (`deck = 0`) | Endgame Raw Win% |
| :--- | :---: | :---: | :---: | :---: |
| `Trip_A` | — | — | **+74.63** | 99.5% |
| `Pair_A` | +29.69 | +36.58 | **+72.72** | 89.2% |
| `Single_A` | +10.57 | +12.82 | **+32.60** | 45.1% |
| `Single_9` | — | — | **+4.10** | 22.1% |
| `Trip_7` | — | — | **-2.56** | 19.6% |
| `Pair_2` | -10.61 | -9.86 | **-10.48** | — |

### Seat-Position & Deck-Cliff Win Rates (`d=0` = Round Leader)

| Context | `d=0` (Leader) | `d=1` (+1 CW) | `d=2` (+2 CW) | `d=3` (+3 CW) |
| :--- | :---: | :---: | :---: | :---: |
| **Round 1 (Pure First-Mover)** | **27.73%** | 25.19% | 23.92% | 23.17% |
| **Deck Cliff (Final Refill)** | **30.19%** *(4.83 cards)* | **29.02%** *(4.65)* | 22.40% *(4.40)* | **18.40%** *(4.11)* |

*Visuals:* `outputs/phase3/card_equity_heatmap.png`, `pair2_vs_ace_by_phase.png`, `seat_position_curve.png`

---

## Pillar 2: Multi-Game Markov Tax Economy (`outputs/phase4/`)

Simulated across **60,000 games** (400 matches × 50 consecutive games × 3 regimes) under matched seeds.

| Regime | Avg Tax | Fake Turn% | `P(1→1)` | `P(4→4)` | `P(4→1)` | Stickiness `\|λ₂\|` | `MFPT(4→1)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard (Fake Turn ON)** | **1.613** | 27.52% | 37.36% | 35.76% | 16.10% | **0.214** | 5.08 games |
| **No Fake Turn (OFF)** | 1.923 | 0.00% | 38.20% | 37.69% | 15.08% | 0.238 | 5.21 games |
| **Control (No Trade, Lead Only)** | 1.571 | 27.24% | 28.13% | 26.53% | 23.87% | **0.043** | 4.18 games |

* **Inverted-U Tax Dose-Response:** Repeat-winner probability peaks at a 2-card tax (`40.90%`, `P(4→4) = 39.36%`) and recedes at extreme 4–5 card taxes (`30.67%` at tax=5), where surrendering an entire hand creates high-variance reshuffles.

*Visuals:* `outputs/phase4/markov_transition_heatmaps.png`, `tax_distribution_and_snowball.png`, `streak_survival_curves.png`

---

## Pillar 3: Bot Arena & MaskablePPO RL Agent (`outputs/phase5/`)

4,000-game randomized-seating Arena benchmark comparing five heuristic archetypes against a 200k-step `MaskablePPO` agent (62-dim observation space, exact 55-action legal-move masking, curriculum → self-play league).

| Rank | Agent | Elo | Win% | Loss% | Avg Pos | Avg Tax |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **MaskablePPO** | **1650.0** | **45.9%** | **11.6%** | **1.93** | **1.48** |
| 2 | `EndgameHoarder` | 1550.2 | 36.4% | 12.9% | 2.11 | 1.51 |
| 3 | `GreedyBot` | 1531.8 | 25.3% | 17.1% | 2.38 | 1.66 |
| 4 | `CardCounter` | 1520.5 | 22.0% | 20.3% | 2.45 | 1.91 |
| 5 | `ComboPreserver` | 1477.8 | 17.8% | 27.2% | 2.67 | 2.31 |
| 6 | `RandomBot` | 1269.6 | 2.0% | 61.6% | 3.48 | 2.31 |

* **Learned Policy Discipline:** In mid-game (`deck > 0`), `MaskablePPO` refuses to split pairs/trips **87.7%** of the time, dropping to **10.5%** once shedding begins (`deck = 0`).

*Visuals:* `outputs/phase5/ppo_learning_curve.png`, `ppo_pass_policy_by_rank.png`

---

## Pillar 4: Rule-Tweaking & Skill-vs-Luck Sweep (`outputs/phase6/`)

Normalized **Skill Index** $= \frac{W - 1/N}{1 - 1/N} \in [0, 1]$ measuring 1 `EndgameHoarder` vs. $N-1$ `RandomBot`s.

| Variant | Skill Index | `ΔSkillIdx` | Stickiness `\|λ₂\|` | `P(N→N)` | Avg Turns | `MFPT(N→1)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard (4P, Hand=5)** | **0.742** | — | **0.207** | 35.5% | 105.4 | 5.05 |
| `Pass Locks Out Round` | **0.767** | **+0.025** | 0.208 | 35.6% | **96.0** | 5.07 |
| `Hand Size = 7` | 0.755 | +0.013 | **0.357** | **42.2%** | 87.8 | 6.38 |
| `Trading OFF` | 0.752 | +0.010 | **0.063** | **27.5%** | 104.2 | 4.25 |
| `Reverse Draw Order` | 0.750 | +0.008 | 0.229 | 37.3% | 104.7 | 5.15 |
| `No Jokers (52-card)` | 0.732 | -0.010 | 0.227 | 37.4% | 97.8 | 5.14 |
| `Fake Turn OFF` | 0.717 | -0.025 | 0.243 | 37.4% | 105.5 | 5.30 |
| `Hand Size = 3` | 0.602 | -0.140 | 0.077 | 30.5% | 117.6 | 4.33 |
| `Forced Cover (Deck > 0)` | **0.584** | **-0.158** | 0.247 | 36.8% | 90.2 | 5.36 |
| **3 Players** | **0.841** | — | **0.122** | 38.5% | 95.3 | 3.42 |
| **5 Players** | 0.604 | — | 0.242 | 32.2% | 114.0 | 6.54 |
| **6 Players** | **0.533** | — | **0.258** | 30.5% | 123.2 | **8.12** |

*Visuals:* `outputs/phase6/skill_vs_stickiness_map.png`, `rule_tweak_deltas.png`, `player_count_scaling.png`

---

## Repository Structure & Quickstart

```text
1978-quant-project/
├── RULES.md                    # Formalized rules & edge-case spec
├── engine/
│   ├── rules_config.py         # 15-tier hierarchy & experiment toggles
│   └── game.py                 # 5,100+ games/sec headless state machine
├── agents/
│   ├── base.py                 # BaseAgent interface
│   ├── heuristics.py           # Random, Greedy, ComboPreserver, EndgameHoarder, CardCounter
│   ├── arena.py                # Randomized-seating Elo tournament runner
│   ├── rl_env.py               # Gymnasium env with exact 55-action legal masking
│   └── rl_agent.py             # MaskablePPO training, Arena eval & policy inspection
├── analysis/
│   ├── card_equity.py          # Pillar 1: Streaming Ridge-OLS card & seat equity
│   ├── markov_tax.py           # Pillar 2: Markov transition matrices & Fake-Turn ablation
│   └── rule_sweep.py           # Pillar 4: 12-variant rule & player-count sweep
├── tests/                      # Full pytest suite (Phases 1–6)
└── outputs/                    # Reproducible CSVs, PNG charts & trained PPO weights