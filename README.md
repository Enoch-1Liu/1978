# Solving 1978: A Quantitative Study of Card Equity, Markov Tax Economies, and Strategic Play

How much can you learn from a simple card game? Can you find optimal strategies, and how much do house-rules impact strategies? This project studies **1978**, a president-style shedding card game featuring a non-standard rank hierarchy, draw-order dynamics, and a multi-game loser-to-winner card-trading economy.

Check out the results [here](#Results) \
Check out optimal strategies [here](#Summary)

## Overview

**1978** is played with a standard 54-card deck (52 cards + Black & White Joker + Colored Joker) where the card hierarchy is reordered so that `1` (Ace), `9`, `7`, and `8` sit at the very top:

$$\text{2} < \text{3} < \text{4} < \text{5} < \text{6} < \text{10} < \text{J} < \text{Q} < \text{K} < \text{B/W Joker} < \text{Colored Joker} < \text{8} < \text{7} < \text{9} < \text{A}$$

See [`RULES.md`](RULES.md) for the complete rules outline.

While the core loop revolves around shedding cards via singles, pairs, triplets, and quadruplets, the game's most distinctive quantitative features are:
1. **Dynamic Refill & Positional Advantage:** Players refill to 5 cards at the end of each round starting with the round winner and proceeding in turn order, creating asymmetric information and hand-size advantages as the deck approaches exhaustion.
2. **The Multi-Game Tax Economy:** The overall loser must trade their best cards to the overall winner at the start of the next game.
3. **The "Fake Turn" Dampener:** On the final turn, if the loser can cover the second-to-last player's exit play, they may dump cards to reduce their tax burden.

## Research & Experimentation

This repository investigates **1978** across four experiments:

1. **Card-Strength & Positional Equity:** Quantifying the marginal win-probability (equity) of every rank and combination (e.g., *Pair of 2s* vs. *Single Ace*) across Early, Mid, and Endgame phases, alongside seat-position advantage relative to the round winner. Done with Monte Carlo and Ridge OLS (ridge regression) on 25,000 simulated games.
2. **Multi-Game Markov Tax Economy:** Modeling player ranks across consecutive games as a Markov chain to estimate the transition matrix $P_{ij}$, hierarchy "stickiness" ($\lambda_2$), and the exact dampening effect of the **fake turn** rule on losing streaks. Simulated using 60,000 games, eigenvalues, Mean First-Passage Time (MFPT), and fake-turn toggling.
3. **Bot Arena & Optimal Strategy:** Benchmarking rule-based heuristic agents (`Random`, `Greedy`, `ComboPreserver`, `EndgameHoarder`, `CardCounter`) via round-robin Elo tournaments, and training a **MaskablePPO** reinforcement learning agent to discover optimal pass/play policies.

**Bots in Bot Arena:**
- **RandomBot:** Picks uniformly at random from legal moves.
- **GreedyBot:** Always plays the lowest valid move, and never skips a turn if it can cover.
- **ComboPreserver:** Keeps any pairs/triplets/quads and avoids splitting them unless forced or near endgame.
- **EndgameHoarder:** Hoards high cards and sheds cheap cards to stay lean.
- **MaskablePPO:** Reinforcement learning agent trained on previous data from the bot arena.

4. **Game Balance & Rule-Tweaking:** Conducting sensitivity sweeps over starting hand size, Joker inclusion, draw order, and player count to measure game length variance and the **skill-vs-luck ratio**.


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

# Results
### Terms:
- `pp`: Percentage Points, total difference between two percentages.
- `d`: Seat Position/Distance, `d=0` is the person who won the previous round, `d=1` is the next player in order. For example, in **1978**, leading Round 1 gives a win rate of `27.73%`, a **+4.56pp** edge compared to seat 3 (`23.16%`).
- `P(i -> j)`: Transition Probability, the chance a player finishing rank `i` finishes rank `j` the next game. In a completely fair game, every cell is 25% (`P(1 -> 1)` = `P(1 -> 2)` = `P(1 -> 3)` ... = 0.25)
- `|λ₂|`: Second Largest Eigenvalue, Hierarchy Stickiness (snowballing), from `0` to `1`. `0.00` means every game is independent, `1.00` means the winner wins forever and the loser can never escape. Standard **1978** sits at `0.214`, a moderate but noticeable snowballing.
- `MFPT(n -> k)`: Mean First Passage Time, the average number of games it takes the `n`th place player to reach `k`th place, `k < n`. In a fair 4 player game, it takes **4.00** games, but with the card tax, it takes **5.08** games.
- `Skill Index`: Normalized Skill Ceiling, scales a strong bot's win rate `W` against `N-1` RandomBots on a `0` to `1` scale: `(W - 1/N) / (1 - 1/N)`. `0.00` indicates pure luck, `1.00` indicates pure deterministic skill. Standard **1978** sits at `0.742`.
- `CV`: Coefficient of Variation, standard deviation divided by mean $\sigma / \mu$ or game length. A low `CV` shows tightly placed game results. Standard **1978** almost always finishes within $\pm 7.5%$ of 105 turns with a `CV` of `0.075`.
- `Elo`: Relative Skill Rating, chess style with a starting rating of 1500. A +100 Elo gap translates to being ahead of the opponent roughly 64% of the time in 1-on-1 comparison (or roughly ~57-60% in a 4-player table).
- `Δ`: Change vs. Baseline, measuring change in `Skill Index`. A $\Delta$ of `-0.158` means a certain rule change lowered the `Skill Index` by `0.158` compared to standard rules.

### Experiment Results Summary:
1. **Tempo Locks Beat Low Pairs (`Single_A` crushes `Pair_2` by +43.1 percentage points (pp)):** Controlling for hand size in the endgame, a `Single_A` adds **+32.60 pp** to game win probability while a `Pair_2` is a **-10.48 pp** liability. The endgame break-even floor is **`Single_9` (+4.10 pp)**—every card and combo ranked `7` or below carries negative marginal equity.

2. **The Deck Cliff & Seating Bias (+11.8 pp swing):** On the exact round the draw pile empties, the round winner (`d=0`, 30.19% win rate) and the seat immediately clockwise (`d=1`, 29.02% win rate) heavily outperform the last seat to draw (`d=3`, 18.40% win rate, short-drawn to 4.11 cards). Even on Round 1 with equal 5-card hands, leading first grants a **+4.56 pp** pure first-mover edge.


3. **75% of the Snowball Is Card Tax, 25% Is Lead Advantage:** Under standard rules, the previous winner repeats **37.36%** of the time (+12.36 pp over 25% parity) with Markov stickiness **`|λ₂| = 0.214`** (vs. `0.043` with trading disabled). Enabling the **Fake Turn** triggers in **27.5%** of games, cutting average tax from `1.92` to `1.61` cards and lowering repeat-loser risk by **1.93 pp**.


4. **MaskablePPO Independently Discovers the Exact Mathematical Cutoff (+100 Elo):** Trained via curriculum + self-play for 200,000 steps, `MaskablePPO` hits **1650.0 Elo** (**45.9%** mixed Arena win rate, **50.2%** vs. 3× `EndgameHoarder`). Policy inspection reveals a razor-sharp step function: it plays `BW_JOKER` through `7` aggressively while the deck is alive (0–6% pass rate) and hoards exclusively **`9` (89.3% pass)** and **`A` (98.4% pass)**—matching Pillar 1's exact break-even line.


5. **Standard 4-Player (`Hand=5`) Is on the Pareto Frontier:** `Hand=5` captures **98%** of `Hand=7`'s skill ceiling (`0.742` vs. `0.755`) with **42% less** hierarchy stickiness (`0.207` vs. `0.357`). Removing voluntary passing (`Forced Cover`) is the single largest skill killer (**-0.158** Skill Index), whereas **`Pass Locks Out Round`** is the strictest design upgrade (**+0.025** Skill Index, **-9.4** turns/game, zero stickiness penalty).

---
# Data
## Experiment 1: Card Power & Positional Equity (`outputs/phase3/`)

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

*Visuals:* [`outputs/phase3/card_equity_heatmap.png`](outputs/phase3/card_equity_heatmap.png), [`pair2_vs_ace_by_phase.png`](pair2_vs_ace_by_phase.png), [`seat_position_curve.png`](seat_position_curve.png)

---

## Experiment 2: Multi-Game Markov Tax Economy (`outputs/phase4/`)

Simulated across **60,000 games** (400 matches × 50 consecutive games × 3 regimes) under matched seeds.

| Regime | Avg Tax | Fake Turn% | `P(1→1)` | `P(4→4)` | `P(4→1)` | Stickiness `\|λ₂\|` | `MFPT(4→1)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard (Fake Turn ON)** | **1.613** | 27.52% | 37.36% | 35.76% | 16.10% | **0.214** | 5.08 games |
| **No Fake Turn (OFF)** | 1.923 | 0.00% | 38.20% | 37.69% | 15.08% | 0.238 | 5.21 games |
| **Control (No Trade, Lead Only)** | 1.571 | 27.24% | 28.13% | 26.53% | 23.87% | **0.043** | 4.18 games |

* **Inverted-U Tax Dose-Response:** Repeat-winner probability peaks at a 2-card tax (`40.90%`, `P(4→4) = 39.36%`) and recedes at extreme 4–5 card taxes (`30.67%` at tax=5), where surrendering an entire hand creates high-variance reshuffles.

*Visuals:* [`outputs/phase4/markov_transition_heatmaps.png`](outputs/phase4/markov_transition_heatmaps.png), [`tax_distribution_and_snowball.png`](tax_distribution_and_snowball.png), [`streak_survival_curves.png`](streak_survival_curves.png)

---

## Experiment 3: Bot Arena & MaskablePPO RL Agent (`outputs/phase5/`)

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

*Visuals:* [`outputs/phase5/ppo_learning_curve.png`](outputs/phase5/ppo_learning_curve.png), [`ppo_pass_policy_by_rank.png`](ppo_pass_policy_by_rank.png)

---

## Experiment 4: Rule-Tweaking & Skill-vs-Luck Sweep (`outputs/phase6/`)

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

*Visuals:* [`outputs/phase6/skill_vs_stickiness_map.png`](outputs/phase6/skill_vs_stickiness_map.png), [`rule_tweak_deltas.png`](rule_tweak_deltas.png), [`player_count_scaling.png`](player_count_scaling.png)

## Reproduce the results!
Dependencies: \
```bash
pip install numpy pandas matplotlib pytest gymnasium stable-baselines3 sb3-contrib torch
```

Full test suite:
```bash
python -m pytest -s
```

Experiment 1 (Card Power & Positional Equity): 
```bash
python -m analysis.card_equity --games 25000
```

Experiment 2 (Multiple Game Markov Tax Economy): \
```bash
python -m analysis-markov_tax.py --matches 400 --match=len 50
```

Experiment 3 (Bot Arena, and training MaskablePPO to win everytime): \
```bash
python -m agents.rl_agent --timesteps 200000 --eval-interval 25000 --eval-games 500 --arena-games 4000
```

Experiment 4 (Rule Tweaking, Skill vs Luck): \
```bash
python -m analysis.rule_sweep.py --skill-games 2000 --fairness-games 2000 --matches 120 --match-len 40
```

### Optional Final Experiment: MaskablePPO Zero-Shot Generalization
If you also want to see how your trained 1650-Elo `MaskablePPO` generalizes zero-shot across the 4-player rule tweaks (especially `Forced Cover`, `Pass Locks Out Round`, and `Hand Size = 7`), run:

```bash
python -m analysis.rule_sweep --skill-games 1000 --fairness-games 1000 --matches 60 --match-len 30 --ppo-model outputs/phase5/maskable_ppo_1978.zip
```

### Zero-Shot Generalization: MaskablePPO Across Unseen 4P Rule Variants

Trained exclusively on standard 4-player (`Hand=5`) rules, `MaskablePPO` transfers surprisingly well zero-shot across unseen rule tweaks—even **outperforming `EndgameHoarder` by +0.039 Skill Index on `Hand Size = 3`** (`0.632` vs. `0.593`), where the heuristic's rigid Joker+ hoarding threshold becomes too restrictive.

| 4P Variant | Hoarder SkillIdx | PPO SkillIdx (Zero-Shot) | Δ (PPO − Hoarder) |
| :--- | :---: | :---: | :---: |
| Standard (4P, Hand=5) | 0.740 | 0.725 | -0.015 |
| `Hand Size = 3` | 0.593 | **0.632** | **+0.039** |
| `Hand Size = 7` | 0.751 | 0.699 | -0.052 |
| `No Jokers (52-card)` | 0.719 | 0.683 | -0.036 |
| `Forced Cover (Deck > 0)` | 0.593 | 0.568 | -0.025 |
| `Pass Locks Out Round` | 0.767 | **0.760** | -0.007 |
| `Reverse Draw Order` | 0.768 | 0.717 | -0.051 |
| `Fake Turn OFF` | 0.740 | **0.735** | -0.005 |
| `Trading OFF` | 0.747 | **0.731** | -0.016 |

## Summary
So what is the optimal strategy to playing this game?
1. **Hoarding High Cards Is Great:** having a single Ace during the endgame is +32.60pp above fair winning percentages. Furthermore, a single 9 is the last viable card (+4.10pp) -- since everyone will hoard good cards, anything below, even pairs or triplets, are liabilities (`Trip_7` has `-2.56pp`, `Pair_7` has `-4.43pp`!). Spend all those Jokers, 8s, and 7s to win rounds and cycle for those Aces and 9s. 
2. **Try to win rounds, or at least don't be before the person who wins the round:** after each round, hand refill starting from the round winner and go in the decided order (e.g., clockwise) instead of in order of highest card after the winner. As such, `d=3` gets short drawn (`4.11` average cards vs `4.83` for `d=0`). You might think that having less cards is better, especially for the endgame -- but it isn't! `d=3`'s win rate drops `11.8pp` below the leader, since missing that last draw denies their chance at Aces or 9s, which are vital for the endgame. Funnily enough, `d=1` gets to enjoy a 29.02% win rate (`+4.02pp`), even if they didn't win the round.
3. **Winners keep winning, and losers should lose hard:** with the tax system, `P(1 -> 1) = 37.36%` (`+12.36pp`). In other words, the winner keeps winning. Breaking it down:
- `+3.13pp` comes from leading round 1.
- `+9.23pp` comes from the card tax.
Interestingly enough, losers winning *too* hard hurts the chances of the winner in the next round. The optimal scenario is `k = 2` card swaps for the winner, whereas `k = 5` is the optimal scenario for the loser.
- At `k = 2`, there is a `40.90%` repeat-win chance and `39.36%` repeat-loss chance.
- At `k = 5`, there is a `30.67%` repeat-win chance and `26.00%` repeat-loss chance.
4. **Ditch Low Pairs:** like in **1.**, low pairs actually hurt you in the endgame. `Pair_2` provides a `-10.48pp` in the endgame, and `Trip_2` gives a `-7.97pp`. Low combos can't cover anything in the endgame, becoming dead weight while filling up valuable positions in your hand for higher, round-winning cards.
5. **Protect combos mid-game, split them in the endgame:** avoid breaking up combos in the mid game to cover singles, but don't hesitate to split them up in the endgame. Optimal play passes on splitting 87.7% of the time during the midgame, but drops to 10.5% in the endgame. Don't get attached to those pairs and triplets!
6. **Fight for the final refill:** Winning the round right before the deck empties gives you the first refill, and a 30.19% win rate at `d = 0` entering the endgame, while `d = 3` drops to an 18.40% win rate. Don't be worried about the person with less cards entering the endgame, and don't try to take advantage of being short-drawn.
7. **Control the endgame:** being down to two distinct ranks allows you to exit the game by force. Do some card counting and make sure no one can cover your turn, allowing you to force win a round and exit on the second round of the endgame.
8. **Fake Turn might not always be good:** as shown in **3.**, the optimal card tax is `k = 5` and worst `k = 2` for losers, so accept and decline the fake turn strategically.
9. **Return lowest singletons:** as the previous winner, give the loser your lowest singletons, preserving any pairs.

**Forced Cover Rules**
1. **Flush out opponents with higher starting cards:** players like starting low to increase their odds of covering multiple times in a round. In forced cover, lead with higher cards (`Q`, `K`, etc.) forces out higher cards from opponents, which could help you preserve higher cards.
2. **Keep a shield:** hold a mid tier singleton (`J`, `Q`, `K`, etc.) to absorb forced single covers so you aren't forced to split high pairs or use high cards.
3. **Slam vs creep deliberately:** play a bomb early to kill a round and deny opponents cheap dumps, or creep up one rank at a time to bleed high cards out of the table before the endgame.
