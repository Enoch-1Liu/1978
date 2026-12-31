# 1978 — Formal Rules & Engine Specification

This document defines the exact rules of **1978** for programmatic simulation. Ambiguous house-rule edge cases are explicitly resolved below and mapped to configurable flags in `engine/rules_config.py`.

---

## 1. Deck & Card Hierarchy

* **Deck:** Standard 54-card deck (52 standard cards + 1 Black & White Joker + 1 Colored Joker).
* **Suits:** Suits carry no ranking value.
* **Exact Rank Order (Lowest $\rightarrow$ Highest):**

| Rank Tier | Card | Copies in Deck | Integer Value (`rank_id`) |
| :---: | :--- | :---: | :---: |
| 1 (Lowest) | **2** | 4 | `0` |
| 2 | **3** | 4 | `1` |
| 3 | **4** | 4 | `2` |
| 4 | **5** | 4 | `3` |
| 5 | **6** | 4 | `4` |
| 6 | **10** | 4 | `5` |
| 7 | **J** | 4 | `6` |
| 8 | **Q** | 4 | `7` |
| 9 | **K** | 4 | `8` |
| 10 | **Black & White Joker** | 1 | `9` |
| 11 | **Colored Joker** | 1 | `10` |
| 12 | **8** | 4 | `11` |
| 13 | **7** | 4 | `12` |
| 14 | **9** | 4 | `13` |
| 15 (Highest) | **Ace (1)** | 4 | `14` |

---

## 2. Setup & Deal

1. **Players ($N$):** Default $N = 4$ (supports $N \in \{3, 4, 5, 6\}$).
2. **Seating & Direction:** Players are seated in a circle. Turn direction is fixed for the game (`clockwise` by default; configurable).
3. **Initial Deal:** Each player is dealt **5 cards** (`starting_hand_size = 5`). Remaining cards form the draw deck.
4. **Card Trade (Games $t \ge 2$):** Before the first turn of any subsequent game, the previous game's **Loser** and **Winner** execute the mandatory public card trade (see Section 6).

---

## 3. Turn & Round Mechanics

### Leading a Round
* The player leading a new round may play any valid **combination** of identical-rank cards from their hand:
  * **Single** (1 card)
  * **Pair** (2 cards of the same `rank_id`)
  * **Triplet** (3 cards of the same `rank_id`)
  * **Quadruplet** (4 cards of the same `rank_id`)

### Covering a Play
* Moving in turn order, each subsequent player may either:
  1. **Cover:** Play a combination with the **exact same card count** ($k \in \{1, 2, 3, 4\}$) and a **strictly higher `rank_id`** than the current active play on the table.
  2. **Pass:** Decline to play (even if holding a legal covering move).

### Ending a Round
* A round ends when all other active players pass consecutively after a player's play (or when the played card/combo is unbeatable, e.g., an Ace of the same multiplicity).
* The player who made the last successful play **wins the round**.
* All cards played during the round are moved to the **discard pile**.

---

## 4. Refilling Hands (Draw Phase)

At the end of each round (if cards remain in the draw deck):
1. The **round winner** draws first until they hold 5 cards.
2. Remaining active players draw in **turn order** (clockwise/counterclockwise from the round winner), each refilling to 5 cards.
3. **Deck Exhaustion:** If the deck runs out mid-refill, players draw one-by-one or up to 5 in turn order until the deck reaches 0 cards; players further down the turn order simply remain below 5 cards.
4. The round winner leads the next round.

---

## 5. Endgame, Winning, and the "Fake Turn"

1. **Shedding Out:** Once the draw deck is empty, players no longer refill. As soon as a player empties their hand, they finish the game and are assigned their finishing rank ($1\text{st}, 2\text{nd}, \dots, N-1$).
2. **Continuing Play:** The game continues until only **one player** remains with cards in hand—this player is the **Loser** (Rank $N$).
3. **The "Fake Turn" Rule (`enable_fake_turn = True`):**
   * On the final turn when the **second-to-last player** (Rank $N-1$) plays their final card(s) to exit the game, the **Loser** is granted one final opportunity to respond.
   * If the Loser holds a valid covering combination (same count, strictly higher `rank_id`), they may play it as a "fake turn" to shed those cards.
   * The number of cards remaining in the Loser's hand *after* this fake turn equals their **Tax Count** ($T$).

---

## 6. Multi-Game Card Trade (Tax Economy)

At the start of Game $t+1$, immediately after the initial 5-card deal:
1. Let $T$ be the Loser's remaining card count from Game $t$ (capped at `starting_hand_size`, i.e., $\min(T, 5)$).
2. If $T > 0$:
   * **Loser's Tribute:** The Loser must select and give their **$T$ highest-ranked cards** (by `rank_id`) to the Winner.
   * **Winner's Return:** The Winner may select and give **any $T$ cards** of their choice from their hand back to the Loser.
   * **Public Information:** All traded cards are revealed face-up to all players before being added to hands. (Bots with memory/card-counting may log these revealed cards.)

---

## 7. Engine Edge-Case Specifications (`rules_config.py`)

To ensure deterministic simulation, the following edge cases are explicitly parameterized:

| Edge Case | Default Engine Behavior | Config Flag |
| :--- | :--- | :--- |
| **Joker Pairing** | Black & White Joker (`9`) and Colored Joker (`10`) are distinct singletons and **cannot** be paired together. | `allow_joker_pair = False` |
| **Pass Lockout** | Once a player passes in a round, they are locked out until the next round begins. | `pass_locks_round = True` |
| **Winner Exits on Round Win** | If a player empties their hand and wins the round, the lead for the next round passes to the next active player in turn order. | `lead_passes_on_exit = True` |
| **Fake Turn Chain** | The Loser gets at most **one** fake-turn play to cover the $(N-1)$-th player's exit play. | `enable_fake_turn = True` |
| **Trade Tie-Breaking** | If the Loser has multiple cards of the same `rank_id` at the cutoff of their top $T$ cards, selection is uniform (suits are equivalent). | N/A |
| **Starting Player (Game 1)** | Random seat leads Game 1; in Games $t \ge 2$, the previous Winner (or Loser, configurable) leads. | `subsequent_lead = "winner"` |