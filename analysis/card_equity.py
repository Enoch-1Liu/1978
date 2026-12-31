"""Power values, positional advantage"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from agents.heuristics import EndgameHoarder
from engine.game import Game1978
from engine.rules_config import (
    NUM_RANKS,
    PASS_ACTION,
    RANK_NAMES,
    RANK_TO_ID,
    STANDARD_DECK_COUNTS,
    RulesConfig,
)

# All 54 valid (rank_id, exact_multiplicity) combinations in a 54-card deck
VALID_COMBOS: list[tuple[int, int]] = [
    (r, m)
    for r in range(NUM_RANKS)
    for m in range(1, STANDARD_DECK_COUNTS[r] + 1)
]
COMBO_TO_IDX: dict[tuple[int, int], int] = {
    combo: idx for idx, combo in enumerate(VALID_COMBOS)
}
MULT_LABELS = {1: "Single", 2: "Pair", 3: "Trip", 4: "Quad"}
PHASES = ("early", "mid", "endgame")


def combo_label(rank_id: int, mult: int) -> str:
    return f"{MULT_LABELS[mult]}_{RANK_NAMES[rank_id]}"


def get_phase(deck_left: int) -> str:
    if deck_left >= 18:
        return "early"
    if deck_left > 0:
        return "mid"
    return "endgame"


class StreamingRidgeOLS:
    """Computes exact Ridge-OLS marginal win-probability lift in O(1) memory."""

    def __init__(self, n_features: int, batch_size: int = 4096):
        self.n_features = n_features
        self.batch_size = batch_size
        self.XtX = np.zeros((n_features, n_features), dtype=np.float64)
        self.Xty_game = np.zeros(n_features, dtype=np.float64)
        self.Xty_round = np.zeros(n_features, dtype=np.float64)
        self._X = np.zeros((batch_size, n_features), dtype=np.float64)
        self._yg = np.zeros(batch_size, dtype=np.float64)
        self._yr = np.zeros(batch_size, dtype=np.float64)
        self._ptr = 0
        self.n_obs = 0

    def add(
        self,
        combo_indices: list[int],
        hand_size: int,
        dist: int,
        won_game: int,
        won_round: int,
    ) -> None:
        row = self._X[self._ptr]
        row.fill(0.0)
        row[0] = 1.0  # Intercept
        for c_idx in combo_indices:
            row[1 + c_idx] = 1.0
        base = 1 + len(VALID_COMBOS)
        row[base] = float(hand_size)
        if dist < 3:  # Seat distance dummies (d=3 is reference)
            row[base + 1 + dist] = 1.0

        self._yg[self._ptr] = float(won_game)
        self._yr[self._ptr] = float(won_round)
        self._ptr += 1
        self.n_obs += 1

        if self._ptr == self.batch_size:
            self.flush()

    def flush(self) -> None:
        if self._ptr == 0:
            return
        X = self._X[: self._ptr]
        self.XtX += X.T @ X
        self.Xty_game += X.T @ self._yg[: self._ptr]
        self.Xty_round += X.T @ self._yr[: self._ptr]
        self._ptr = 0

    def solve(self, l2_alpha: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        self.flush()
        reg = np.eye(self.n_features, dtype=np.float64) * l2_alpha
        reg[0, 0] = 0.0  # Do not regularize intercept
        A = self.XtX + reg
        beta_game = np.linalg.solve(A, self.Xty_game)
        beta_round = np.linalg.solve(A, self.Xty_round)
        return beta_game, beta_round


@dataclass
class Phase3Results:
    combo_df: pd.DataFrame
    seat_df: pd.DataFrame
    num_games: int
    elapsed_sec: float


def run_phase3_simulation(
    num_games: int = 25_000,
    seed: int = 42,
    config: RulesConfig | None = None,
) -> Phase3Results:
    """Simulates mirror matches of EndgameHoarder and computes Phase 3 equity tables."""
    cfg = config or RulesConfig(num_players=4)
    n_players = cfg.num_players
    engine = Game1978(cfg, seed=seed)
    policies = [EndgameHoarder(name=f"Hoarder_{i}") for i in range(n_players)]

    n_combos = len(VALID_COMBOS)
    # 1 intercept + 54 combos + 1 hand_size + (n_players - 1) seat dummies
    n_features = 1 + n_combos + 1 + (n_players - 1)

    # Raw counters per phase: [count, round_wins, game_wins]
    combo_counts = {p: np.zeros(n_combos, dtype=np.int64) for p in PHASES}
    combo_rwins = {p: np.zeros(n_combos, dtype=np.int64) for p in PHASES}
    combo_gwins = {p: np.zeros(n_combos, dtype=np.int64) for p in PHASES}

    ols = {p: StreamingRidgeOLS(n_features) for p in PHASES}

    # Seat-position buckets: overall, early, mid, endgame, deck_cliff, round_1
    seat_buckets = ("overall", "early", "mid", "endgame", "deck_cliff", "round_1")
    seat_counts = {b: np.zeros(n_players, dtype=np.int64) for b in seat_buckets}
    seat_rwins = {b: np.zeros(n_players, dtype=np.int64) for b in seat_buckets}
    seat_gwins = {b: np.zeros(n_players, dtype=np.int64) for b in seat_buckets}
    seat_rank_sum = {b: np.zeros(n_players, dtype=np.int64) for b in seat_buckets}
    seat_hand_sum = {b: np.zeros(n_players, dtype=np.int64) for b in seat_buckets}

    t0 = time.perf_counter()

    for _ in range(num_games):
        state = engine.new_game()
        # Each entry: [phase, is_cliff, is_round1, records_list, round_winner]
        game_snapshots: list[list] = []
        last_logged_round = 0
        prev_deck_left = len(state.deck)
        last_play_actor: int | None = None

        while not state.is_over:
            # Capture hand & seat snapshot at the start of every round
            if state.table_play is None and state.total_rounds != last_logged_round:
                last_logged_round = state.total_rounds
                deck_left = len(state.deck)
                phase = get_phase(deck_left)
                is_cliff = deck_left == 0 and prev_deck_left > 0
                is_round1 = state.total_rounds == 1
                prev_deck_left = deck_left

                leader = state.current_player
                records = []
                for dist in range(n_players):
                    p = state.next_seat(leader, dist)
                    if p in state.finish_order or state.hand_sizes[p] == 0:
                        continue
                    c_indices = [
                        COMBO_TO_IDX[(r, cnt)]
                        for r, cnt in enumerate(state.hands[p])
                        if cnt > 0
                    ]
                    records.append((p, dist, state.hand_sizes[p], c_indices))
                game_snapshots.append([phase, is_cliff, is_round1, records, None])

            actor = state.current_player
            legal = engine.get_legal_actions(state, actor)
            action = policies[actor](state, actor, legal)

            prev_round = state.total_rounds
            if action != PASS_ACTION:
                last_play_actor = actor

            engine.step(state, action)

            if state.total_rounds > prev_round or state.is_over:
                game_snapshots[-1][4] = last_play_actor
                last_play_actor = None

        # Game finished: resolve outcomes and update accumulators
        game_winner = state.finish_order[0]
        finish_rank = {p: idx + 1 for idx, p in enumerate(state.finish_order)}

        for phase, is_cliff, is_round1, records, round_winner in game_snapshots:
            c_cnt = combo_counts[phase]
            c_rw = combo_rwins[phase]
            c_gw = combo_gwins[phase]
            phase_ols = ols[phase]

            for p, dist, hand_size, c_indices in records:
                won_game = 1 if p == game_winner else 0
                won_round = 1 if p == round_winner else 0
                f_rank = finish_rank[p]

                # Combo raw counters
                for c_idx in c_indices:
                    c_cnt[c_idx] += 1
                    c_rw[c_idx] += won_round
                    c_gw[c_idx] += won_game

                # Streaming Ridge-OLS
                phase_ols.add(c_indices, hand_size, dist, won_game, won_round)

                # Seat-position counters
                active_buckets = ["overall", phase]
                if is_cliff:
                    active_buckets.append("deck_cliff")
                if is_round1:
                    active_buckets.append("round_1")

                for b in active_buckets:
                    seat_counts[b][dist] += 1
                    seat_rwins[b][dist] += won_round
                    seat_gwins[b][dist] += won_game
                    seat_rank_sum[b][dist] += f_rank
                    seat_hand_sum[b][dist] += hand_size

    elapsed = time.perf_counter() - t0

    # Assemble Card & Combo Equity DataFrame
    combo_rows = []
    for phase in PHASES:
        beta_game, beta_round = ols[phase].solve(l2_alpha=5.0)
        for c_idx, (r, m) in enumerate(VALID_COMBOS):
            n_obs = int(combo_counts[phase][c_idx])
            combo_rows.append(
                {
                    "phase": phase,
                    "rank_id": r,
                    "rank": RANK_NAMES[r],
                    "multiplicity": m,
                    "combo": combo_label(r, m),
                    "observations": n_obs,
                    "round_win_rate": combo_rwins[phase][c_idx] / n_obs if n_obs else np.nan,
                    "game_win_rate": combo_gwins[phase][c_idx] / n_obs if n_obs else np.nan,
                    "marginal_round_ev_pp": beta_round[1 + c_idx] * 100.0,
                    "marginal_game_ev_pp": beta_game[1 + c_idx] * 100.0,
                }
            )
    combo_df = pd.DataFrame(combo_rows)

    # Assemble Seat-Position DataFrame
    seat_rows = []
    for b in seat_buckets:
        for dist in range(n_players):
            n_obs = int(seat_counts[b][dist])
            seat_rows.append(
                {
                    "bucket": b,
                    "seat_distance": dist,
                    "observations": n_obs,
                    "avg_hand_size": seat_hand_sum[b][dist] / n_obs if n_obs else np.nan,
                    "round_win_rate": seat_rwins[b][dist] / n_obs if n_obs else np.nan,
                    "game_win_rate": seat_gwins[b][dist] / n_obs if n_obs else np.nan,
                    "avg_finish_pos": seat_rank_sum[b][dist] / n_obs if n_obs else np.nan,
                }
            )
    seat_df = pd.DataFrame(seat_rows)

    return Phase3Results(
        combo_df=combo_df,
        seat_df=seat_df,
        num_games=num_games,
        elapsed_sec=elapsed,
    )


def print_summary(res: Phase3Results) -> None:
    gps = res.num_games / res.elapsed_sec
    print(
        f"\n=== Phase 3: Card Power & Positional Equity "
        f"({res.num_games:,} games in {res.elapsed_sec:.2f}s | {gps:,.0f} games/s) ==="
    )

    # 1. Spotlight: Pair of 2s vs. Single Ace across game phases
    print("\n1. Spotlight: Pair of 2s vs. Single Ace (Marginal Game Win-Rate Lift, pp)")
    spot = res.combo_df[res.combo_df["combo"].isin(["Pair_2", "Single_A", "Pair_A", "Trip_2"])]
    piv = spot.pivot(index="combo", columns="phase", values="marginal_game_ev_pp")[list(PHASES)]
    print(piv.round(2).to_string())

    # 2. Top 10 & Bottom 5 Combos in Endgame (with >= 100 observations)
    eg = res.combo_df[(res.combo_df["phase"] == "endgame") & (res.combo_df["observations"] >= 100)]
    print("\n2. Top 10 Highest-Equity Combos in Endgame (Marginal Game EV Lift, pp)")
    print(
        eg.sort_values("marginal_game_ev_pp", ascending=False)
        .head(10)[["combo", "observations", "round_win_rate", "game_win_rate", "marginal_game_ev_pp"]]
        .to_string(index=False)
    )

    # 3. Seat-Position & Deck-Cliff Curve
    print("\n3. Draw-Order & Seat-Position Equity (d=0 is Previous Round Winner / Leader)")
    for bucket in ("overall", "deck_cliff", "endgame", "round_1"):
        sub = res.seat_df[res.seat_df["bucket"] == bucket]
        print(f"\n  [{bucket.upper()}]")
        print(
            sub[["seat_distance", "avg_hand_size", "round_win_rate", "game_win_rate", "avg_finish_pos"]]
            .round(4)
            .to_string(index=False)
        )


def save_outputs(res: Phase3Results, out_dir: str = "outputs/phase3") -> None:
    os.makedirs(out_dir, exist_ok=True)
    res.combo_df.to_csv(os.path.join(out_dir, "card_combo_equity.csv"), index=False)
    res.seat_df.to_csv(os.path.join(out_dir, "seat_position_equity.csv"), index=False)


    # Chart 1: Endgame Card Equity Heatmap (Rank x Multiplicity)
    eg = res.combo_df[res.combo_df["phase"] == "endgame"]
    grid = eg.pivot(index="rank_id", columns="multiplicity", values="marginal_game_ev_pp")
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(grid.values, aspect="auto", cmap="RdYlGn")
    ax.set_yticks(range(NUM_RANKS))
    ax.set_yticklabels(RANK_NAMES)
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels([MULT_LABELS[m] for m in grid.columns])
    ax.set_title("Endgame Marginal Game Win-Rate Lift (pp)\nby Rank & Multiplicity")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Marginal Game Win Lift (pp)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "card_equity_heatmap.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Pair of 2s vs. Single Ace across Game Phases
    spot = res.combo_df[res.combo_df["combo"].isin(["Pair_2", "Single_A", "Single_9", "Pair_6"])]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for combo_name, grp in spot.groupby("combo"):
        grp = grp.set_index("phase").loc[list(PHASES)]
        ax.plot(PHASES, grp["marginal_game_ev_pp"], marker="o", linewidth=2, label=combo_name)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("Marginal Game Win-Rate Lift (pp)")
    ax.set_title("Phase-Dependent Card Value: Combos vs. High Singles")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pair2_vs_ace_by_phase.png"), dpi=150)
    plt.close(fig)

    # Chart 3: Seat-Position & Deck-Cliff Win Curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for bucket, label in [
        ("overall", "All Rounds"),
        ("deck_cliff", "Deck Cliff (Final Refill)"),
        ("endgame", "Endgame (Deck = 0)"),
        ("round_1", "Round 1 Starter Distance"),
    ]:
        sub = res.seat_df[res.seat_df["bucket"] == bucket]
        ax.plot(
            sub["seat_distance"],
            sub["game_win_rate"] * 100.0,
            marker="o",
            linewidth=2,
            label=label,
        )
    ax.axhline(25.0, color="gray", linestyle="--", linewidth=1, label="Fair Baseline (25%)")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["d=0\n(Winner/Lead)", "d=1\n(+1 Clockwise)", "d=2\n(+2)", "d=3\n(+3)"])
    ax.set_ylabel("Game Win Rate (%)")
    ax.set_title("Draw-Order & Seat-Position Advantage")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "seat_position_curve.png"), dpi=150)
    plt.close(fig)

    print(f"\nSaved CSVs and 3 PNG charts to: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 3 Card & Positional Equity study.")
    parser.add_argument("--games", type=int, default=25_000, help="Number of games to simulate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", type=str, default="outputs/phase3", help="Output directory.")
    args = parser.parse_args()

    results = run_phase3_simulation(num_games=args.games, seed=args.seed)
    print_summary(results)
    save_outputs(results, out_dir=args.out)