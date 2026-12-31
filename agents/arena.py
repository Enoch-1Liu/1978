"""Tournaments, elo rating, strategy testing"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass

from agents.base import BaseAgent
from agents.heuristics import (
    CardCounter,
    ComboPreserver,
    EndgameHoarder,
    GreedyBot,
    RandomBot,
)
from engine.game import Game1978
from engine.rules_config import RulesConfig


@dataclass
class BotStats:
    name: str
    elo: float = 1500.0
    games: int = 0
    wins: int = 0
    losses: int = 0
    rank_sum: int = 0
    tax_paid_sum: int = 0

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def loss_rate(self) -> float:
        return self.losses / self.games if self.games else 0.0

    @property
    def avg_rank(self) -> float:
        return self.rank_sum / self.games if self.games else 0.0

    @property
    def avg_tax_when_loser(self) -> float:
        return self.tax_paid_sum / self.losses if self.losses else 0.0


@dataclass
class ArenaReport:
    stats: dict[str, BotStats]
    h2h_wins: dict[str, dict[str, int]]
    h2h_games: dict[str, dict[str, int]]
    num_games: int
    elapsed_sec: float


def run_arena(
    agents: list[BaseAgent],
    config: RulesConfig | None = None,
    num_games: int = 5_000,
    seed: int = 42,
    k_factor: float = 24.0,
) -> ArenaReport:
    """Runs randomized-seating games and computes multiplayer Elo + H2H stats."""
    cfg = config or RulesConfig(num_players=4)
    if len(agents) < cfg.num_players:
        raise ValueError(
            f"Need at least {cfg.num_players} agents for a {cfg.num_players}-player game."
        )

    rng = random.Random(seed)
    engine = Game1978(cfg, seed=seed)

    stats = {a.name: BotStats(name=a.name) for a in agents}
    h2h_wins = {a.name: {b.name: 0 for b in agents} for a in agents}
    h2h_games = {a.name: {b.name: 0 for b in agents} for a in agents}

    n = cfg.num_players
    scaled_k = k_factor / (n - 1)

    t0 = time.perf_counter()
    for _ in range(num_games):
        # Sample N agents in a randomized seating order
        lineup = rng.sample(agents, n)
        res = engine.play_game(lineup)

        # Map finish_order (seat indices) -> agent names
        ranked_names = [lineup[seat].name for seat in res.finish_order]

        for rank_idx, name in enumerate(ranked_names):
            s = stats[name]
            s.games += 1
            s.rank_sum += rank_idx + 1
            if rank_idx == 0:
                s.wins += 1
            elif rank_idx == n - 1:
                s.losses += 1
                s.tax_paid_sum += res.tax_count

        # Pairwise multiplayer Elo update (simultaneous across all pairs in the game)
        elo_deltas = {name: 0.0 for name in ranked_names}
        for i in range(n):
            winner_name = ranked_names[i]
            r_w = stats[winner_name].elo
            for j in range(i + 1, n):
                loser_name = ranked_names[j]
                r_l = stats[loser_name].elo

                h2h_wins[winner_name][loser_name] += 1
                h2h_games[winner_name][loser_name] += 1
                h2h_games[loser_name][winner_name] += 1

                expected_w = 1.0 / (1.0 + 10.0 ** ((r_l - r_w) / 400.0))
                delta = scaled_k * (1.0 - expected_w)
                elo_deltas[winner_name] += delta
                elo_deltas[loser_name] -= delta

        for name, delta in elo_deltas.items():
            stats[name].elo += delta

    elapsed = time.perf_counter() - t0
    return ArenaReport(
        stats=stats,
        h2h_wins=h2h_wins,
        h2h_games=h2h_games,
        num_games=num_games,
        elapsed_sec=elapsed,
    )


def print_report(report: ArenaReport, title: str = "1978 Heuristic Bot Arena") -> None:
    ranked = sorted(report.stats.values(), key=lambda s: s.elo, reverse=True)
    gps = report.num_games / report.elapsed_sec

    print(f"\n=== {title} ({report.num_games:,} games in {report.elapsed_sec:.2f}s | {gps:,.0f} games/s) ===")
    header = (
        f"{'Rank':<5} {'Bot':<16} {'Elo':>7} {'Win%':>7} {'Loss%':>7} "
        f"{'AvgPos':>7} {'AvgTax':>7}"
    )
    print(header)
    print("-" * len(header))
    for idx, s in enumerate(ranked, start=1):
        print(
            f"{idx:<5} {s.name:<16} {s.elo:>7.1f} {s.win_rate*100:>6.1f}% "
            f"{s.loss_rate*100:>6.1f}% {s.avg_rank:>7.2f} {s.avg_tax_when_loser:>7.2f}"
        )

    # Pairwise finish-ahead matrix (Row beats Column %)
    names = [s.name for s in ranked]
    print("\nPairwise Finish-Ahead Matrix (Row finishes ahead of Col %):")
    col_w = 10
    print(f"{'Bot':<16}" + "".join(f"{n[:9]:>{col_w}}" for n in names))
    for r_name in names:
        cells = []
        for c_name in names:
            if r_name == c_name:
                cells.append(f"{'---':>{col_w}}")
            else:
                g = report.h2h_games[r_name][c_name]
                pct = (report.h2h_wins[r_name][c_name] / g * 100.0) if g else 0.0
                cells.append(f"{pct:>9.1f}%")
        print(f"{r_name:<16}" + "".join(cells))


if __name__ == "__main__":
    bot_pool = [
        RandomBot(seed=101),
        GreedyBot(),
        ComboPreserver(),
        EndgameHoarder(),
        CardCounter(),
    ]

    # 1. Standard 1978 rules
    std_report = run_arena(bot_pool, RulesConfig(num_players=4), num_games=10_000, seed=42)
    print_report(std_report, title="Standard 1978 Rules")

    # 2. Forced-Cover house-rule comparison
    fc_cfg = RulesConfig(num_players=4, forced_cover_until_empty_deck=True)
    fc_report = run_arena(bot_pool, fc_cfg, num_games=10_000, seed=42)
    print_report(fc_report, title="Forced-Cover Until Empty Deck")