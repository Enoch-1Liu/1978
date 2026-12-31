from __future__ import annotations
"""Sensitivity, skill vs. luck decomposition"""

import argparse
import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from agents.base import BaseAgent
from agents.heuristics import EndgameHoarder, RandomBot
from analysis.markov_tax import compute_markov_analytics
from engine.game import Game1978
from engine.rules_config import RulesConfig


@dataclass(frozen=True)
class RuleVariant:
    key: str
    label: str
    group: str  # "baseline", "rule_tweak", "player_count"
    config: RulesConfig


def build_default_variants() -> list[RuleVariant]:
    """Controlled one-at-a-time rule sweep + player-count scaling grid."""
    return [
        # Baseline (Standard 4-player 1978)
        RuleVariant("baseline", "Standard (4P, Hand=5)", "baseline", RulesConfig(num_players=4)),
        # Single-variable rule tweaks (all 4-player)
        RuleVariant("hand_3", "Hand Size = 3", "rule_tweak", RulesConfig(num_players=4, hand_size=3)),
        RuleVariant("hand_7", "Hand Size = 7", "rule_tweak", RulesConfig(num_players=4, hand_size=7)),
        RuleVariant("no_jokers", "No Jokers (52-card)", "rule_tweak", RulesConfig(num_players=4, include_jokers=False)),
        RuleVariant("forced_cover", "Forced Cover (Deck > 0)", "rule_tweak", RulesConfig(num_players=4, forced_cover_until_empty_deck=True)),
        RuleVariant("pass_lockout", "Pass Locks Out Round", "rule_tweak", RulesConfig(num_players=4, pass_locks_out_round=True)),
        RuleVariant("reverse_draw", "Reverse Draw Order", "rule_tweak", RulesConfig(num_players=4, reverse_draw_order=True)),
        RuleVariant("no_fake_turn", "Fake Turn OFF", "rule_tweak", RulesConfig(num_players=4, enable_fake_turn=False)),
        RuleVariant("no_trading", "Trading OFF", "rule_tweak", RulesConfig(num_players=4, enable_trading=False)),
        # Player-count scaling (standard rules)
        RuleVariant("players_3", "3 Players", "player_count", RulesConfig(num_players=3)),
        RuleVariant("players_5", "5 Players", "player_count", RulesConfig(num_players=5)),
        RuleVariant("players_6", "6 Players", "player_count", RulesConfig(num_players=6)),
    ]


def _eval_skill_vs_random(
    strong_bot: BaseAgent,
    config: RulesConfig,
    num_games: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Seats 1 strong bot vs. (N-1) RandomBots. Returns (win_rate, loss_rate, skill_index, avg_rank)."""
    n = config.num_players
    rng = random.Random(seed)
    engine = Game1978(config, seed=seed)
    random_bots = [RandomBot(seed=seed + 100 + i, name=f"Rand_{i}") for i in range(n - 1)]

    wins = 0
    losses = 0
    rank_sum = 0

    for _ in range(num_games):
        seat = rng.randrange(n)
        policies: list[BaseAgent] = []
        r_idx = 0
        for p in range(n):
            if p == seat:
                policies.append(strong_bot)
            else:
                policies.append(random_bots[r_idx])
                r_idx += 1

        res = engine.play_game(policies)
        rank = res.finish_order.index(seat)
        rank_sum += rank + 1
        if rank == 0:
            wins += 1
        elif rank == n - 1:
            losses += 1

    win_rate = wins / num_games
    loss_rate = losses / num_games
    luck_baseline = 1.0 / n
    skill_index = (win_rate - luck_baseline) / (1.0 - luck_baseline)
    return win_rate, loss_rate, skill_index, rank_sum / num_games


def _eval_first_mover_bias(
    config: RulesConfig,
    num_games: int,
    seed: int,
) -> tuple[float, float]:
    """Measures pure Round-1 first-mover edge (no trading) in N x EndgameHoarder mirror matches."""
    n = config.num_players
    engine = Game1978(config, seed=seed)
    policies = [EndgameHoarder(name=f"Hoarder_{i}") for i in range(n)]

    starter_wins = 0
    last_seat_wins = 0
    for _ in range(num_games):
        # prev_winner=0 with tax_count=0 fixes seat 0 as Round-1 leader without trading
        res = engine.play_game(policies, prev_winner=0, prev_loser=None, tax_count=0)
        winner = res.finish_order[0]
        if winner == 0:
            starter_wins += 1
        elif winner == n - 1:
            last_seat_wins += 1

    luck = 1.0 / n
    first_mover_edge_pp = (starter_wins / num_games - luck) * 100.0
    seat_spread_pp = ((starter_wins - last_seat_wins) / num_games) * 100.0
    return first_mover_edge_pp, seat_spread_pp


def evaluate_variant(
    variant: RuleVariant,
    skill_games: int = 2_000,
    fairness_games: int = 2_000,
    markov_matches: int = 120,
    match_len: int = 40,
    seed: int = 42,
    ppo_agent: Optional[BaseAgent] = None,
) -> dict:
    """Runs all Phase 6 benchmarks for a single RulesConfig variant."""
    cfg = variant.config
    n = cfg.num_players
    t0 = time.perf_counter()

    # 1. Skill-vs-Luck (EndgameHoarder vs. N-1 RandomBots)
    hoarder = EndgameHoarder()
    win_rate, loss_rate, skill_idx, avg_rank = _eval_skill_vs_random(
        hoarder, cfg, num_games=skill_games, seed=seed
    )

    # Optional zero-shot MaskablePPO skill check on 4-player variants
    ppo_win_rate = np.nan
    ppo_skill_idx = np.nan
    if ppo_agent is not None and n == 4:
        ppo_wr, _, ppo_si, _ = _eval_skill_vs_random(
            ppo_agent, cfg, num_games=min(skill_games, 1_000), seed=seed + 777
        )
        ppo_win_rate = ppo_wr * 100.0
        ppo_skill_idx = ppo_si

    # 2. Pure Round-1 Positional Bias
    first_mover_pp, seat_spread_pp = _eval_first_mover_bias(
        cfg, num_games=fairness_games, seed=seed + 1
    )

    # 3. Mirror-Match Pacing & Multi-Game Markov Economy
    engine = Game1978(cfg, seed=seed + 2)
    policies = [EndgameHoarder(name=f"Hoarder_{i}") for i in range(n)]
    trans_counts = np.zeros((n, n), dtype=np.int64)

    turns_list: list[int] = []
    rounds_list: list[int] = []
    tax_sum = 0
    fake_turn_hits = 0

    for _ in range(markov_matches):
        match_res = engine.play_match(policies, num_games=match_len)
        prev_rank: list[int] | None = None

        for res in match_res:
            turns_list.append(res.total_turns)
            rounds_list.append(res.total_rounds)
            tax_sum += res.tax_count
            if res.fake_turn_triggered:
                fake_turn_hits += 1

            cur_rank = [0] * n
            for rank_idx, p in enumerate(res.finish_order):
                cur_rank[p] = rank_idx

            if prev_rank is not None:
                for p in range(n):
                    trans_counts[prev_rank[p], cur_rank[p]] += 1
            prev_rank = cur_rank

    total_m_games = markov_matches * match_len
    P = trans_counts / trans_counts.sum(axis=1, keepdims=True)
    _, lambda_2, mfpt = compute_markov_analytics(P)

    turns_arr = np.array(turns_list, dtype=np.float64)
    rounds_arr = np.array(rounds_list, dtype=np.float64)
    elapsed = time.perf_counter() - t0

    return {
        "key": variant.key,
        "label": variant.label,
        "group": variant.group,
        "num_players": n,
        "hand_size": cfg.hand_size,
        "luck_baseline_pct": (1.0 / n) * 100.0,
        "hoarder_win_pct": win_rate * 100.0,
        "hoarder_loss_pct": loss_rate * 100.0,
        "skill_gap_pp": (win_rate - 1.0 / n) * 100.0,
        "skill_index": skill_idx,
        "hoarder_avg_rank": avg_rank,
        "ppo_win_pct": ppo_win_rate,
        "ppo_skill_index": ppo_skill_idx,
        "first_mover_edge_pp": first_mover_pp,
        "seat_spread_pp": seat_spread_pp,
        "avg_turns": float(turns_arr.mean()),
        "std_turns": float(turns_arr.std()),
        "cv_turns": float(turns_arr.std() / turns_arr.mean()),
        "max_turns": int(turns_arr.max()),
        "avg_rounds": float(rounds_arr.mean()),
        "avg_tax": tax_sum / total_m_games,
        "fake_turn_pct": (fake_turn_hits / total_m_games) * 100.0,
        "p_repeat_win_pct": float(P[0, 0] * 100.0),
        "p_repeat_loss_pct": float(P[n - 1, n - 1] * 100.0),
        "p_loser_rebound_pct": float(P[n - 1, 0] * 100.0),
        "lambda_2": lambda_2,
        "mfpt_loser_to_win": float(mfpt[n - 1, 0]),
        "elapsed_sec": elapsed,
    }


def run_phase6_sweep(
    variants: Optional[list[RuleVariant]] = None,
    skill_games: int = 2_000,
    fairness_games: int = 2_000,
    markov_matches: int = 120,
    match_len: int = 40,
    seed: int = 42,
    ppo_model_path: Optional[str] = None,
) -> pd.DataFrame:
    """Runs the full Phase 6 rule-tweaking and player-count sweep."""
    variant_list = variants or build_default_variants()

    ppo_agent: Optional[BaseAgent] = None
    if ppo_model_path:
        try:
            from sb3_contrib import MaskablePPO
            from agents.rl_agent import RLAgent

            model = MaskablePPO.load(ppo_model_path)
            ppo_agent = RLAgent(model=model, deterministic=True, name="MaskablePPO")
            print(f"[Info] Loaded Phase 5 MaskablePPO from {ppo_model_path} for 4P zero-shot skill checks.")
        except Exception as exc:
            print(f"[Warn] Could not load PPO model ({exc}); running heuristic-only sweep.")

    rows = []
    for idx, v in enumerate(variant_list):
        row = evaluate_variant(
            v,
            skill_games=skill_games,
            fairness_games=fairness_games,
            markov_matches=markov_matches,
            match_len=match_len,
            seed=seed + idx * 1000,
            ppo_agent=ppo_agent,
        )
        rows.append(row)
        print(
            f"[{idx + 1:>2}/{len(variant_list)}] {v.label:<25} | "
            f"SkillIdx={row['skill_index']:.3f} | |λ₂|={row['lambda_2']:.3f} | "
            f"Turns={row['avg_turns']:.1f} ({row['elapsed_sec']:.1f}s)"
        )

    return pd.DataFrame(rows)


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== Phase 6: Rule-Tweaking & Skill-vs-Luck Sweep ===")

    cols_core = [
        "label",
        "hoarder_win_pct",
        "skill_index",
        "first_mover_edge_pp",
        "avg_turns",
        "cv_turns",
        "avg_tax",
        "p_repeat_loss_pct",
        "lambda_2",
        "mfpt_loser_to_win",
    ]
    if df["ppo_skill_index"].notna().any():
        cols_core.insert(3, "ppo_skill_index")

    print("\n1. Full Sensitivity Table (Baseline + 4P Rule Tweaks + Player Counts)")
    print(df[cols_core].round(3).to_string(index=False))

    # Delta table vs. Baseline for 4-player rule tweaks
    base = df[df["key"] == "baseline"].iloc[0]
    tweaks = df[df["group"] == "rule_tweak"].copy()
    if not tweaks.empty:
        delta_df = pd.DataFrame(
            {
                "Rule Variant": tweaks["label"],
                "ΔSkillIdx": tweaks["skill_index"] - base["skill_index"],
                "ΔFirstMvr(pp)": tweaks["first_mover_edge_pp"] - base["first_mover_edge_pp"],
                "ΔTurns": tweaks["avg_turns"] - base["avg_turns"],
                "ΔAvgTax": tweaks["avg_tax"] - base["avg_tax"],
                "Δ|λ₂|": tweaks["lambda_2"] - base["lambda_2"],
                "ΔP(4->4)(pp)": tweaks["p_repeat_loss_pct"] - base["p_repeat_loss_pct"],
            }
        )
        print("\n2. Controlled Deltas vs. Standard 4-Player Baseline")
        print(delta_df.round(3).to_string(index=False))


def save_outputs(df: pd.DataFrame, out_dir: str = "outputs/phase6") -> None:
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "rule_sweep_summary.csv"), index=False)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Info] matplotlib not installed; skipped PNG charts (CSV saved).")
        return

    # Chart 1: Skill Index vs. Hierarchy Stickiness (|lambda_2|) Map
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"baseline": "#1f77b4", "rule_tweak": "#d62728", "player_count": "#2ca02c"}
    markers = {"baseline": "D", "rule_tweak": "o", "player_count": "s"}

    for grp, sub in df.groupby("group"):
        ax.scatter(
            sub["skill_index"],
            sub["lambda_2"],
            s=95 if grp == "baseline" else 70,
            c=colors[grp],
            marker=markers[grp],
            label=grp.replace("_", " ").title(),
            zorder=3,
        )
        for _, r in sub.iterrows():
            ax.annotate(
                r["label"],
                (r["skill_index"], r["lambda_2"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8.5,
            )

    base = df[df["key"] == "baseline"].iloc[0]
    ax.axvline(base["skill_index"], color="gray", linestyle="--", alpha=0.6)
    ax.axhline(base["lambda_2"], color="gray", linestyle="--", alpha=0.6)
    ax.set_xlabel("Normalized Skill Index  (W - 1/N) / (1 - 1/N)  [Higher = More Skill]")
    ax.set_ylabel("Hierarchy Stickiness |λ₂|  [Lower = More Mobile / Fair]")
    ax.set_title("1978 Game Design Tradeoff Map: Skill Ceiling vs. Snowball Stickiness")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "skill_vs_stickiness_map.png"), dpi=150)
    plt.close(fig)

    # Chart 2: 3-Panel Delta Bar Chart for 4P Rule Tweaks
    tweaks = df[df["group"] == "rule_tweak"].copy()
    if not tweaks.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
        y = np.arange(len(tweaks))
        specs = [
            ("skill_index", "Δ Skill Index", "#2ca02c", "#d62728"),
            ("lambda_2", "Δ Stickiness |λ₂|", "#d62728", "#2ca02c"),
            ("avg_turns", "Δ Avg Turns / Game", "#1f77b4", "#ff7f0e"),
        ]
        for ax, (col, title, pos_c, neg_c) in zip(axes, specs):
            deltas = (tweaks[col] - base[col]).values
            bar_colors = [pos_c if v >= 0 else neg_c for v in deltas]
            ax.barh(y, deltas, color=bar_colors, alpha=0.85)
            ax.axvline(0.0, color="black", linewidth=0.9)
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.25)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(tweaks["label"])
        fig.suptitle("Single-Variable Rule Tweaks vs. Standard 4-Player Baseline", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "rule_tweak_deltas.png"), dpi=150)
        plt.close(fig)

    # Chart 3: Player-Count Scaling (N = 3, 4, 5, 6)
    p_df = df[df["key"].isin(["players_3", "baseline", "players_5", "players_6"])].sort_values(
        "num_players"
    )
    if len(p_df) >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        ns = p_df["num_players"].values

        axes[0].plot(ns, p_df["skill_index"], "-o", linewidth=2, label="Skill Index")
        axes[0].plot(ns, p_df["hoarder_win_pct"] / 100.0, "--s", linewidth=1.8, label="Hoarder Win Rate")
        axes[0].plot(ns, 1.0 / ns, ":", color="gray", label="Pure Luck (1/N)")
        axes[0].set_title("Skill Ceiling vs. Player Count")
        axes[0].set_xlabel("Players (N)")
        axes[0].set_xticks(ns)
        axes[0].legend()
        axes[0].grid(alpha=0.25)

        axes[1].plot(ns, p_df["lambda_2"], "-o", color="#d62728", linewidth=2, label="|λ₂| Stickiness")
        axes[1].set_title("Markov Stickiness & Avg Tax")
        axes[1].set_xlabel("Players (N)")
        axes[1].set_xticks(ns)
        ax1_r = axes[1].twinx()
        ax1_r.plot(ns, p_df["avg_tax"], "--^", color="#9467bd", linewidth=1.8, label="Avg Tax")
        ax1_r.set_ylabel("Avg Cards Taxed", color="#9467bd")
        axes[1].set_ylabel("|λ₂|", color="#d62728")
        axes[1].grid(alpha=0.25)

        axes[2].plot(ns, p_df["avg_turns"], "-o", color="#1f77b4", linewidth=2, label="Avg Turns")
        axes[2].set_title("Game Length & First-Mover Edge")
        axes[2].set_xlabel("Players (N)")
        axes[2].set_xticks(ns)
        ax2_r = axes[2].twinx()
        ax2_r.plot(ns, p_df["first_mover_edge_pp"], "--s", color="#ff7f0e", linewidth=1.8, label="R1 Edge (pp)")
        ax2_r.set_ylabel("R1 First-Mover Edge (pp)", color="#ff7f0e")
        axes[2].set_ylabel("Avg Turns", color="#1f77b4")
        axes[2].grid(alpha=0.25)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "player_count_scaling.png"), dpi=150)
        plt.close(fig)

    print(f"\nSaved summary CSV and 3 PNG charts to: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 6 Rule-Tweaking & Skill-vs-Luck Sweep.")
    parser.add_argument("--skill-games", type=int, default=2_000, help="Games per variant for Skill-vs-Luck.")
    parser.add_argument("--fairness-games", type=int, default=2_000, help="Games per variant for R1 positional bias.")
    parser.add_argument("--matches", type=int, default=120, help="Markov matches per variant.")
    parser.add_argument("--match-len", type=int, default=40, help="Consecutive games per Markov match.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--ppo-model", type=str, default=None, help="Optional path to Phase 5 MaskablePPO .zip.")
    parser.add_argument("--out", type=str, default="outputs/phase6", help="Output directory.")
    args = parser.parse_args()

    summary_df = run_phase6_sweep(
        skill_games=args.skill_games,
        fairness_games=args.fairness_games,
        markov_matches=args.matches,
        match_len=args.match_len,
        seed=args.seed,
        ppo_model_path=args.ppo_model,
    )
    print_summary(summary_df)
    save_outputs(summary_df, out_dir=args.out)