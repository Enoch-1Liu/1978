from __future__ import annotations
"""PPO/DQN/CFR reinforcement learning agents"""
"""python -m agents.rl_agent --timesteps 200000 --eval-interval 25000 --eval-games 500 --arena-games 4000"""
import argparse
import os
import time
from typing import Optional

import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from agents.arena import print_report, run_arena
from agents.base import BaseAgent
from agents.heuristics import (
    CardCounter,
    ComboPreserver,
    EndgameHoarder,
    GreedyBot,
    RandomBot,
)
from agents.rl_env import (
    Game1978Env,
    ID_TO_ACTION,
    build_action_mask,
    encode_observation,
)
from engine.game import Action, Game1978, GameState
from engine.rules_config import NUM_RANKS, PASS_ACTION, RANK_NAMES, RulesConfig


class RLAgent(BaseAgent):
    """Wraps a trained MaskablePPO policy for use in Game1978 and the Elo Arena."""

    def __init__(
        self,
        model: MaskablePPO,
        deterministic: bool = True,
        name: str = "MaskablePPO",
    ):
        super().__init__(name=name)
        self.model = model
        self.deterministic = deterministic

    @classmethod
    def load(
        cls,
        path: str,
        deterministic: bool = True,
        name: str = "MaskablePPO",
    ) -> "RLAgent":
        model = MaskablePPO.load(path)
        return cls(model=model, deterministic=deterministic, name=name)

    def select_action(
        self, state: GameState, player: int, legal_actions: list[Action]
    ) -> Action:
        if len(legal_actions) == 1:
            return legal_actions[0]
        obs = encode_observation(state, player)
        mask = build_action_mask(legal_actions)
        action_id, _ = self.model.predict(
            obs, action_masks=mask, deterministic=self.deterministic
        )
        return ID_TO_ACTION[int(action_id)]


def _mask_fn(env: Game1978Env) -> np.ndarray:
    return env.action_masks()


def evaluate_vs_hoarders(
    agent: BaseAgent,
    num_games: int = 500,
    seed: int = 999,
) -> dict[str, float]:
    """Benchmarks `agent` seated against 3x EndgameHoarder with randomized seats."""
    cfg = RulesConfig(num_players=4)
    engine = Game1978(cfg, seed=seed)
    rng = np.random.default_rng(seed)

    wins = 0
    losses = 0
    rank_sum = 0

    for _ in range(num_games):
        seat = int(rng.integers(0, 4))
        policies: list[BaseAgent] = [
            EndgameHoarder(name=f"H{i}") for i in range(4)
        ]
        policies[seat] = agent
        res = engine.play_game(policies)
        rank = res.finish_order.index(seat) + 1
        rank_sum += rank
        if rank == 1:
            wins += 1
        elif rank == 4:
            losses += 1

    return {
        "win_rate": wins / num_games,
        "loss_rate": losses / num_games,
        "avg_rank": rank_sum / num_games,
    }


def inspect_policy(
    agent: BaseAgent,
    num_games: int = 1_500,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inspects when `agent` chooses to pass (by phase, lowest legal cover rank, and combo split)."""
    cfg = RulesConfig(num_players=4)
    engine = Game1978(cfg, seed=seed)
    rng = np.random.default_rng(seed)

    phase_stats = {
        p: {"voluntary_opps": 0, "passes": 0, "split_only_opps": 0, "split_only_passes": 0}
        for p in ("early", "mid", "endgame")
    }
    rank_opps = np.zeros(NUM_RANKS, dtype=np.int64)
    rank_passes = np.zeros(NUM_RANKS, dtype=np.int64)

    for _ in range(num_games):
        seat = int(rng.integers(0, 4))
        policies: list[BaseAgent] = [
            EndgameHoarder(name=f"H{i}") for i in range(4)
        ]
        policies[seat] = agent
        state = engine.new_game()

        while not state.is_over:
            p = state.current_player
            legal = engine.get_legal_actions(state, p)
            action = policies[p](state, p, legal)

            if p == seat and state.table_play is not None and PASS_ACTION in legal:
                non_pass = [a for a in legal if a != PASS_ACTION]
                if non_pass:
                    deck_left = len(state.deck)
                    phase = "early" if deck_left >= 18 else ("mid" if deck_left > 0 else "endgame")
                    chose_pass = int(action == PASS_ACTION)

                    phase_stats[phase]["voluntary_opps"] += 1
                    phase_stats[phase]["passes"] += chose_pass

                    # Check if every legal cover forces breaking a pair/trip/quad
                    hand = state.hands[p]
                    intact = [a for a in non_pass if hand[a[0]] == a[1]]
                    if not intact:
                        phase_stats[phase]["split_only_opps"] += 1
                        phase_stats[phase]["split_only_passes"] += chose_pass

                    # Lowest legal covering rank (early + mid game only to inspect hoarding cutoff)
                    if deck_left > 0:
                        min_rank = min(a[0] for a in non_pass)
                        rank_opps[min_rank] += 1
                        rank_passes[min_rank] += chose_pass

            engine.step(state, action)

    phase_rows = []
    for phase in ("early", "mid", "endgame"):
        s = phase_stats[phase]
        phase_rows.append(
            {
                "phase": phase,
                "voluntary_opps": s["voluntary_opps"],
                "pass_rate_pct": (s["passes"] / s["voluntary_opps"] * 100.0)
                if s["voluntary_opps"]
                else np.nan,
                "split_only_opps": s["split_only_opps"],
                "split_only_pass_pct": (
                    s["split_only_passes"] / s["split_only_opps"] * 100.0
                )
                if s["split_only_opps"]
                else np.nan,
            }
        )

    rank_rows = []
    for r in range(NUM_RANKS):
        obs = int(rank_opps[r])
        rank_rows.append(
            {
                "rank_id": r,
                "rank": RANK_NAMES[r],
                "opportunities": obs,
                "pass_rate_pct": (rank_passes[r] / obs * 100.0) if obs else np.nan,
            }
        )

    return pd.DataFrame(phase_rows), pd.DataFrame(rank_rows)


def train_phase5(
    total_timesteps: int = 200_000,
    eval_interval: int = 25_000,
    eval_games: int = 500,
    seed: int = 42,
    out_dir: str = "outputs/phase5",
) -> tuple[MaskablePPO, pd.DataFrame]:
    """Trains MaskablePPO with a 2-stage curriculum (Heuristics -> Self-Play League)."""
    os.makedirs(out_dir, exist_ok=True)
    snap_dir = os.path.join(out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    # Stage 1 pool: diverse heuristics
    base_env = Game1978Env(
        config=RulesConfig(num_players=4),
        opponent_pool=[GreedyBot, ComboPreserver, EndgameHoarder, CardCounter],
        seed=seed,
    )
    env = ActionMasker(base_env, _mask_fn)

    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.015,
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        verbose=0,
    )

    history_rows = []
    snapshots: list[str] = []
    steps_done = 0
    stage2_start = total_timesteps // 2
    t0 = time.perf_counter()

    # Evaluate untrained baseline (step 0)
    init_metrics = evaluate_vs_hoarders(
        RLAgent(model, deterministic=True), num_games=eval_games, seed=seed + 1
    )
    history_rows.append({"timesteps": 0, "stage": "init", **init_metrics})
    print(
        f"[Step {0:>7,}] Win% vs 3xHoarder: {init_metrics['win_rate']*100:5.1f}% | "
        f"AvgRank: {init_metrics['avg_rank']:.2f}"
    )

    while steps_done < total_timesteps:
        chunk = min(eval_interval, total_timesteps - steps_done)
        stage = "heuristics" if steps_done < stage2_start else "selfplay_league"

        model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        steps_done += chunk

        eval_metrics = evaluate_vs_hoarders(
            RLAgent(model, deterministic=True),
            num_games=eval_games,
            seed=seed + steps_done,
        )
        history_rows.append({"timesteps": steps_done, "stage": stage, **eval_metrics})
        elapsed = time.perf_counter() - t0
        print(
            f"[Step {steps_done:>7,} | {stage:<15} | {elapsed:5.1f}s] "
            f"Win% vs 3xHoarder: {eval_metrics['win_rate']*100:5.1f}% | "
            f"Loss%: {eval_metrics['loss_rate']*100:5.1f}% | "
            f"AvgRank: {eval_metrics['avg_rank']:.2f}"
        )

        # Enter Stage 2: add frozen self-play snapshots alongside top heuristics
        if steps_done >= stage2_start:
            snap_path = os.path.join(snap_dir, f"ppo_step_{steps_done}.zip")
            model.save(snap_path)
            snapshots.append(snap_path)
            # up to 3 most recent snapshots in the league
            active_snaps = snapshots[-3:]
            loaded_snaps = [MaskablePPO.load(p) for p in active_snaps]

            league_pool = [GreedyBot, EndgameHoarder, CardCounter]
            for snap_model in loaded_snaps:
                league_pool.append(
                    lambda m=snap_model: RLAgent(m, deterministic=False, name="SelfPlaySnap")
                )
            base_env.set_opponent_pool(league_pool)

    final_model_path = os.path.join(out_dir, "maskable_ppo_1978.zip")
    model.save(final_model_path)

    hist_df = pd.DataFrame(history_rows)
    hist_df.to_csv(os.path.join(out_dir, "learning_curve.csv"), index=False)
    return model, hist_df


def save_charts(
    hist_df: pd.DataFrame,
    rl_rank_df: pd.DataFrame,
    hoarder_rank_df: pd.DataFrame,
    out_dir: str = "outputs/phase5",
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Info] matplotlib not installed; skipped PNG charts (CSVs saved).")
        return

    # Chart 1: Learning Curve vs 3x EndgameHoarder
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        hist_df["timesteps"] / 1000.0,
        hist_df["win_rate"] * 100.0,
        marker="o",
        linewidth=2,
        label="MaskablePPO Win Rate (%)",
    )
    ax.axhline(25.0, color="gray", linestyle="--", linewidth=1.2, label="Parity vs 3x Hoarder (25%)")
    ax.set_xlabel("Training Timesteps (thousands)")
    ax.set_ylabel("Win Rate vs. 3x EndgameHoarder (%)")
    ax.set_title("Phase 5: MaskablePPO Learning Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "learning_curve.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Policy Inspection — Pass Rate by Lowest Legal Cover Rank (Early/Mid Game)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    x = np.arange(NUM_RANKS)
    w = 0.38
    ax.bar(
        x - w / 2,
        rl_rank_df["pass_rate_pct"].fillna(0.0),
        width=w,
        label="MaskablePPO (Learned)",
    )
    ax.bar(
        x + w / 2,
        hoarder_rank_df["pass_rate_pct"].fillna(0.0),
        width=w,
        label="EndgameHoarder (Rule-Based)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(RANK_NAMES, rotation=45, ha="right")
    ax.set_ylabel("Voluntary Pass Rate (%)")
    ax.set_xlabel("Lowest Legal Covering Rank (Deck > 0)")
    ax.set_title("Policy Inspection: When Does the AI Choose to Pass?")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "policy_inspection.png"), dpi=150)
    plt.close(fig)

    print(f"\nSaved model, CSVs, and 2 PNG charts to: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & evaluate Phase 5 MaskablePPO agent.")
    parser.add_argument("--timesteps", type=int, default=200_000, help="Total RL training steps.")
    parser.add_argument("--eval-interval", type=int, default=25_000, help="Steps between evals.")
    parser.add_argument("--eval-games", type=int, default=500, help="Eval games per checkpoint.")
    parser.add_argument("--arena-games", type=int, default=4_000, help="Final 6-bot Arena games.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", type=str, default="outputs/phase5", help="Output directory.")
    args = parser.parse_args()

    model, hist_df = train_phase5(
        total_timesteps=args.timesteps,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        seed=args.seed,
        out_dir=args.out,
    )

    rl_agent = RLAgent(model=model, deterministic=True, name="MaskablePPO")

    # 1. Full 6-Bot Elo Arena Tournament
    bot_pool = [
        RandomBot(seed=101),
        GreedyBot(),
        ComboPreserver(),
        EndgameHoarder(),
        CardCounter(),
        rl_agent,
    ]
    report = run_arena(
        bot_pool,
        config=RulesConfig(num_players=4),
        num_games=args.arena_games,
        seed=args.seed,
    )
    print_report(report, title="Phase 5: MaskablePPO vs. Heuristic Bot Arena")

    # 2. Policy Inspection: Learned Passing Discipline vs. EndgameHoarder
    rl_phase_df, rl_rank_df = inspect_policy(rl_agent, num_games=1_500, seed=args.seed)
    _, hoarder_rank_df = inspect_policy(EndgameHoarder(), num_games=1_500, seed=args.seed)

    print("\n=== Policy Inspection: Voluntary Pass Rate by Game Phase (MaskablePPO) ===")
    print(rl_phase_df.round(2).to_string(index=False))

    print("\n=== Policy Inspection: Pass Rate by Lowest Legal Cover Rank (Deck > 0) ===")
    comp_df = pd.DataFrame(
        {
            "Rank": rl_rank_df["rank"],
            "Opps": rl_rank_df["opportunities"],
            "PPO_Pass%": rl_rank_df["pass_rate_pct"],
            "Hoarder_Pass%": hoarder_rank_df["pass_rate_pct"],
        }
    )
    print(comp_df.round(1).to_string(index=False))

    rl_phase_df.to_csv(os.path.join(args.out, "policy_pass_by_phase.csv"), index=False)
    comp_df.to_csv(os.path.join(args.out, "policy_pass_by_rank.csv"), index=False)
    save_charts(hist_df, rl_rank_df, hoarder_rank_df, out_dir=args.out)