"""transition matrices, fake turn impact, etc."""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from agents.heuristics import EndgameHoarder
from engine.game import Game1978
from engine.rules_config import RulesConfig


@dataclass
class RegimeMetrics:
    name: str
    label: str
    num_matches: int
    match_len: int
    total_games: int
    transition_counts: np.ndarray  # (4, 4) raw counts
    P: np.ndarray                  # (4, 4) row-stochastic transition matrix
    stationary: np.ndarray         # (4,) steady-state distribution pi
    lambda_2: float                # |second-largest eigenvalue| of P
    spectral_gap: float            # 1 - lambda_2
    mfpt: np.ndarray               # (4, 4) Mean First Passage Time matrix
    avg_tax: float
    fake_turn_rate: float
    tax_counts: dict[int, int]
    tax_snowball_df: pd.DataFrame  # Conditional repeat-win / repeat-loss by tax size k
    win_streaks: np.ndarray
    loss_streaks: np.ndarray
    elapsed_sec: float


def compute_markov_analytics(P: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Computes stationary distribution pi, |lambda_2|, and MFPT matrix M for ergodic P."""
    n = P.shape[0]

    # Stationary distribution: solve (P^T - I) pi = 0 with sum(pi) = 1
    A = P.T - np.eye(n, dtype=np.float64)
    A[-1, :] = 1.0
    b = np.zeros(n, dtype=np.float64)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)

    # Eigenvalues sorted by descending magnitude
    eigvals = np.linalg.eigvals(P)
    mags = np.sort(np.abs(eigvals))[::-1]
    lambda_2 = float(mags[1])

    # Fundamental matrix Z = (I - P + 1 * pi^T)^(-1)
    W = np.tile(pi, (n, 1))
    Z = np.linalg.inv(np.eye(n, dtype=np.float64) - P + W)

    # Mean First Passage Time matrix
    mfpt = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                mfpt[i, j] = 1.0 / pi[j]
            else:
                mfpt[i, j] = (Z[j, j] - Z[i, j]) / pi[j]

    return pi, lambda_2, mfpt


def simulate_regime(
    name: str,
    label: str,
    config: RulesConfig,
    num_matches: int = 400,
    match_len: int = 50,
    seed: int = 42,
) -> RegimeMetrics:
    """Runs `num_matches` consecutive matches of length `match_len` for one rule regime."""
    n = config.num_players
    engine = Game1978(config, seed=seed)
    policies = [EndgameHoarder(name=f"Hoarder_{i}") for i in range(n)]

    trans_counts = np.zeros((n, n), dtype=np.int64)
    max_tax = config.hand_size
    tax_counts = {k: 0 for k in range(max_tax + 1)}

    # Conditional outcomes on game t+1 given tax_t = k
    tax_cond_n = {k: 0 for k in range(max_tax + 1)}
    tax_cond_repeat_win = {k: 0 for k in range(max_tax + 1)}
    tax_cond_repeat_loss = {k: 0 for k in range(max_tax + 1)}
    tax_cond_loser_wins = {k: 0 for k in range(max_tax + 1)}

    total_tax = 0
    fake_turn_triggers = 0
    win_streaks: list[int] = []
    loss_streaks: list[int] = []

    t0 = time.perf_counter()

    for _ in range(num_matches):
        match_results = engine.play_match(policies, num_games=match_len)

        cur_win = [0] * n
        cur_loss = [0] * n
        prev_rank_of_player: list[int] | None = None
        prev_tax: int = 0
        prev_winner: int = -1
        prev_loser: int = -1

        for res in match_results:
            # Map player_id -> finishing rank (0 = 1st/Winner, n-1 = Loser)
            rank_of_player = [0] * n
            for rank_idx, p in enumerate(res.finish_order):
                rank_of_player[p] = rank_idx

            winner = res.finish_order[0]
            loser = res.finish_order[-1]

            total_tax += res.tax_count
            if res.fake_turn_triggered:
                fake_turn_triggers += 1
            t_bucket = min(res.tax_count, max_tax)
            tax_counts[t_bucket] += 1

            # Record rank transitions from game t-1 -> game t
            if prev_rank_of_player is not None:
                for p in range(n):
                    trans_counts[prev_rank_of_player[p], rank_of_player[p]] += 1

                k = min(prev_tax, max_tax)
                tax_cond_n[k] += 1
                if winner == prev_winner:
                    tax_cond_repeat_win[k] += 1
                if loser == prev_loser:
                    tax_cond_repeat_loss[k] += 1
                if winner == prev_loser:
                    tax_cond_loser_wins[k] += 1

            # Update win/loss streaks for each player
            for p in range(n):
                if p == winner:
                    cur_win[p] += 1
                elif cur_win[p] > 0:
                    win_streaks.append(cur_win[p])
                    cur_win[p] = 0

                if p == loser:
                    cur_loss[p] += 1
                elif cur_loss[p] > 0:
                    loss_streaks.append(cur_loss[p])
                    cur_loss[p] = 0

            prev_rank_of_player = rank_of_player
            prev_tax = res.tax_count
            prev_winner = winner
            prev_loser = loser

        # Flush active streaks at end of match
        for p in range(n):
            if cur_win[p] > 0:
                win_streaks.append(cur_win[p])
            if cur_loss[p] > 0:
                loss_streaks.append(cur_loss[p])

    elapsed = time.perf_counter() - t0
    total_games = num_matches * match_len

    P = trans_counts / trans_counts.sum(axis=1, keepdims=True)
    pi, lambda_2, mfpt = compute_markov_analytics(P)

    snowball_rows = []
    for k in range(max_tax + 1):
        obs = tax_cond_n[k]
        snowball_rows.append(
            {
                "regime": name,
                "tax_size": k,
                "observations": obs,
                "tax_freq": tax_counts[k] / total_games,
                "repeat_winner_prob": tax_cond_repeat_win[k] / obs if obs else np.nan,
                "repeat_loser_prob": tax_cond_repeat_loss[k] / obs if obs else np.nan,
                "loser_to_winner_prob": tax_cond_loser_wins[k] / obs if obs else np.nan,
            }
        )

    return RegimeMetrics(
        name=name,
        label=label,
        num_matches=num_matches,
        match_len=match_len,
        total_games=total_games,
        transition_counts=trans_counts,
        P=P,
        stationary=pi,
        lambda_2=lambda_2,
        spectral_gap=1.0 - lambda_2,
        mfpt=mfpt,
        avg_tax=total_tax / total_games,
        fake_turn_rate=fake_turn_triggers / total_games,
        tax_counts=tax_counts,
        tax_snowball_df=pd.DataFrame(snowball_rows),
        win_streaks=np.array(win_streaks, dtype=np.int64),
        loss_streaks=np.array(loss_streaks, dtype=np.int64),
        elapsed_sec=elapsed,
    )


def run_phase4_study(
    num_matches: int = 400,
    match_len: int = 50,
    seed: int = 42,
) -> dict[str, RegimeMetrics]:
    """Runs all three Phase 4 Markov regimes under matched seeds."""
    specs = [
        (
            "fake_turn_on",
            "Standard (Fake Turn ON)",
            RulesConfig(num_players=4, enable_trading=True, enable_fake_turn=True),
        ),
        (
            "fake_turn_off",
            "No Fake Turn (Fake Turn OFF)",
            RulesConfig(num_players=4, enable_trading=True, enable_fake_turn=False),
        ),
        (
            "no_trading",
            "Control (No Trade, Lead Only)",
            RulesConfig(num_players=4, enable_trading=False, enable_fake_turn=True),
        ),
    ]
    return {
        name: simulate_regime(
            name=name,
            label=label,
            config=cfg,
            num_matches=num_matches,
            match_len=match_len,
            seed=seed,
        )
        for name, label, cfg in specs
    }


def _streak_survival(streaks: np.ndarray, max_k: int = 8) -> dict[int, float]:
    return {k: float(np.mean(streaks >= k)) for k in range(1, max_k + 1)}


def print_summary(results: dict[str, RegimeMetrics]) -> None:
    total_games = sum(r.total_games for r in results.values())
    total_time = sum(r.elapsed_sec for r in results.values())
    gps = total_games / total_time

    print(
        f"\n=== Phase 4: Multi-Game Markov Tax Economy "
        f"({total_games:,} total games in {total_time:.2f}s | {gps:,.0f} games/s) ==="
    )

    # 1. Headline Regime Comparison Table
    rows = []
    for r in results.values():
        rows.append(
            {
                "Regime": r.label,
                "AvgTax": r.avg_tax,
                "FakeTurn%": r.fake_turn_rate * 100.0,
                "P(1->1)%": r.P[0, 0] * 100.0,
                "P(4->4)%": r.P[3, 3] * 100.0,
                "P(4->1)%": r.P[3, 0] * 100.0,
                "|lambda_2|": r.lambda_2,
                "MFPT(4->1)": r.mfpt[3, 0],
                "AvgWinStrk": float(r.win_streaks.mean()),
                "AvgLossStrk": float(r.loss_streaks.mean()),
            }
        )
    print("\n1. Regime Comparison (Mobility, Stickiness & Tax Economy)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 2. Full 4x4 Transition Matrices
    rank_labels = ["1st (Win)", "2nd", "3rd", "4th (Lose)"]
    for key in ("fake_turn_on", "fake_turn_off", "no_trading"):
        r = results[key]
        df_p = pd.DataFrame(r.P * 100.0, index=rank_labels, columns=rank_labels)
        print(f"\n2. Transition Matrix P_ij (%) — {r.label}")
        print(df_p.round(2).to_string())

    # 3. Tax Size Dose-Response (Standard Rules)
    on_df = results["fake_turn_on"].tax_snowball_df.copy()
    for col in ("tax_freq", "repeat_winner_prob", "repeat_loser_prob", "loser_to_winner_prob"):
        on_df[col] = on_df[col] * 100.0
    print("\n3. Tax Dose-Response Curve — Standard (Fake Turn ON) [%]")
    print(
        on_df[
            [
                "tax_size",
                "observations",
                "tax_freq",
                "repeat_winner_prob",
                "repeat_loser_prob",
                "loser_to_winner_prob",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


def save_outputs(
    results: dict[str, RegimeMetrics], out_dir: str = "outputs/phase4"
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Export summary CSVs
    trans_rows = []
    snowball_frames = []
    streak_rows = []

    for r in results.values():
        snowball_frames.append(r.tax_snowball_df)
        for i in range(r.P.shape[0]):
            for j in range(r.P.shape[1]):
                trans_rows.append(
                    {
                        "regime": r.name,
                        "from_rank": i + 1,
                        "to_rank": j + 1,
                        "count": int(r.transition_counts[i, j]),
                        "prob": float(r.P[i, j]),
                        "mfpt": float(r.mfpt[i, j]),
                    }
                )
        win_surv = _streak_survival(r.win_streaks, max_k=8)
        loss_surv = _streak_survival(r.loss_streaks, max_k=8)
        for k in range(1, 9):
            streak_rows.append(
                {
                    "regime": r.name,
                    "streak_len": k,
                    "win_survival": win_surv[k],
                    "loss_survival": loss_surv[k],
                }
            )

    pd.DataFrame(trans_rows).to_csv(
        os.path.join(out_dir, "markov_transitions.csv"), index=False
    )
    pd.concat(snowball_frames, ignore_index=True).to_csv(
        os.path.join(out_dir, "tax_snowball_by_size.csv"), index=False
    )
    pd.DataFrame(streak_rows).to_csv(
        os.path.join(out_dir, "streak_survival.csv"), index=False
    )

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Info] matplotlib not installed; skipped PNG charts (CSVs saved).")
        return

    rank_labels = ["1st", "2nd", "3rd", "4th"]

    # Chart 1: Side-by-Side Markov Transition Heatmaps (ON vs OFF vs Diff)
    r_on = results["fake_turn_on"]
    r_off = results["fake_turn_off"]
    diff_pp = (r_off.P - r_on.P) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    panels = [
        (r_on.P * 100.0, f"Fake Turn ON\n(|λ₂|={r_on.lambda_2:.3f})", "Blues", 15, 45, "{:.1f}%"),
        (r_off.P * 100.0, f"Fake Turn OFF\n(|λ₂|={r_off.lambda_2:.3f})", "Blues", 15, 45, "{:.1f}%"),
        (diff_pp, "Delta (OFF - ON, pp)\nFake Turn Dampening", "RdBu_r", -6, 6, "{:+.1f}"),
    ]
    for ax, (mat, title, cmap, vmin, vmax, fmt) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(4))
        ax.set_xticklabels(rank_labels)
        ax.set_yticks(range(4))
        ax.set_yticklabels(rank_labels)
        ax.set_xlabel("Next Game Rank")
        ax.set_ylabel("Current Game Rank")
        ax.set_title(title)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "markov_transition_heatmaps.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Tax-Size Distribution & Snowball Dose-Response Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    df_on = r_on.tax_snowball_df
    df_off = r_off.tax_snowball_df
    x = np.arange(len(df_on))
    w = 0.38

    ax1.bar(x - w / 2, df_on["tax_freq"] * 100.0, width=w, label=f"Fake Turn ON (μ={r_on.avg_tax:.2f})")
    ax1.bar(x + w / 2, df_off["tax_freq"] * 100.0, width=w, label=f"Fake Turn OFF (μ={r_off.avg_tax:.2f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(k) for k in df_on["tax_size"]])
    ax1.set_xlabel("Cards Taxed (Loser Remaining Hand)")
    ax1.set_ylabel("Frequency (%)")
    ax1.set_title("Tax-Size Distribution: Fake Turn ON vs. OFF")
    ax1.legend()

    valid_on = df_on[df_on["observations"] >= 50]
    ax2.plot(
        valid_on["tax_size"],
        valid_on["repeat_winner_prob"] * 100.0,
        marker="o",
        linewidth=2,
        label="Repeat Winner P(1→1 | tax=k)",
    )
    ax2.plot(
        valid_on["tax_size"],
        valid_on["repeat_loser_prob"] * 100.0,
        marker="s",
        linewidth=2,
        label="Repeat Loser P(4→4 | tax=k)",
    )
    ax2.plot(
        valid_on["tax_size"],
        valid_on["loser_to_winner_prob"] * 100.0,
        marker="^",
        linewidth=2,
        label="Loser Rebound P(4→1 | tax=k)",
    )
    ax2.axhline(25.0, color="gray", linestyle="--", linewidth=1, label="Fair Baseline (25%)")
    ax2.set_xlabel("Cards Traded Before Game t+1")
    ax2.set_ylabel("Next-Game Probability (%)")
    ax2.set_title("Tax Dose-Response Curve (Fake Turn ON)")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "tax_distribution_and_snowball.png"), dpi=150)
    plt.close(fig)

    # Chart 3: Win & Loss Streak Survival Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ks = np.arange(1, 8)
    iid_baseline = 0.25 ** (ks - 1) * 100.0

    for key, style in [
        ("fake_turn_on", "-o"),
        ("fake_turn_off", "-s"),
        ("no_trading", "--^"),
    ]:
        r = results[key]
        w_surv = [_streak_survival(r.win_streaks, 7)[k] * 100.0 for k in ks]
        l_surv = [_streak_survival(r.loss_streaks, 7)[k] * 100.0 for k in ks]
        ax1.plot(ks, w_surv, style, linewidth=2, label=r.label)
        ax2.plot(ks, l_surv, style, linewidth=2, label=r.label)

    ax1.plot(ks, iid_baseline, ":", color="gray", linewidth=1.5, label="i.i.d. 25% Baseline")
    ax2.plot(ks, iid_baseline, ":", color="gray", linewidth=1.5, label="i.i.d. 25% Baseline")

    ax1.set_yscale("log")
    ax2.set_yscale("log")
    ax1.set_xlabel("Streak Length k (Games)")
    ax2.set_xlabel("Streak Length k (Games)")
    ax1.set_ylabel("P(Streak ≥ k) [%, log scale]")
    ax1.set_title("Winning Streak Survival Curve")
    ax2.set_title("Losing Streak Survival Curve")
    ax1.legend()
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "streak_survival_curves.png"), dpi=150)
    plt.close(fig)

    print(f"\nSaved CSVs and 3 PNG charts to: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 4 Markov Tax Economy study.")
    parser.add_argument("--matches", type=int, default=400, help="Matches per regime.")
    parser.add_argument("--match-len", type=int, default=50, help="Consecutive games per match.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", type=str, default="outputs/phase4", help="Output directory.")
    args = parser.parse_args()

    res = run_phase4_study(
        num_matches=args.matches,
        match_len=args.match_len,
        seed=args.seed,
    )
    print_summary(res)
    save_outputs(res, out_dir=args.out)