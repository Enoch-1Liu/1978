from analysis.card_equity import VALID_COMBOS, run_phase3_simulation


def test_phase3_pipeline_smoke():
    res = run_phase3_simulation(num_games=300, seed=7)

    # All 54 combos x 3 phases present
    assert len(res.combo_df) == len(VALID_COMBOS) * 3
    assert res.combo_df["observations"].sum() > 0

    # Win rates bounded in [0, 1]
    valid_gw = res.combo_df["game_win_rate"].dropna()
    assert ((valid_gw >= 0.0) & (valid_gw <= 1.0)).all()

    # Round 1 seat win rates should average close to 0.25 across 4 seats
    r1 = res.seat_df[res.seat_df["bucket"] == "round_1"]
    assert len(r1) == 4
    assert abs(r1["game_win_rate"].mean() - 0.25) < 0.01