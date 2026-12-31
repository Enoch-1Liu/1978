from analysis.rule_sweep import RuleVariant, run_phase6_sweep
from engine.rules_config import RulesConfig


def test_phase6_rule_sweep_smoke():
    variants = [
        RuleVariant("baseline", "Standard", "baseline", RulesConfig(num_players=4)),
        RuleVariant("forced_cover", "Forced Cover", "rule_tweak", RulesConfig(num_players=4, forced_cover_until_empty_deck=True)),
        RuleVariant("players_3", "3 Players", "player_count", RulesConfig(num_players=3)),
        RuleVariant("players_5", "5 Players", "player_count", RulesConfig(num_players=5)),
    ]
    df = run_phase6_sweep(
        variants=variants,
        skill_games=120,
        fairness_games=120,
        markov_matches=15,
        match_len=20,
        seed=7,
    )

    assert len(df) == 4
    # EndgameHoarder should clearly outperform RandomBot on every variant
    assert (df["skill_index"] > 0.35).all()
    assert (df["skill_index"] <= 1.0).all()
    # Ergodic Markov chain bounds
    assert ((df["lambda_2"] >= 0.0) & (df["lambda_2"] < 1.0)).all()
    assert (df["avg_turns"] > 0).all()