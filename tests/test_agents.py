from agents.arena import run_arena
from agents.heuristics import (
    CardCounter,
    ComboPreserver,
    EndgameHoarder,
    GreedyBot,
    RandomBot,
)
from engine.game import Game1978
from engine.rules_config import RulesConfig


def _all_bots():
    return [
        RandomBot(seed=1),
        GreedyBot(),
        ComboPreserver(),
        EndgameHoarder(),
        CardCounter(),
    ]


def test_all_bots_play_legal_moves_standard_and_forced_cover():
    for forced_cover in (False, True):
        cfg = RulesConfig(num_players=4, forced_cover_until_empty_deck=forced_cover)
        engine = Game1978(cfg, seed=7)
        bots = _all_bots()[:4]

        for _ in range(50):
            state = engine.new_game()
            while not state.is_over:
                p = state.current_player
                legal = engine.get_legal_actions(state, p)
                action = bots[p](state, p, legal)
                assert action in legal, f"{bots[p].name} returned illegal move {action}"
                engine.step(state, action)


def test_heuristics_beat_random_in_arena():
    report = run_arena(_all_bots(), RulesConfig(num_players=4), num_games=1_000, seed=42)
    random_elo = report.stats["RandomBot"].elo
    for name in ("GreedyBot", "ComboPreserver", "EndgameHoarder", "CardCounter"):
        assert report.stats[name].elo > random_elo, (
            f"{name} ({report.stats[name].elo:.1f}) failed to beat RandomBot ({random_elo:.1f})"
        )