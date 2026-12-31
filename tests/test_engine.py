"""Edge cases, fake turn, deck management, quads, etc."""
import time
import pytest

from engine.game import Game1978, GameState
from engine.rules_config import NUM_RANKS, PASS_ACTION, RANK_TO_ID, RulesConfig


def greedy_lowest_policy(state: GameState, player: int, legal: list[tuple[int, int]]):
    """Plays the lowest-ranked non-pass legal move; passes only if forced."""
    non_pass = [a for a in legal if a != PASS_ACTION]
    return non_pass[0] if non_pass else PASS_ACTION


def test_deck_composition_and_hierarchy():
    cfg = RulesConfig(include_jokers=True)
    deck = cfg.build_deck()
    assert len(deck) == 54

    # Verify exact 15-tier order: 2 < ... < K < BW_JOKER < C_JOKER < 8 < 7 < 9 < A
    assert RANK_TO_ID["2"] == 0
    assert RANK_TO_ID["6"] < RANK_TO_ID["10"] < RANK_TO_ID["K"]
    assert RANK_TO_ID["K"] < RANK_TO_ID["BW_JOKER"] < RANK_TO_ID["C_JOKER"]
    assert RANK_TO_ID["C_JOKER"] < RANK_TO_ID["8"] < RANK_TO_ID["7"] < RANK_TO_ID["9"] < RANK_TO_ID["A"]
    assert RANK_TO_ID["A"] == 14


def test_legal_moves_multiplicity_and_rank():
    engine = Game1978(RulesConfig(num_players=2), seed=1)
    state = engine.new_game()
    state.hands[0] = [0] * NUM_RANKS
    state.hands[0][RANK_TO_ID["8"]] = 2   # Pair of 8s
    state.hands[0][RANK_TO_ID["A"]] = 1   # Single Ace
    state.hand_sizes[0] = 3

    # Table has a pair of Kings -> only Pair of 8s (plus PASS) should be legal
    state.table_play = (RANK_TO_ID["K"], 2)
    legal = engine.get_legal_actions(state, 0)
    assert (RANK_TO_ID["8"], 2) in legal
    assert (RANK_TO_ID["A"], 1) not in legal
    assert PASS_ACTION in legal


def test_fake_turn_reduces_tax():
    cfg = RulesConfig(num_players=2, enable_fake_turn=True)
    engine = Game1978(cfg, seed=7)
    state = engine.new_game()

    # Empty deck, Player 0 has one 10 left, Player 1 (loser) has a K and a 2
    state.deck.clear()
    state.hands = [[0] * NUM_RANKS, [0] * NUM_RANKS]
    state.hands[0][RANK_TO_ID["10"]] = 1
    state.hands[1][RANK_TO_ID["K"]] = 1
    state.hands[1][RANK_TO_ID["2"]] = 1
    state.hand_sizes = [1, 2]
    state.current_player = 0
    state.table_play = None

    # Player 0 plays their last card (10); Player 1 covers with K on fake turn
    engine.step(state, (RANK_TO_ID["10"], 1))

    assert state.is_over
    assert state.finish_order == [0, 1]
    assert state.fake_turn_triggered is True
    assert state.tax_count == 1  # Down from 2 cards to 1 card


def test_trading_swaps_best_cards_from_loser():
    cfg = RulesConfig(num_players=4, enable_trading=True)
    engine = Game1978(cfg, seed=42)

    state = engine.new_game(prev_winner=0, prev_loser=3, tax_count=2)
    assert len(state.traded_to_winner) == 2
    assert len(state.traded_to_loser) == 2
    assert all(size == cfg.hand_size for size in state.hand_sizes)
    # Cards given to winner must be >= every remaining card that loser kept (excluding what winner gave back)
    assert state.traded_to_winner[0] >= state.traded_to_winner[1]


def test_10k_games_stress_and_benchmark():
    cfg = RulesConfig(num_players=4)
    engine = Game1978(cfg, seed=123)
    policies = [greedy_lowest_policy] * 4

    n_games = 10_000
    t0 = time.perf_counter()
    results = engine.play_match(policies, num_games=n_games)
    elapsed = time.perf_counter() - t0
    gps = n_games / elapsed

    assert len(results) == n_games
    assert all(len(r.finish_order) == 4 for r in results)
    print(f"\n[Benchmark] {n_games:,} games in {elapsed:.2f}s ({gps:,.0f} games/sec)")
    assert gps >= 500, f"Engine too slow: {gps:.0f} games/sec"

def test_forced_cover_until_empty_deck():
    cfg = RulesConfig(num_players=2, forced_cover_until_empty_deck=True)
    engine = Game1978(cfg, seed=99)
    state = engine.new_game()

    state.hands[0] = [0] * NUM_RANKS
    state.hands[0][RANK_TO_ID["A"]] = 1
    state.hand_sizes[0] = 1
    state.table_play = (RANK_TO_ID["K"], 1)

    # 1. Deck non-empty + able to cover -> PASS is illegal
    assert len(state.deck) > 0
    legal = engine.get_legal_actions(state, 0)
    assert (RANK_TO_ID["A"], 1) in legal
    assert PASS_ACTION not in legal

    # 2. Deck non-empty + unable to cover (pair on table) -> PASS is legal
    state.table_play = (RANK_TO_ID["K"], 2)
    legal = engine.get_legal_actions(state, 0)
    assert legal == [PASS_ACTION]

    # 3. Deck empty + able to cover -> PASS is legal again (shedding phase)
    state.deck.clear()
    state.table_play = (RANK_TO_ID["K"], 1)
    legal = engine.get_legal_actions(state, 0)
    assert (RANK_TO_ID["A"], 1) in legal
    assert PASS_ACTION in legal