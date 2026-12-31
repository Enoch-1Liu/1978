"""State machine, deck, rounds, trading, and game flow management"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from engine.rules_config import NUM_RANKS, PASS_ACTION, RulesConfig

Action = tuple[int, int]  # (rank_id, count), or PASS_ACTION = (-1, 0)
PolicyFn = Callable[["GameState", int, list[Action]], Action]
TradeReturnFn = Callable[[list[int], int], list[int]]


def default_winner_return_cards(hand: list[int], count: int) -> list[int]:
    """Rational baseline: winner returns their lowest-ranked singletons first."""
    temp_hand = hand.copy()
    returned: list[int] = []

    # First pass: return lowest singletons (avoid breaking pairs/trips)
    for r in range(NUM_RANKS):
        if len(returned) == count:
            break
        if temp_hand[r] == 1:
            temp_hand[r] -= 1
            returned.append(r)

    # Second pass: return remaining lowest cards if more are needed
    for r in range(NUM_RANKS):
        while temp_hand[r] > 0 and len(returned) < count:
            temp_hand[r] -= 1
            returned.append(r)

    return returned


@dataclass
class GameResult:
    """Summary of a single completed game of 1978."""
    finish_order: list[int]         # Player IDs from 1st (winner) to Nth (loser)
    tax_count: int                  # Loser's remaining cards after fake-turn check
    fake_turn_triggered: bool       # Whether the loser covered the 2nd-to-last play
    total_turns: int
    total_rounds: int
    traded_to_winner: list[int] = field(default_factory=list)
    traded_to_loser: list[int] = field(default_factory=list)


@dataclass
class GameState:
    """Mutable state of an active game of 1978."""
    config: RulesConfig
    hands: list[list[int]]          # hands[player][rank_id] = count
    hand_sizes: list[int]           # Cached total cards per player
    deck: list[int]                 # Remaining draw pile (pop from end)
    discard_counts: list[int]       # Cards already played (for CardCounter/RL)
    current_player: int
    table_play: Optional[Action] = None
    last_play_player: Optional[int] = None
    passed_in_round: set[int] = field(default_factory=set)
    passed_since_play: set[int] = field(default_factory=set)
    finish_order: list[int] = field(default_factory=list)
    total_turns: int = 0
    total_rounds: int = 1
    fake_turn_triggered: bool = False
    tax_count: int = 0
    traded_to_winner: list[int] = field(default_factory=list)
    traded_to_loser: list[int] = field(default_factory=list)

    @property
    def is_over(self) -> bool:
        return len(self.finish_order) == self.config.num_players

    def next_seat(self, player: int, step: int = 1) -> int:
        direction = 1 if self.config.clockwise else -1
        return (player + direction * step) % self.config.num_players


class Game1978:
    """Headless simulation engine for single games and multi-game matches."""

    def __init__(self, config: Optional[RulesConfig] = None, seed: Optional[int] = None):
        self.config = config or RulesConfig()
        self.rng = random.Random(seed)

    def new_game(
        self,
        prev_winner: Optional[int] = None,
        prev_loser: Optional[int] = None,
        tax_count: int = 0,
        winner_return_fn: TradeReturnFn = default_winner_return_cards,
    ) -> GameState:
        """Deals a fresh game and executes the loser-to-winner card trade if applicable."""
        cfg = self.config
        deck = cfg.build_deck()
        self.rng.shuffle(deck)

        hands = [[0] * NUM_RANKS for _ in range(cfg.num_players)]
        hand_sizes = [0] * cfg.num_players

        for p in range(cfg.num_players):
            for _ in range(cfg.hand_size):
                if deck:
                    card = deck.pop()
                    hands[p][card] += 1
                    hand_sizes[p] += 1

        traded_to_winner: list[int] = []
        traded_to_loser: list[int] = []

        if (
            cfg.enable_trading
            and tax_count > 0
            and prev_winner is not None
            and prev_loser is not None
            and prev_winner != prev_loser
        ):
            actual_tax = min(tax_count, hand_sizes[prev_loser], hand_sizes[prev_winner])

            # 1. Loser surrenders their highest-ranked cards
            for r in range(NUM_RANKS - 1, -1, -1):
                while hands[prev_loser][r] > 0 and len(traded_to_winner) < actual_tax:
                    hands[prev_loser][r] -= 1
                    traded_to_winner.append(r)

            # 2. Winner selects cards to give back (from their pre-trade hand)
            traded_to_loser = winner_return_fn(hands[prev_winner], actual_tax)
            for r in traded_to_loser:
                hands[prev_winner][r] -= 1

            # 3. Complete the swap
            for r in traded_to_winner:
                hands[prev_winner][r] += 1
            for r in traded_to_loser:
                hands[prev_loser][r] += 1

        starter = prev_winner if prev_winner is not None else self.rng.randrange(cfg.num_players)

        return GameState(
            config=cfg,
            hands=hands,
            hand_sizes=hand_sizes,
            deck=deck,
            discard_counts=[0] * NUM_RANKS,
            current_player=starter,
            traded_to_winner=traded_to_winner,
            traded_to_loser=traded_to_loser,
        )

    @staticmethod
    def get_legal_actions(state: GameState, player: int) -> list[Action]:
        """Returns all legal moves for `player`. Cannot pass when leading a round."""
        hand = state.hands[player]
        moves: list[Action] = []

        if state.table_play is None:
            # Leading the round: play any single, pair, triplet, or quadruplet
            for r in range(NUM_RANKS):
                cnt = hand[r]
                if cnt > 0:
                    for c in range(1, cnt + 1):
                        moves.append((r, c))
        else:
            table_rank, table_count = state.table_play
            for r in range(table_rank + 1, NUM_RANKS):
                if hand[r] >= table_count:
                    moves.append((r, table_count))

            can_pass = True
            if state.config.forced_cover_until_empty_deck and len(state.deck) > 0 and len(moves) > 0:
                can_pass = False
            if can_pass:
                moves.append(PASS_ACTION)

        return moves

    def step(self, state: GameState, action: Action) -> None:
        """Applies one player action and advances round/game state."""
        p = state.current_player
        state.total_turns += 1

        if action == PASS_ACTION:
            state.passed_since_play.add(p)
            if state.config.pass_locks_out_round:
                state.passed_in_round.add(p)
        else:
            rank, count = action
            state.hands[p][rank] -= count
            state.hand_sizes[p] -= count
            state.discard_counts[rank] += count
            state.table_play = action
            state.last_play_player = p
            state.passed_since_play.clear()

            # Check if player emptied their hand while the deck is empty
            if state.hand_sizes[p] == 0 and len(state.deck) == 0:
                if p not in state.finish_order:
                    state.finish_order.append(p)

                # Check if only 1 player remains (the Loser)
                if len(state.finish_order) == state.config.num_players - 1:
                    self._resolve_endgame(state)
                    return

        # Advance to next eligible player, or resolve the round if everyone passed
        next_p = self._find_next_eligible_player(state, p)
        if next_p is None:
            self._end_round(state)
        else:
            state.current_player = next_p

    def _find_next_eligible_player(self, state: GameState, after_player: int) -> Optional[int]:
        """Finds the next player who can act in the current round, or None if round is over."""
        n = state.config.num_players
        for step in range(1, n + 1):
            cand = state.next_seat(after_player, step)
            if cand == state.last_play_player:
                # Turn cycled all the way back to the last player who played
                return None
            if cand in state.finish_order:
                continue
            if state.hand_sizes[cand] == 0:
                continue
            if cand in state.passed_since_play:
                continue
            if state.config.pass_locks_out_round and cand in state.passed_in_round:
                continue
            return cand
        return None

    def _end_round(self, state: GameState) -> None:
        """Refills hands in seating order from the round winner and starts the next round."""
        winner = state.last_play_player
        assert winner is not None
        cfg = state.config

        # Build draw order starting from the round winner
        draw_order = [state.next_seat(winner, i) for i in range(cfg.num_players)]
        if cfg.reverse_draw_order:
            draw_order.reverse()

        for p in draw_order:
            if p in state.finish_order:
                continue
            needed = cfg.hand_size - state.hand_sizes[p]
            while needed > 0 and state.deck:
                card = state.deck.pop()
                state.hands[p][card] += 1
                state.hand_sizes[p] += 1
                needed -= 1

        # Edge case: deck hit 0 during refill and a 0-card player didn't receive cards
        if len(state.deck) == 0:
            for p in draw_order:
                if state.hand_sizes[p] == 0 and p not in state.finish_order:
                    state.finish_order.append(p)
                    if len(state.finish_order) == cfg.num_players - 1:
                        self._resolve_endgame(state)
                        return

        # Reset round trackers
        state.table_play = None
        state.last_play_player = None
        state.passed_in_round.clear()
        state.passed_since_play.clear()
        state.total_rounds += 1

        # Round winner leads next round (or next active player if winner already finished)
        leader = winner
        if leader in state.finish_order or state.hand_sizes[leader] == 0:
            for step in range(1, cfg.num_players):
                cand = state.next_seat(winner, step)
                if cand not in state.finish_order and state.hand_sizes[cand] > 0:
                    leader = cand
                    break
        state.current_player = leader

    def _resolve_endgame(self, state: GameState) -> None:
        """Handles the final fake-turn check for the loser and closes the game."""
        loser = next(p for p in range(state.config.num_players) if p not in state.finish_order)

        if state.config.enable_fake_turn and state.table_play is not None:
            table_rank, table_count = state.table_play
            # Find any covering move (all covering moves reduce hand size by table_count)
            for r in range(table_rank + 1, NUM_RANKS):
                if state.hands[loser][r] >= table_count:
                    state.hands[loser][r] -= table_count
                    state.hand_sizes[loser] -= table_count
                    state.discard_counts[r] += table_count
                    state.fake_turn_triggered = True
                    break

        state.tax_count = state.hand_sizes[loser]
        state.finish_order.append(loser)

    def play_game(
        self,
        policies: list[PolicyFn],
        prev_winner: Optional[int] = None,
        prev_loser: Optional[int] = None,
        tax_count: int = 0,
        winner_return_fn: TradeReturnFn = default_winner_return_cards,
    ) -> GameResult:
        """Runs a single complete game using the supplied player policies."""
        state = self.new_game(prev_winner, prev_loser, tax_count, winner_return_fn)
        while not state.is_over:
            p = state.current_player
            legal = self.get_legal_actions(state, p)
            action = policies[p](state, p, legal)
            self.step(state, action)

        return GameResult(
            finish_order=state.finish_order,
            tax_count=state.tax_count,
            fake_turn_triggered=state.fake_turn_triggered,
            total_turns=state.total_turns,
            total_rounds=state.total_rounds,
            traded_to_winner=state.traded_to_winner,
            traded_to_loser=state.traded_to_loser,
        )

    def play_match(
        self,
        policies: list[PolicyFn],
        num_games: int = 50,
        winner_return_fn: TradeReturnFn = default_winner_return_cards,
    ) -> list[GameResult]:
        """Runs consecutive games carrying over the winner/loser tax trade."""
        results: list[GameResult] = []
        prev_winner: Optional[int] = None
        prev_loser: Optional[int] = None
        tax_count = 0

        for _ in range(num_games):
            res = self.play_game(policies, prev_winner, prev_loser, tax_count, winner_return_fn)
            results.append(res)
            prev_winner = res.finish_order[0]
            prev_loser = res.finish_order[-1]
            tax_count = res.tax_count

        return results