"""Random, Greedy, other strategies"""
from __future__ import annotations

import random

from agents.base import BaseAgent
from engine.game import Action, GameState
from engine.rules_config import NUM_RANKS, PASS_ACTION, STANDARD_DECK_COUNTS


def _non_pass(legal_actions: list[Action]) -> list[Action]:
    return [a for a in legal_actions if a != PASS_ACTION]


def _intact_moves(hand: list[int], moves: list[Action]) -> list[Action]:
    """Filters moves that play all copies of a rank in hand (no splitting combos)."""
    return [a for a in moves if hand[a[0]] == a[1]]


class RandomBot(BaseAgent):
    """Baseline: uniformly selects any legal move."""

    def __init__(self, seed: int | None = None, name: str = "RandomBot"):
        super().__init__(name=name)
        self.rng = random.Random(seed)

    def select_action(
        self, state: GameState, player: int, legal_actions: list[Action]
    ) -> Action:
        return self.rng.choice(legal_actions)


class GreedyBot(BaseAgent):
    """Always plays the lowest-ranked valid move; never passes if able to cover."""

    def __init__(self, name: str = "GreedyBot"):
        super().__init__(name=name)

    def select_action(
        self, state: GameState, player: int, legal_actions: list[Action]
    ) -> Action:
        moves = _non_pass(legal_actions)
        if not moves:
            return PASS_ACTION

        if state.table_play is None:
            # Lead lowest rank, dumping all copies of that rank together
            moves.sort(key=lambda a: (a[0], -a[1]))
            return moves[0]

        # Cover with the lowest possible rank
        return min(moves, key=lambda a: a[0])


class ComboPreserver(BaseAgent):
    """Refuses to break pairs/triplets/quads to cover singles unless forced or near endgame."""

    def __init__(self, name: str = "ComboPreserver"):
        super().__init__(name=name)

    def select_action(
        self, state: GameState, player: int, legal_actions: list[Action]
    ) -> Action:
        moves = _non_pass(legal_actions)
        if not moves:
            return PASS_ACTION

        hand = state.hands[player]
        intact = _intact_moves(hand, moves)

        # Shedding-phase immediate win check
        if len(state.deck) == 0:
            for a in moves:
                if a[1] == state.hand_sizes[player]:
                    return a

        if state.table_play is None:
            # Lead lowest intact combo/single (prefer shedding multi-card low combos first)
            candidates = intact if intact else moves
            candidates.sort(key=lambda a: (a[0] - 0.5 * (a[1] - 1), -a[1]))
            return candidates[0]

        # Covering: strongly prefer intact covers
        if intact:
            return min(intact, key=lambda a: a[0])

        # Only splitting moves exist: pass if allowed and not desperate
        if PASS_ACTION in legal_actions and (
            len(state.deck) > 0 or state.hand_sizes[player] > state.table_play[1] + 1
        ):
            return PASS_ACTION

        return min(moves, key=lambda a: a[0])


class EndgameHoarder(BaseAgent):
    """Saves power cards (Jokers, 8, 7, 9, A) while the deck is thick; unleashes them late."""

    def __init__(
        self,
        power_rank_threshold: int = 9,  # 9 = BW_JOKER and above
        endgame_deck_threshold: int = 8,
        name: str = "EndgameHoarder",
    ):
        super().__init__(name=name)
        self.power_rank_threshold = power_rank_threshold
        self.endgame_deck_threshold = endgame_deck_threshold

    def select_action(
        self, state: GameState, player: int, legal_actions: list[Action]
    ) -> Action:
        moves = _non_pass(legal_actions)
        if not moves:
            return PASS_ACTION

        hand = state.hands[player]
        intact = _intact_moves(hand, moves)
        in_endgame = (
            len(state.deck) <= self.endgame_deck_threshold
            or state.hand_sizes[player] <= 2
        )

        # Immediate win when deck is empty
        if len(state.deck) == 0:
            for a in moves:
                if a[1] == state.hand_sizes[player]:
                    return a

        if state.table_play is None:
            candidates = intact if intact else moves
            # Lead lowest intact move (keeps power cards for later)
            candidates.sort(key=lambda a: (a[0], -a[1]))
            return candidates[0]

        # Covering
        if not in_endgame:
            cheap_intact = [a for a in intact if a[0] < self.power_rank_threshold]
            if cheap_intact:
                return min(cheap_intact, key=lambda a: a[0])

            cheap_any = [a for a in moves if a[0] < self.power_rank_threshold]
            if cheap_any:
                return min(cheap_any, key=lambda a: a[0])

            # All covers spend a power card -> pass if legal
            if PASS_ACTION in legal_actions:
                return PASS_ACTION

        # Endgame or forced cover: prefer intact, lowest valid cover
        if intact:
            return min(intact, key=lambda a: a[0])
        return min(moves, key=lambda a: a[0])


class CardCounter(BaseAgent):
    """Tracks unseen higher cards to identify guaranteed round-winning ('boss') plays."""

    def __init__(self, name: str = "CardCounter"):
        super().__init__(name=name)

    @staticmethod
    def _unseen_counts(state: GameState, player: int) -> list[int]:
        hand = state.hands[player]
        include_jokers = state.config.include_jokers
        unseen = [0] * NUM_RANKS
        for r in range(NUM_RANKS):
            total = 0 if (not include_jokers and r in (9, 10)) else STANDARD_DECK_COUNTS[r]
            rem = total - state.discard_counts[r] - hand[r]
            unseen[r] = rem if rem > 0 else 0
        return unseen

    @staticmethod
    def _is_boss(action: Action, unseen: list[int]) -> bool:
        """True if no unseen higher rank has enough copies to beat `action`."""
        rank, count = action
        for r in range(rank + 1, NUM_RANKS):
            if unseen[r] >= count:
                return False
        return True

    def select_action(
        self, state: GameState, player: int, legal_actions: list[Action]
    ) -> Action:
        moves = _non_pass(legal_actions)
        if not moves:
            return PASS_ACTION

        hand = state.hands[player]
        intact = _intact_moves(hand, moves)
        unseen = self._unseen_counts(state, player)
        deck_left = len(state.deck)

        # 1. Immediate win when deck is empty
        if deck_left == 0:
            for a in moves:
                if a[1] == state.hand_sizes[player]:
                    return a

        # 2. Leading a round
        if state.table_play is None:
            candidates = intact if intact else moves

            # Endgame 2-step lock: if exactly 2 distinct ranks remain and one is a boss,
            # play the boss first to guarantee keeping the lead, then dump the other.
            if deck_left == 0:
                distinct_ranks = sum(1 for c in hand if c > 0)
                if distinct_ranks == 2:
                    bosses = [a for a in candidates if self._is_boss(a, unseen)]
                    if bosses:
                        return min(bosses, key=lambda a: a[0])

            # Otherwise, shed lowest non-boss intact play (favoring larger combos slightly)
            non_bosses = [a for a in candidates if not self._is_boss(a, unseen)]
            if non_bosses:
                non_bosses.sort(key=lambda a: (a[0] - 0.75 * (a[1] - 1), -a[1]))
                return non_bosses[0]

            # All intact leads are bosses -> play the weakest boss
            return min(candidates, key=lambda a: a[0])

        # 3. Covering an existing table play
        boss_intact = [a for a in intact if self._is_boss(a, unseen)]
        non_boss_intact = [a for a in intact if not self._is_boss(a, unseen)]

        # Endgame urgency: if deck is empty or low, slam a boss to seize lead
        min_opp_cards = min(
            state.hand_sizes[p]
            for p in range(state.config.num_players)
            if p != player and p not in state.finish_order
        )
        urgent = deck_left <= 4 or (deck_left == 0 and min_opp_cards <= 2)

        if urgent and boss_intact:
            return min(boss_intact, key=lambda a: a[0])

        # Mid/early game: prefer cheap non-boss intact covers (rank <= K)
        cheap_non_boss = [a for a in non_boss_intact if a[0] <= 8]
        if cheap_non_boss:
            return min(cheap_non_boss, key=lambda a: a[0])

        # If a low/mid boss is available (e.g., high pair/trip or K/Joker when higher cards are dead)
        if boss_intact:
            best_boss = min(boss_intact, key=lambda a: a[0])
            if best_boss[0] <= 10 or urgent or state.hand_sizes[player] <= 2:
                return best_boss

        # Otherwise, pass if allowed to avoid wasting top-tier cards or splitting combos
        if PASS_ACTION in legal_actions:
            if not urgent:
                return PASS_ACTION
            # Even when urgent, avoid splitting a combo if we have a safe intact cover
            if non_boss_intact:
                return min(non_boss_intact, key=lambda a: a[0])
            return PASS_ACTION

        # Forced to play (forced-cover variant): prefer intact over splitting
        if intact:
            return min(intact, key=lambda a: a[0])
        return min(moves, key=lambda a: a[0])