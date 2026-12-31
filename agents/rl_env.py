from __future__ import annotations

import random
from typing import Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents.heuristics import (
    CardCounter,
    ComboPreserver,
    EndgameHoarder,
    GreedyBot,
)
from engine.game import Action, Game1978, GameState, PolicyFn
from engine.rules_config import (
    NUM_RANKS,
    PASS_ACTION,
    STANDARD_DECK_COUNTS,
    RulesConfig,
)

# Exact 55-action discrete space: 54 valid (rank, count) plays + PASS
ALL_ACTIONS: list[Action] = [
    (r, c)
    for r in range(NUM_RANKS)
    for c in range(1, STANDARD_DECK_COUNTS[r] + 1)
] + [PASS_ACTION]

ACTION_TO_ID: dict[Action, int] = {a: idx for idx, a in enumerate(ALL_ACTIONS)}
ID_TO_ACTION: dict[int, Action] = {idx: a for idx, a in enumerate(ALL_ACTIONS)}
NUM_ACTIONS: int = len(ALL_ACTIONS)
PASS_ACTION_ID: int = ACTION_TO_ID[PASS_ACTION]


def build_action_mask(legal_actions: list[Action]) -> np.ndarray:
    """Returns a boolean mask of shape (NUM_ACTIONS,) for MaskablePPO."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for a in legal_actions:
        mask[ACTION_TO_ID[a]] = True
    return mask


def encode_observation(state: GameState, player: int) -> np.ndarray:
    """Encodes a 4-player GameState from `player`'s perspective into 62 floats in [0, 1]."""
    cfg = state.config
    n = cfg.num_players
    hand = state.hands[player]
    discard = state.discard_counts

    # 1. Own hand counts (15)
    hand_vec = np.array(hand, dtype=np.float32) / 4.0

    # 2. Discarded card counts (15)
    discard_vec = np.array(discard, dtype=np.float32) / 4.0

    # 3. Unseen card counts (15): total_in_deck - discarded - own_hand
    unseen_vec = np.zeros(NUM_RANKS, dtype=np.float32)
    for r in range(NUM_RANKS):
        total = 0 if (not cfg.include_jokers and r in (9, 10)) else STANDARD_DECK_COUNTS[r]
        rem = total - discard[r] - hand[r]
        unseen_vec[r] = max(0, rem) / 4.0

    # 4. Current table play (3)
    if state.table_play is None:
        table_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        t_rank, t_count = state.table_play
        table_vec = np.array(
            [0.0, (t_rank + 1) / float(NUM_RANKS), t_count / 4.0],
            dtype=np.float32,
        )

    # 5. Deck & own hand progress (3)
    max_deck = max(1, len(cfg.build_deck()) - cfg.num_players * cfg.hand_size)
    deck_left = len(state.deck)
    progress_vec = np.array(
        [
            min(1.0, deck_left / float(max_deck)),
            1.0 if deck_left == 0 else 0.0,
            min(1.0, state.hand_sizes[player] / float(cfg.hand_size)),
        ],
        dtype=np.float32,
    )

    # 6. Opponents' hand sizes & finished flags in clockwise order (2 * (n - 1) = 6)
    opp_sizes = np.zeros(n - 1, dtype=np.float32)
    opp_finished = np.zeros(n - 1, dtype=np.float32)
    for step in range(1, n):
        opp = state.next_seat(player, step)
        opp_sizes[step - 1] = min(1.0, state.hand_sizes[opp] / float(cfg.hand_size))
        opp_finished[step - 1] = 1.0 if opp in state.finish_order else 0.0

    # 7. Relative last-play holder one-hot (n = 4) + fraction of players finished (1)
    last_play_oh = np.zeros(n, dtype=np.float32)
    if state.last_play_player is not None:
        for step in range(n):
            if state.next_seat(player, step) == state.last_play_player:
                last_play_oh[step] = 1.0
                break
    finished_frac = np.array([len(state.finish_order) / float(n)], dtype=np.float32)

    return np.concatenate(
        [
            hand_vec,
            discard_vec,
            unseen_vec,
            table_vec,
            progress_vec,
            opp_sizes,
            opp_finished,
            last_play_oh,
            finished_frac,
        ]
    )


class Game1978Env(gym.Env):
    """Single-agent Gymnasium wrapper for 1978 with exact legal-move action masking."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: Optional[RulesConfig] = None,
        opponent_pool: Optional[list[Callable[[], PolicyFn]]] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.config = config or RulesConfig(num_players=4)
        self.n_players = self.config.num_players
        self._rng = random.Random(seed)
        self.engine = Game1978(self.config, seed=seed)

        self.opponent_pool: list[Callable[[], PolicyFn]] = opponent_pool or [
            GreedyBot,
            ComboPreserver,
            EndgameHoarder,
            CardCounter,
        ]

        obs_dim = 3 * NUM_RANKS + 3 + 3 + 2 * (self.n_players - 1) + self.n_players + 1
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self.state: Optional[GameState] = None
        self.agent_seat: int = 0
        self.opponents: dict[int, PolicyFn] = {}

    def set_opponent_pool(self, pool: list[Callable[[], PolicyFn]]) -> None:
        """Hot-swaps opponent factories (used for curriculum & self-play snapshots)."""
        self.opponent_pool = pool

    def _compute_terminal_reward(self) -> tuple[float, int]:
        """Returns (reward, 1-indexed finish rank) for the RL agent."""
        assert self.state is not None
        rank_idx = self.state.finish_order.index(self.agent_seat)
        # Rank rewards for 4-player: 1st=+1.0, 2nd=+0.2, 3rd=-0.2, 4th=-1.0 - tax penalty
        if self.n_players == 4:
            rank_rewards = (1.0, 0.2, -0.2, -1.0)
            reward = rank_rewards[rank_idx]
        else:
            reward = 1.0 - 2.0 * (rank_idx / max(1, self.n_players - 1))

        if rank_idx == self.n_players - 1:
            reward -= 0.05 * self.state.tax_count

        return float(reward), rank_idx + 1

    def _advance_opponents(self) -> None:
        """Steps opponent bots until it is the RL agent's turn or the agent finishes."""
        assert self.state is not None
        while (
            not self.state.is_over
            and self.agent_seat not in self.state.finish_order
            and self.state.current_player != self.agent_seat
        ):
            p = self.state.current_player
            legal = self.engine.get_legal_actions(self.state, p)
            action = self.opponents[p](self.state, p, legal)
            self.engine.step(self.state, action)

    def action_masks(self) -> np.ndarray:
        """Required by sb3_contrib.MaskablePPO."""
        if (
            self.state is None
            or self.state.is_over
            or self.agent_seat in self.state.finish_order
        ):
            # Safe fallback on terminal states so Categorical distribution never sees all-False
            mask = np.zeros(NUM_ACTIONS, dtype=bool)
            mask[PASS_ACTION_ID] = True
            return mask

        legal = self.engine.get_legal_actions(self.state, self.agent_seat)
        return build_action_mask(legal)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
            self.engine = Game1978(self.config, seed=seed)

        self.agent_seat = self._rng.randrange(self.n_players)
        self.opponents = {
            p: self._rng.choice(self.opponent_pool)()
            for p in range(self.n_players)
            if p != self.agent_seat
        }
        self.state = self.engine.new_game()
        self._advance_opponents()

        obs = encode_observation(self.state, self.agent_seat)
        return obs, {"agent_seat": self.agent_seat}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.state is not None
        move = ID_TO_ACTION[int(action)]
        legal = self.engine.get_legal_actions(self.state, self.agent_seat)
        if move not in legal:
            raise ValueError(f"Illegal action {move} selected; legal={legal}")

        self.engine.step(self.state, move)
        self._advance_opponents()

        obs = encode_observation(self.state, self.agent_seat)
        done = self.state.is_over or (self.agent_seat in self.state.finish_order)
        if done:
            reward, finish_rank = self._compute_terminal_reward()
            info = {
                "finish_rank": finish_rank,
                "won": finish_rank == 1,
                "lost": finish_rank == self.n_players,
                "tax_count": self.state.tax_count if finish_rank == self.n_players else 0,
            }
            return obs, reward, True, False, info

        return obs, 0.0, False, False, {}