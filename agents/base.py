"""Agent interface and base class for game agents"""
from __future__ import annotations

from abc import ABC, abstractmethod

from engine.game import Action, GameState


class BaseAgent(ABC):
    """Abstract base class for all 1978 heuristic and RL agents."""

    def __init__(self, name: str | None = None):
        self.name = name or self.__class__.__name__

    def __call__(
        self,
        state: GameState,
        player: int,
        legal_actions: list[Action],
    ) -> Action:
        return self.select_action(state, player, legal_actions)

    @abstractmethod
    def select_action(
        self,
        state: GameState,
        player: int,
        legal_actions: list[Action],
    ) -> Action:
        """Selects one action from `legal_actions`."""
        raise NotImplementedError