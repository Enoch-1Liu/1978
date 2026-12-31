"""hand_size, jokers, fake_turn, and other game rule configurations"""
from dataclasses import dataclass

# Exact 15-tier card hierarchy from weakest (0) to strongest (14)
RANK_NAMES: tuple[str, ...] = (
    "2", "3", "4", "5", "6", "10", "J", "Q", "K",
    "BW_JOKER", "C_JOKER", "8", "7", "9", "A"
)
RANK_TO_ID: dict[str, int] = {name: i for i, name in enumerate(RANK_NAMES)}
NUM_RANKS: int = len(RANK_NAMES)

# Standard 54-card deck counts per rank (4 of each standard card, 1 of each Joker)
STANDARD_DECK_COUNTS: tuple[int, ...] = (
    4, 4, 4, 4, 4, 4, 4, 4, 4,  # 2, 3, 4, 5, 6, 10, J, Q, K
    1, 1,                       # BW_JOKER, C_JOKER
    4, 4, 4, 4                  # 8, 7, 9, A
)

PASS_ACTION: tuple[int, int] = (-1, 0)


@dataclass(frozen=True)
class RulesConfig:
    """Configuration toggles for the 1978 game engine."""
    num_players: int = 4
    hand_size: int = 5
    include_jokers: bool = True
    enable_fake_turn: bool = True
    enable_trading: bool = True
    pass_locks_out_round: bool = False  # If True, passing locks player out until round ends
    clockwise: bool = True              # Seating & draw direction
    reverse_draw_order: bool = False    # Phase 4 toggle: if True, loser/last draws first
    forced_cover_until_empty_deck: bool = False # Must cover the table until the deck is empty if True

    def build_deck(self) -> list[int]:
        """Returns an unshuffled deck as a list of integer rank IDs."""
        deck: list[int] = []
        for rank_id, count in enumerate(STANDARD_DECK_COUNTS):
            if not self.include_jokers and rank_id in (9, 10):
                continue
            deck.extend([rank_id] * count)
        return deck