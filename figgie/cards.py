"""Suits, colors, and the 12 equally-likely deck configurations.

A Figgie deck has 40 cards split across four suits as {8, 10, 10, 12}. The
suit that gets 12 cards fixes the *color* of the goal suit; the goal suit is
that color's other suit (so it holds 8 or 10 cards, never 12). There are
exactly 12 distinct, equiprobable configurations.
"""

from __future__ import annotations

from enum import IntEnum


class Suit(IntEnum):
    SPADES = 0
    CLUBS = 1
    HEARTS = 2
    DIAMONDS = 3

    @property
    def color(self) -> str:
        return "black" if self in (Suit.SPADES, Suit.CLUBS) else "red"

    @property
    def same_color_partner(self) -> "Suit":
        return {
            Suit.SPADES: Suit.CLUBS,
            Suit.CLUBS: Suit.SPADES,
            Suit.HEARTS: Suit.DIAMONDS,
            Suit.DIAMONDS: Suit.HEARTS,
        }[self]

    def __str__(self) -> str:
        return ["♠", "♣", "♥", "♦"][self]


SUITS: tuple[Suit, ...] = tuple(Suit)

# A deck configuration is a 4-tuple of counts indexed by Suit value:
# (spades, clubs, hearts, diamonds).
Config = tuple[int, int, int, int]


def _all_deck_configs() -> list[Config]:
    """Enumerate the 12 legal, equiprobable deck configurations.

    For each choice of 12-card suit (4), its same-color partner (the goal
    suit) takes 8 or 10 cards. The remaining two suits share whatever is left
    of {8, 10, 10}. When the goal suit takes 10, the leftover {8, 10} can be
    assigned to the two remaining suits in two distinct ways; when it takes 8,
    the leftover {10, 10} is symmetric. That yields 4 * (2 + 1) = 12 decks.
    """
    configs: set[Config] = set()
    for twelve in SUITS:
        goal = twelve.same_color_partner
        others = [s for s in SUITS if s not in (twelve, goal)]
        for goal_count in (8, 10):
            leftover = [8, 10, 10]
            leftover.remove(goal_count)
            for a, b in ((leftover[0], leftover[1]), (leftover[1], leftover[0])):
                counts = [0, 0, 0, 0]
                counts[twelve] = 12
                counts[goal] = goal_count
                counts[others[0]], counts[others[1]] = a, b
                configs.add((counts[0], counts[1], counts[2], counts[3]))
    return sorted(configs)


DECK_CONFIGS: list[Config] = _all_deck_configs()
assert len(DECK_CONFIGS) == 12, f"expected 12 deck configs, got {len(DECK_CONFIGS)}"


def twelve_suit_of(config: Config) -> Suit:
    """The 12-card suit for a configuration."""
    return Suit(config.index(12))


def goal_suit_of(config: Config) -> Suit:
    """The goal suit: same-color partner of the 12-card suit."""
    return twelve_suit_of(config).same_color_partner


def bonus_of(config: Config) -> int:
    """Pot remainder awarded to the majority holder(s): 100 (goal=10) or 120 (goal=8)."""
    return 200 - 10 * config[goal_suit_of(config)]
