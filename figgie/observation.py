"""The observation handed to an agent each time it acts.

The public/private boundary is deliberate and load-bearing: everything above
the divider is visible to every player; everything below is yours alone. Bots
must never receive another player's hand or cash. Keep it that way.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cards import Suit
from .market import Book, Trade, QuoteEvent


@dataclass
class Observation:
    # --- public ---------------------------------------------------------
    tick: int
    total_ticks: int
    num_players: int
    pot: int
    books: dict[Suit, Book]            # deep copies; safe to inspect/mutate
    tape: list[Trade]                  # full trade history, oldest first
    quote_history: list[QuoteEvent]    # full quote history, oldest first
    card_counts: dict[int, int]        # hand SIZES per player (public)
    # --- private (yours only) -------------------------------------------
    player_id: int
    hand: dict[Suit, int]
    cash: int

    @property
    def time_fraction(self) -> float:
        """Fraction of the round elapsed, in [0, 1). Handy for time-aware bots."""
        return self.tick / self.total_ticks if self.total_ticks else 0.0
