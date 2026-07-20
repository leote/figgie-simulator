"""Market data structures: the per-suit order book and the public record types.

Figgie's market is open-outcry with a single best bid and single best offer
per suit. Every trade wipes every quote in every suit, so there is never a
deep book to model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .cards import Suit


@dataclass
class Quote:
    price: int
    player: int


@dataclass
class Book:
    """Best bid / best offer for one suit."""
    bid: Optional[Quote] = None
    offer: Optional[Quote] = None

    def copy(self) -> "Book":
        return Book(
            bid=Quote(self.bid.price, self.bid.player) if self.bid else None,
            offer=Quote(self.offer.price, self.offer.player) if self.offer else None,
        )


@dataclass(frozen=True)
class Trade:
    """A completed transaction (public)."""
    tick: int
    suit: Suit
    price: int
    buyer: int
    seller: int


@dataclass(frozen=True)
class QuoteEvent:
    """A posted (resting) quote — quotes leak information and are public."""
    tick: int
    suit: Suit
    side: str          # "bid" | "offer"
    price: int
    player: int
