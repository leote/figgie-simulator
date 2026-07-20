"""The actions an agent may return, plus the result the engine reports back.

Design note for bot authors: an illegal action is never silently mutated into
something else. In the default (lenient) mode it is rejected and returns an
``ActionResult`` with ``ok=False`` and a human-readable ``reason``; in strict
mode it raises :class:`IllegalAction`. Use :func:`figgie.engine.validate_action`
or ``Observation``-based helpers to check legality before acting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

from .cards import Suit
from .market import Trade, QuoteEvent


@dataclass(frozen=True)
class PlaceBid:
    """Post/improve the best bid in ``suit``. Crosses an opposing offer if marketable."""
    suit: Suit
    price: int


@dataclass(frozen=True)
class PlaceOffer:
    """Post/improve the best offer in ``suit``. Crosses an opposing bid if marketable."""
    suit: Suit
    price: int


@dataclass(frozen=True)
class Buy:
    """Lift the current best offer in ``suit`` (pay the offer price)."""
    suit: Suit


@dataclass(frozen=True)
class Sell:
    """Hit the current best bid in ``suit`` (receive the bid price)."""
    suit: Suit


@dataclass(frozen=True)
class Pass:
    """Do nothing this turn."""


Action = Union[PlaceBid, PlaceOffer, Buy, Sell, Pass]


@dataclass(frozen=True)
class ActionResult:
    """What the engine did with an action.

    * ``ok`` — was the action legal and applied?
    * ``reason`` — if not ok, why (human-readable).
    * ``trade`` — set when the action caused a transaction.
    * ``quote`` — set when the action rested a new quote.
    """
    ok: bool
    reason: Optional[str] = None
    trade: Optional[Trade] = None
    quote: Optional[QuoteEvent] = None


class IllegalAction(Exception):
    """Raised by the engine in strict mode when an agent returns an illegal action."""

    def __init__(self, reason: str, action: Action):
        super().__init__(reason)
        self.reason = reason
        self.action = action
