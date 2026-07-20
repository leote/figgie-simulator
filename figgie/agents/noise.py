"""A random noise trader — keeps the market liquid; a punching bag to beat."""

from __future__ import annotations

import random

from ..agent import Agent
from ..observation import Observation
from ..actions import Action, PlaceBid, PlaceOffer, Buy, Sell, Pass
from ..cards import SUITS


class NoiseTrader(Agent):
    """Posts random quotes and occasionally crosses. No inference."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, obs: Observation) -> Action:
        r = self.rng.random()
        suit = self.rng.choice(SUITS)
        book = obs.books[suit]
        if r < 0.30:
            return PlaceBid(suit, self.rng.randint(1, 12))
        if r < 0.60 and obs.hand[suit] > 0:
            return PlaceOffer(suit, self.rng.randint(2, 15))
        if r < 0.70 and book.offer and book.offer.player != obs.player_id \
                and book.offer.price <= 8 and obs.cash >= book.offer.price:
            return Buy(suit)
        if r < 0.80 and book.bid and book.bid.player != obs.player_id \
                and obs.hand[suit] > 0 and book.bid.price >= 6:
            return Sell(suit)
        return Pass()
