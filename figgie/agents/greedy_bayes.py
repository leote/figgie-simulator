"""GreedyBayes — the reference value bot. A solid baseline to benchmark against.

It values a card of suit *s* from the exact hand-posterior::

    EV(s) ~= P(s is goal) * (10 + kicker)

where ``kicker`` crudely stands in for the majority-race bonus. It lifts offers
below EV*buy_edge, hits bids above EV*sell_edge, and otherwise quotes around EV.
Proper modeling of the bonus race (and reading trade flow) is the next rung of
the ladder — this bot intentionally leaves that on the table.
"""

from __future__ import annotations

import random

from ..agent import Agent
from ..observation import Observation
from ..actions import Action, PlaceBid, PlaceOffer, Buy, Sell, Pass
from ..cards import Suit, SUITS
from ..inference import posterior_from_hand, goal_probabilities


class GreedyBayes(Agent):
    def __init__(self, kicker: float = 8.0, buy_edge: float = 0.8,
                 sell_edge: float = 1.3, seed: int | None = None):
        self.kicker = kicker
        self.buy_edge = buy_edge
        self.sell_edge = sell_edge
        self.rng = random.Random(seed)
        self.ev: dict[Suit, float] = {}

    def new_round(self, player_id: int, num_players: int) -> None:
        self.ev = {}

    def _revalue(self, obs: Observation) -> None:
        goal_p = goal_probabilities(posterior_from_hand(obs.hand))
        self.ev = {s: goal_p[s] * (10 + self.kicker) for s in SUITS}

    def act(self, obs: Observation) -> Action:
        self._revalue(obs)

        # 1) Take profitable resting liquidity first.
        for s in SUITS:
            book = obs.books[s]
            if (book.offer and book.offer.player != obs.player_id
                    and book.offer.price < self.ev[s] * self.buy_edge
                    and obs.cash >= book.offer.price):
                return Buy(s)
            if (book.bid and book.bid.player != obs.player_id
                    and obs.hand[s] > 0
                    and book.bid.price > self.ev[s] * self.sell_edge):
                return Sell(s)

        # 2) Otherwise quote around EV in a random suit.
        s = self.rng.choice(SUITS)
        book = obs.books[s]
        bid_px = max(1, int(self.ev[s] * self.buy_edge))
        ask_px = max(2, int(self.ev[s] * self.sell_edge) + 1)
        if self.rng.random() < 0.5:
            if bid_px <= obs.cash and (book.bid is None or book.bid.price < bid_px):
                return PlaceBid(s, bid_px)
        else:
            if obs.hand[s] > 0 and (book.offer is None or book.offer.price > ask_px):
                return PlaceOffer(s, ask_px)
        return Pass()
