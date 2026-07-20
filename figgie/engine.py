"""The Figgie game engine: dealing, the open-outcry market, and settlement.

Rules enforced (per figgie.com/how-to-play):
  * 40-card deck, one of 12 equiprobable configurations.
  * Goal suit = same-color partner of the 12-card suit (8 or 10 cards).
  * 4 or 5 players, $200 pot anted evenly, cards dealt evenly.
  * One best bid & one best offer per suit; one card per trade; every trade
    cancels EVERY quote in EVERY suit.
  * No short selling (you may only offer a suit you hold); bids capped by cash.
  * Settlement: $10 per goal card to each holder; the majority holder(s) split
    the pot remainder ($100 if the goal suit has 10 cards, $120 if 8).

Time model: a discrete event loop of ``ticks`` steps. Each tick, agents act in
a freshly shuffled order so no seat has a structural latency advantage.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .cards import Suit, SUITS, Config, DECK_CONFIGS, goal_suit_of
from .market import Quote, Book, Trade, QuoteEvent
from .actions import (
    Action, PlaceBid, PlaceOffer, Buy, Sell, Pass, ActionResult, IllegalAction,
)
from .observation import Observation
from .agent import Agent


# ----------------------------------------------------------------------------
# Legality — one source of truth, reused by the engine and by bots.
# ----------------------------------------------------------------------------

def validate_action(
    action: Action,
    player_id: int,
    hand: dict[Suit, int],
    cash: int,
    books: dict[Suit, Book],
) -> Optional[str]:
    """Return ``None`` if ``action`` is legal in this state, else a reason string.

    A marketable quote (a bid that crosses an opposing offer, or vice versa) is
    *legal* — it executes on placement. What is illegal is a self-crossed book,
    a non-improving quote, short selling, or spending cash you do not have.
    """
    if isinstance(action, Pass):
        return None

    suit = action.suit
    b = books[suit]

    if isinstance(action, PlaceBid):
        if not isinstance(action.price, int) or action.price <= 0:
            return "bid price must be a positive integer"
        if action.price > cash:
            return "insufficient cash to back this bid"
        if b.bid is not None and action.price <= b.bid.price:
            return "bid must improve the current best bid"
        if b.offer is not None and b.offer.player == player_id and action.price >= b.offer.price:
            return "bid would cross your own offer"
        return None

    if isinstance(action, PlaceOffer):
        if not isinstance(action.price, int) or action.price <= 0:
            return "offer price must be a positive integer"
        if hand[suit] < 1:
            return "cannot offer a suit you do not hold (no short selling)"
        if b.offer is not None and action.price >= b.offer.price:
            return "offer must improve the current best offer"
        if b.bid is not None and b.bid.player == player_id and action.price <= b.bid.price:
            return "offer would cross your own bid"
        return None

    if isinstance(action, Buy):
        if b.offer is None:
            return "no offer to lift"
        if b.offer.player == player_id:
            return "cannot buy from your own offer"
        if cash < b.offer.price:
            return "insufficient cash to lift this offer"
        return None

    if isinstance(action, Sell):
        if b.bid is None:
            return "no bid to hit"
        if b.bid.player == player_id:
            return "cannot sell into your own bid"
        if hand[suit] < 1:
            return "no card of this suit to sell"
        return None

    return "unknown action type"


def legal_actions(obs: Observation, prices: Optional[range] = None) -> list[Action]:
    """Enumerate legal actions for ``obs``.

    Buys, sells, and passes are always fully enumerated. Bids/offers span a
    price grid (``prices``, default 1..15) because prices are unbounded in
    principle; pass a custom range for RL discretization. Only *improving*,
    affordable, non-self-crossing quotes are included.
    """
    if prices is None:
        prices = range(1, 16)
    out: list[Action] = [Pass()]
    hand, cash, pid, books = obs.hand, obs.cash, obs.player_id, obs.books
    for s in SUITS:
        for act in (Buy(s), Sell(s)):
            if validate_action(act, pid, hand, cash, books) is None:
                out.append(act)
        for p in prices:
            if validate_action(PlaceBid(s, p), pid, hand, cash, books) is None:
                out.append(PlaceBid(s, p))
            if validate_action(PlaceOffer(s, p), pid, hand, cash, books) is None:
                out.append(PlaceOffer(s, p))
    return out


# ----------------------------------------------------------------------------
# Round result
# ----------------------------------------------------------------------------

@dataclass
class RoundResult:
    config: Config
    goal_suit: Suit
    payouts: list[int]                 # pot distribution per player
    pnl: list[int]                     # payout - ante + trading cash flow (zero-sum)
    final_hands: list[dict[Suit, int]]
    final_cash: list[int]
    trades: list[Trade]


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------

class FiggieGame:
    POT = 200
    STARTING_CASH = 350

    def __init__(
        self,
        agents: list[Agent],
        ticks: int = 400,
        rng: Optional[random.Random] = None,
        strict: bool = False,
    ):
        n = len(agents)
        if n not in (4, 5):
            raise ValueError("Figgie is played with 4 or 5 players")
        if self.POT % n != 0:
            raise ValueError("pot must divide evenly among players")
        self.agents = agents
        self.n = n
        self.ticks = ticks
        self.rng = rng or random.Random()
        self.strict = strict

    # -- setup ---------------------------------------------------------------

    def _deal(self) -> tuple[Config, list[dict[Suit, int]]]:
        config = self.rng.choice(DECK_CONFIGS)
        deck: list[Suit] = []
        for s in SUITS:
            deck.extend([s] * config[s])
        self.rng.shuffle(deck)
        per = 40 // self.n
        hands = []
        for i in range(self.n):
            h = {s: 0 for s in SUITS}
            for c in deck[i * per:(i + 1) * per]:
                h[c] += 1
            hands.append(h)
        return config, hands

    # -- main loop -----------------------------------------------------------

    def play_round(self) -> RoundResult:
        config, hands = self._deal()
        ante = self.POT // self.n
        cash = [self.STARTING_CASH - ante] * self.n
        cash_flow = [0] * self.n            # trading P&L (sums to zero)
        books: dict[Suit, Book] = {s: Book() for s in SUITS}
        tape: list[Trade] = []
        quote_history: list[QuoteEvent] = []

        for i, ag in enumerate(self.agents):
            ag.new_round(i, self.n)

        for tick in range(self.ticks):
            order = list(range(self.n))
            self.rng.shuffle(order)
            for pid in order:
                obs = self._observe(pid, tick, hands, cash, books, tape, quote_history)
                action = self.agents[pid].act(obs)
                self._apply(action, pid, tick, hands, cash, cash_flow, books,
                            tape, quote_history)

        payouts = self._settle(config, hands)
        for i in range(self.n):
            cash[i] += payouts[i]
        pnl = [payouts[i] - ante + cash_flow[i] for i in range(self.n)]
        return RoundResult(
            config=config, goal_suit=goal_suit_of(config), payouts=payouts,
            pnl=pnl, final_hands=hands, final_cash=cash, trades=tape,
        )

    # -- observation ---------------------------------------------------------

    def _observe(self, pid, tick, hands, cash, books, tape, quote_history) -> Observation:
        return Observation(
            tick=tick, total_ticks=self.ticks, num_players=self.n, pot=self.POT,
            books={s: b.copy() for s, b in books.items()},
            tape=list(tape), quote_history=list(quote_history),
            card_counts={i: sum(hands[i].values()) for i in range(self.n)},
            player_id=pid, hand=dict(hands[pid]), cash=cash[pid],
        )

    # -- action application --------------------------------------------------

    def _apply(self, action, pid, tick, hands, cash, cash_flow, books, tape,
               quote_history) -> ActionResult:
        if action is None:
            action = Pass()

        reason = validate_action(action, pid, hands[pid], cash[pid], books)
        if reason is not None:
            if self.strict:
                raise IllegalAction(reason, action)
            return ActionResult(ok=False, reason=reason)

        if isinstance(action, Pass):
            return ActionResult(ok=True)

        suit = action.suit
        b = books[suit]

        if isinstance(action, PlaceBid):
            if b.offer is not None and b.offer.player != pid and action.price >= b.offer.price:
                trade = self._execute(suit, b.offer.price, pid, b.offer.player,
                                      tick, hands, cash, cash_flow, books, tape)
                return ActionResult(ok=trade is not None, trade=trade,
                                    reason=None if trade else "stale quote")
            b.bid = Quote(action.price, pid)
            qe = QuoteEvent(tick, suit, "bid", action.price, pid)
            quote_history.append(qe)
            return ActionResult(ok=True, quote=qe)

        if isinstance(action, PlaceOffer):
            if b.bid is not None and b.bid.player != pid and action.price <= b.bid.price:
                trade = self._execute(suit, b.bid.price, b.bid.player, pid,
                                      tick, hands, cash, cash_flow, books, tape)
                return ActionResult(ok=trade is not None, trade=trade,
                                    reason=None if trade else "stale quote")
            b.offer = Quote(action.price, pid)
            qe = QuoteEvent(tick, suit, "offer", action.price, pid)
            quote_history.append(qe)
            return ActionResult(ok=True, quote=qe)

        if isinstance(action, Buy):
            trade = self._execute(suit, b.offer.price, pid, b.offer.player,
                                  tick, hands, cash, cash_flow, books, tape)
            return ActionResult(ok=trade is not None, trade=trade,
                                reason=None if trade else "stale quote")

        if isinstance(action, Sell):
            trade = self._execute(suit, b.bid.price, b.bid.player, pid,
                                  tick, hands, cash, cash_flow, books, tape)
            return ActionResult(ok=trade is not None, trade=trade,
                                reason=None if trade else "stale quote")

        return ActionResult(ok=False, reason="unknown action type")

    def _execute(self, suit, price, buyer, seller, tick, hands, cash, cash_flow,
                 books, tape) -> Optional[Trade]:
        # Defensive: validation runs against current state, but guard anyway so
        # the engine can never create cards or negative cash.
        if hands[seller][suit] < 1 or cash[buyer] < price:
            for s in SUITS:
                books[s] = Book()
            return None
        hands[seller][suit] -= 1
        hands[buyer][suit] += 1
        cash[buyer] -= price
        cash[seller] += price
        cash_flow[buyer] -= price
        cash_flow[seller] += price
        trade = Trade(tick, suit, price, buyer, seller)
        tape.append(trade)
        # THE rule: every trade wipes every quote in every suit.
        for s in SUITS:
            books[s] = Book()
        return trade

    # -- settlement ----------------------------------------------------------

    def _settle(self, config: Config, hands) -> list[int]:
        goal = goal_suit_of(config)
        goal_counts = [hands[i][goal] for i in range(self.n)]
        payouts = [10 * c for c in goal_counts]
        remainder = self.POT - sum(payouts)          # $100 or $120
        top = max(goal_counts)
        winners = [i for i, c in enumerate(goal_counts) if c == top]
        share, extra = divmod(remainder, len(winners))
        for w in winners:
            payouts[w] += share
        # distribute indivisible dollars deterministically to lowest ids
        for w in winners[:extra]:
            payouts[w] += 1
        return payouts
