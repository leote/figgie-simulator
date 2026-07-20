"""Legality of moves and market mechanics, tested in isolation."""

import pytest

from figgie.cards import Suit, SUITS
from figgie.market import Book, Quote
from figgie.actions import (
    PlaceBid, PlaceOffer, Buy, Sell, Pass, IllegalAction,
)
from figgie.engine import FiggieGame, validate_action, legal_actions
from figgie.observation import Observation
from figgie.agents import NoiseTrader


S, C, H, D = Suit.SPADES, Suit.CLUBS, Suit.HEARTS, Suit.DIAMONDS


def fresh_game(strict=False):
    return FiggieGame([NoiseTrader(i) for i in range(4)], strict=strict)


def blank_state():
    books = {s: Book() for s in SUITS}
    hands = [{s: 0 for s in SUITS} for _ in range(4)]
    cash = [350] * 4
    cash_flow = [0] * 4
    tape, qh = [], []
    return books, hands, cash, cash_flow, tape, qh


def apply(game, action, pid, books, hands, cash, cash_flow, tape, qh, tick=0):
    return game._apply(action, pid, tick, hands, cash, cash_flow, books, tape, qh)


# -- validation ---------------------------------------------------------------

def test_no_short_selling():
    books = {s: Book() for s in SUITS}
    hand = {s: 0 for s in SUITS}
    reason = validate_action(PlaceOffer(S, 5), 0, hand, 350, books)
    assert reason is not None and "short" in reason


def test_bid_capped_by_cash():
    books = {s: Book() for s in SUITS}
    hand = {s: 0 for s in SUITS}
    assert validate_action(PlaceBid(S, 400), 0, hand, 350, books) is not None
    assert validate_action(PlaceBid(S, 350), 0, hand, 350, books) is None


def test_bid_must_improve():
    books = {s: Book() for s in SUITS}
    books[S].bid = Quote(5, 1)
    hand = {s: 0 for s in SUITS}
    assert validate_action(PlaceBid(S, 5), 0, hand, 350, books) is not None
    assert validate_action(PlaceBid(S, 6), 0, hand, 350, books) is None


def test_offer_must_improve():
    books = {s: Book() for s in SUITS}
    books[S].offer = Quote(5, 1)
    hand = {S: 3, C: 0, H: 0, D: 0}
    assert validate_action(PlaceOffer(S, 5), 0, hand, 350, books) is not None
    assert validate_action(PlaceOffer(S, 4), 0, hand, 350, books) is None


def test_cannot_hit_or_lift_own_quote():
    books = {s: Book() for s in SUITS}
    books[S].offer = Quote(5, 0)
    books[S].bid = Quote(4, 0)
    hand = {S: 1, C: 0, H: 0, D: 0}
    assert validate_action(Buy(S), 0, hand, 350, books) is not None
    assert validate_action(Sell(S), 0, hand, 350, books) is not None


# -- self-cross (the bug that was fixed) -------------------------------------

def test_bid_cannot_cross_own_offer():
    game = fresh_game()
    books, hands, cash, cf, tape, qh = blank_state()
    hands[0][S] = 3
    apply(game, PlaceOffer(S, 5), 0, books, hands, cash, cf, tape, qh)
    res = apply(game, PlaceBid(S, 9), 0, books, hands, cash, cf, tape, qh)
    assert res.ok is False
    assert books[S].bid is None          # self-crossed bid rejected
    assert books[S].offer.price == 5


def test_offer_cannot_cross_own_bid():
    game = fresh_game()
    books, hands, cash, cf, tape, qh = blank_state()
    hands[0][S] = 3
    apply(game, PlaceBid(S, 9), 0, books, hands, cash, cf, tape, qh)
    res = apply(game, PlaceOffer(S, 4), 0, books, hands, cash, cf, tape, qh)
    assert res.ok is False
    assert books[S].offer is None


# -- crossing executes at the resting price ----------------------------------

def test_marketable_bid_executes_at_offer_price():
    game = fresh_game()
    books, hands, cash, cf, tape, qh = blank_state()
    hands[1][S] = 2                      # player 1 can offer
    apply(game, PlaceOffer(S, 5), 1, books, hands, cash, cf, tape, qh)
    res = apply(game, PlaceBid(S, 9), 0, books, hands, cash, cf, tape, qh)  # crosses
    assert res.ok and res.trade is not None
    assert res.trade.price == 5          # aggressor pays the resting price
    assert res.trade.buyer == 0 and res.trade.seller == 1
    assert hands[0][S] == 1 and hands[1][S] == 1
    assert cash[0] == 345 and cash[1] == 355


def test_buy_and_sell_actions():
    game = fresh_game()
    books, hands, cash, cf, tape, qh = blank_state()
    hands[1][S] = 1
    apply(game, PlaceOffer(S, 7), 1, books, hands, cash, cf, tape, qh)
    res = apply(game, Buy(S), 0, books, hands, cash, cf, tape, qh)
    assert res.ok and res.trade.price == 7
    assert hands[0][S] == 1


# -- every trade clears every book -------------------------------------------

def test_trade_clears_all_books():
    game = fresh_game()
    books, hands, cash, cf, tape, qh = blank_state()
    hands[1][S] = 1
    hands[2][H] = 1
    apply(game, PlaceOffer(H, 3), 2, books, hands, cash, cf, tape, qh)  # unrelated quote
    apply(game, PlaceOffer(S, 7), 1, books, hands, cash, cf, tape, qh)
    apply(game, Buy(S), 0, books, hands, cash, cf, tape, qh)            # trades S
    assert all(books[s].bid is None and books[s].offer is None for s in SUITS)


# -- strict mode --------------------------------------------------------------

def test_strict_mode_raises_on_illegal():
    game = fresh_game(strict=True)
    books, hands, cash, cf, tape, qh = blank_state()
    with pytest.raises(IllegalAction):
        apply(game, PlaceOffer(S, 5), 0, books, hands, cash, cf, tape, qh)  # no cards


# -- legal_actions enumeration ------------------------------------------------

def test_legal_actions_respects_rules():
    books = {s: Book() for s in SUITS}
    books[S].offer = Quote(4, 1)         # someone else offers spades at 4
    obs = Observation(
        tick=0, total_ticks=100, num_players=4, pot=200, books=books,
        tape=[], quote_history=[], card_counts={i: 10 for i in range(4)},
        player_id=0, hand={S: 0, C: 2, H: 0, D: 0}, cash=350,
    )
    acts = legal_actions(obs, prices=range(1, 6))
    assert Buy(S) in acts                       # can lift the spades offer
    assert Sell(S) not in acts                  # holds no spades
    # can offer clubs (holds 2) but not spades (holds 0)
    assert any(isinstance(a, PlaceOffer) and a.suit == C for a in acts)
    assert not any(isinstance(a, PlaceOffer) and a.suit == S for a in acts)
    assert Pass() in acts
