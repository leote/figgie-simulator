"""Full-round invariants: conservation, settlement, reproducibility."""

import random

import pytest

from figgie import FiggieGame, SUITS, Suit
from figgie.agents import NoiseTrader
from figgie.eval import run_tournament


@pytest.mark.parametrize("n", [4, 5])
def test_conservation(n):
    game = FiggieGame([NoiseTrader(i) for i in range(n)], ticks=300,
                      rng=random.Random(0))
    res = game.play_round()

    # cards are conserved and match the dealt configuration
    total = [0, 0, 0, 0]
    for h in res.final_hands:
        for s in SUITS:
            total[s] += h[s]
    assert tuple(total) == res.config

    # pot fully distributed, cash zero-sum, PnL zero-sum
    assert sum(res.payouts) == FiggieGame.POT
    assert sum(res.final_cash) == n * FiggieGame.STARTING_CASH
    assert sum(res.pnl) == 0

    # nobody goes negative on cash
    assert all(c >= 0 for c in res.final_cash)


def test_settlement_per_card_plus_majority_remainder():
    # goal suit = clubs, 8 cards -> $10/card + $120 remainder to top holder.
    game = FiggieGame([NoiseTrader(i) for i in range(4)])
    config = (12, 8, 10, 10)      # goal = clubs, 8 cards
    hands = [
        {Suit.SPADES: 0, Suit.CLUBS: 5, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
        {Suit.SPADES: 0, Suit.CLUBS: 2, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
        {Suit.SPADES: 0, Suit.CLUBS: 1, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
        {Suit.SPADES: 0, Suit.CLUBS: 0, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
    ]
    payouts = game._settle(config, hands)
    assert payouts == [50 + 120, 20, 10, 0]
    assert sum(payouts) == 200


def test_settlement_ties_split_remainder():
    # two players tie for the most goal cards -> split the $100 remainder.
    game = FiggieGame([NoiseTrader(i) for i in range(4)])
    config = (12, 10, 10, 8)      # goal = clubs, 10 cards -> remainder 100
    hands = [
        {Suit.SPADES: 0, Suit.CLUBS: 4, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
        {Suit.SPADES: 0, Suit.CLUBS: 4, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
        {Suit.SPADES: 0, Suit.CLUBS: 2, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
        {Suit.SPADES: 0, Suit.CLUBS: 0, Suit.HEARTS: 0, Suit.DIAMONDS: 0},
    ]
    payouts = game._settle(config, hands)
    assert payouts == [40 + 50, 40 + 50, 20, 0]
    assert sum(payouts) == 200


def test_reproducible_from_seed():
    def run():
        g = FiggieGame([NoiseTrader(i) for i in range(4)], ticks=200,
                       rng=random.Random(123))
        return g.play_round()
    a, b = run(), run()
    assert a.config == b.config
    assert a.pnl == b.pnl
    assert [t.price for t in a.trades] == [t.price for t in b.trades]


def test_tournament_reproducible_and_seat_fair():
    players = [("A", lambda s: NoiseTrader(s)), ("B", lambda s: NoiseTrader(s)),
               ("C", lambda s: NoiseTrader(s)), ("D", lambda s: NoiseTrader(s))]
    r1 = run_tournament(players, rounds=40, ticks=150, seed=7)
    r2 = run_tournament(players, rounds=40, ticks=150, seed=7)
    assert [s.mean for s in r1.stats] == [s.mean for s in r2.stats]
    # each player played every round
    assert all(s.rounds == 40 for s in r1.stats)
