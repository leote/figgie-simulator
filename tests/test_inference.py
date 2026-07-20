"""The Bayesian hand posterior points where it should."""

from figgie.cards import Suit, SUITS
from figgie.inference import (
    posterior_from_hand, goal_probabilities, goal_probabilities_from_hand,
)


def test_posterior_normalizes():
    hand = {Suit.SPADES: 3, Suit.CLUBS: 2, Suit.HEARTS: 3, Suit.DIAMONDS: 2}
    post = posterior_from_hand(hand)
    assert abs(sum(post) - 1.0) < 1e-9


def test_goal_probs_sum_to_one():
    hand = {Suit.SPADES: 4, Suit.CLUBS: 1, Suit.HEARTS: 3, Suit.DIAMONDS: 2}
    gp = goal_probabilities_from_hand(hand)
    assert abs(sum(gp.values()) - 1.0) < 1e-9


def test_many_spades_implies_clubs_goal():
    # Holding lots of spades makes spades likely the 12-suit, so its partner
    # clubs becomes the most probable goal suit.
    hand = {Suit.SPADES: 6, Suit.CLUBS: 1, Suit.HEARTS: 2, Suit.DIAMONDS: 1}
    gp = goal_probabilities_from_hand(hand)
    assert gp[Suit.CLUBS] == max(gp.values())


def test_symmetric_hand_is_uniform():
    hand = {s: 0 for s in SUITS}   # empty hand -> no information
    gp = goal_probabilities_from_hand(hand)
    assert all(abs(v - 0.25) < 1e-9 for v in gp.values())
