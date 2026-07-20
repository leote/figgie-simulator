"""Exact Bayesian inference over the 12 deck configurations.

Given only your dealt hand and a uniform prior, the posterior over deck
configs is a multivariate hypergeometric likelihood, normalized. From that you
can read off the probability that each suit is the goal suit. This is the
information-theoretic ceiling for hand-only reasoning; stronger bots layer
trade-flow signals on top.
"""

from __future__ import annotations

from math import comb

from .cards import Suit, SUITS, DECK_CONFIGS, Config, goal_suit_of


def hand_likelihood(config: Config, hand: dict[Suit, int], hand_size: int) -> float:
    """P(observing this hand | deck config), multivariate hypergeometric."""
    num = 1
    for s in SUITS:
        if hand[s] > config[s]:
            return 0.0
        num *= comb(config[s], hand[s])
    return num / comb(40, hand_size)


def posterior_from_hand(hand: dict[Suit, int]) -> list[float]:
    """Posterior over ``DECK_CONFIGS`` given only your hand (uniform prior)."""
    hand_size = sum(hand.values())
    weights = [hand_likelihood(c, hand, hand_size) for c in DECK_CONFIGS]
    z = sum(weights)
    return [w / z for w in weights] if z > 0 else [1 / len(DECK_CONFIGS)] * len(DECK_CONFIGS)


def goal_probabilities(posterior: list[float]) -> dict[Suit, float]:
    """P(suit is the goal suit) under a posterior over deck configs."""
    p = {s: 0.0 for s in SUITS}
    for prob, config in zip(posterior, DECK_CONFIGS):
        p[goal_suit_of(config)] += prob
    return p


def goal_probabilities_from_hand(hand: dict[Suit, int]) -> dict[Suit, float]:
    """Convenience: goal-suit probabilities directly from a hand."""
    return goal_probabilities(posterior_from_hand(hand))
