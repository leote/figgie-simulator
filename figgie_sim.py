"""Backward-compatibility shim.

The engine now lives in the ``figgie`` package. This module re-exports the old
flat API so existing scripts keep working. New code should import from
``figgie`` directly::

    from figgie import FiggieGame, Agent, Suit          # instead of figgie_sim
    from figgie.agents import NoiseTrader, GreedyBayes   # instead of agents
"""

from figgie import (  # noqa: F401
    Suit, SUITS, DECK_CONFIGS, goal_suit_of,
    Quote, Book, Trade, QuoteEvent,
    PlaceBid, PlaceOffer, Buy, Sell, Pass, Action,
    Observation, Agent, FiggieGame, RoundResult,
    hand_likelihood, posterior_from_hand, goal_probabilities,
)

# The old module exposed the config builder under this name.
from figgie.cards import _all_deck_configs as all_deck_configs  # noqa: F401
