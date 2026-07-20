"""Figgie — a faithful simulator & bot-development framework.

Quickstart::

    from figgie import FiggieGame, Agent, Buy, Sell, PlaceBid, PlaceOffer, Pass
    from figgie.agents import NoiseTrader, GreedyBayes

    game = FiggieGame([GreedyBayes()] + [NoiseTrader(i) for i in range(3)])
    result = game.play_round()
    print(result.goal_suit, result.pnl)

Write a bot by subclassing :class:`Agent` and implementing ``act(obs)``.
See ``README.md`` for the full guide.
"""

from __future__ import annotations

from .cards import (
    Suit, SUITS, Config, DECK_CONFIGS,
    twelve_suit_of, goal_suit_of, bonus_of,
)
from .market import Quote, Book, Trade, QuoteEvent
from .actions import (
    Action, PlaceBid, PlaceOffer, Buy, Sell, Pass, ActionResult, IllegalAction,
)
from .observation import Observation
from .agent import Agent
from .engine import FiggieGame, RoundResult, validate_action, legal_actions
from .inference import (
    hand_likelihood, posterior_from_hand,
    goal_probabilities, goal_probabilities_from_hand,
)
from .eval import run_tournament, TournamentResult, AgentStats

__version__ = "0.2.0"

__all__ = [
    # cards
    "Suit", "SUITS", "Config", "DECK_CONFIGS",
    "twelve_suit_of", "goal_suit_of", "bonus_of",
    # market
    "Quote", "Book", "Trade", "QuoteEvent",
    # actions
    "Action", "PlaceBid", "PlaceOffer", "Buy", "Sell", "Pass",
    "ActionResult", "IllegalAction",
    # observation / agent / engine
    "Observation", "Agent", "FiggieGame", "RoundResult",
    "validate_action", "legal_actions",
    # inference
    "hand_likelihood", "posterior_from_hand",
    "goal_probabilities", "goal_probabilities_from_hand",
    # eval
    "run_tournament", "TournamentResult", "AgentStats",
]
