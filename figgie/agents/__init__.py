"""Baseline agents. Import your own bots alongside these for tournaments."""

from .noise import NoiseTrader
from .greedy_bayes import GreedyBayes

__all__ = ["NoiseTrader", "GreedyBayes"]
