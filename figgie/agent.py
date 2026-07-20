"""The agent interface. Subclass :class:`Agent` to build a bot."""

from __future__ import annotations

from .actions import Action, Pass
from .observation import Observation


class Agent:
    """Base class for a Figgie bot.

    Lifecycle:
      * :meth:`new_round` is called once at the start of every round. Reset any
        per-round state here — the same ``Agent`` instance is reused across
        rounds within a match.
      * :meth:`act` is called many times per round with a fresh
        :class:`Observation`. Return exactly one :class:`Action`.

    Keep :meth:`act` free of side effects on the observation: ``books`` and
    ``hand`` are copies, but treat them as read-only for clarity.
    """

    def new_round(self, player_id: int, num_players: int) -> None:
        pass

    def act(self, obs: Observation) -> Action:
        return Pass()
