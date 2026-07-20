"""Tournament harness with seat rotation and reproducible, quantified results.

Why seat rotation: naively pinning agent A to seat 0 for every round confounds
skill with seat, and the act order is reshuffled per tick but seats still
differ in dealt hands across a fixed rng stream. Rotating each named agent
through every seat equally removes that bias, so PnL differences reflect skill.

Everything is driven by a single master ``seed`` for bit-for-bit reproducibility.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Callable

from .agent import Agent
from .engine import FiggieGame

# A factory receives a deterministic per-construction seed derived from the
# tournament's master seed. Randomized agents should thread it into their RNG
# (e.g. ``lambda seed: NoiseTrader(seed)``); deterministic agents may ignore it
# (``lambda seed: MyBot()``). Threading it is what makes a run reproducible.
AgentFactory = Callable[[int], Agent]


@dataclass
class AgentStats:
    name: str
    pnls: list[int] = field(default_factory=list)

    @property
    def rounds(self) -> int:
        return len(self.pnls)

    @property
    def mean(self) -> float:
        return statistics.mean(self.pnls) if self.pnls else 0.0

    @property
    def stdev(self) -> float:
        return statistics.stdev(self.pnls) if len(self.pnls) > 1 else 0.0

    @property
    def ci95(self) -> float:
        """Half-width of the 95% confidence interval on the mean."""
        if len(self.pnls) < 2:
            return 0.0
        return 1.96 * self.stdev / (len(self.pnls) ** 0.5)


@dataclass
class TournamentResult:
    stats: list[AgentStats]

    def __str__(self) -> str:
        w = max((len(s.name) for s in self.stats), default=4)
        lines = [f"{'agent':>{w}}  {'rounds':>6}  {'mean PnL':>9}  {'95% CI':>8}"]
        for s in sorted(self.stats, key=lambda x: x.mean, reverse=True):
            lines.append(f"{s.name:>{w}}  {s.rounds:>6}  {s.mean:>+9.2f}  "
                         f"± {s.ci95:>6.2f}")
        return "\n".join(lines)


def run_tournament(
    players: list[tuple[str, AgentFactory]],
    rounds: int = 300,
    ticks: int = 300,
    seed: int = 0,
) -> TournamentResult:
    """Play ``rounds`` games among ``players``, rotating seats for fairness.

    ``players`` is a list of ``(name, factory)`` where ``factory(seed)`` returns
    a fresh :class:`Agent`. Its length must be 4 or 5. Each named player occupies
    every seat an equal number of times across the run. With a fixed ``seed``
    and seed-threading factories, the whole run is bit-for-bit reproducible.
    """
    n = len(players)
    if n not in (4, 5):
        raise ValueError("Figgie needs 4 or 5 players")

    stats = [AgentStats(name) for name, _ in players]
    master = random.Random(seed)

    for r in range(rounds):
        # player j sits at seat (j + r) % n  -> each j visits every seat.
        seat_of = [(j + r) % n for j in range(n)]
        seated: list[Agent | None] = [None] * n
        for j, (_, factory) in enumerate(players):
            seated[seat_of[j]] = factory(master.randrange(1 << 30))
        game = FiggieGame(seated, ticks=ticks,
                          rng=random.Random(master.randrange(1 << 30)))
        res = game.play_round()
        for j in range(n):
            stats[j].pnls.append(res.pnl[seat_of[j]])

    return TournamentResult(stats)
