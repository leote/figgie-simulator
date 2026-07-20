"""Convenience runner (kept for muscle memory).

Equivalent to ``python -m figgie eval``. The real test suite is in ``tests/``
(run ``pytest``); the tournament harness is ``figgie.eval.run_tournament``.
"""

from figgie.eval import run_tournament
from figgie.agents import NoiseTrader, GreedyBayes


def main() -> None:
    players = [
        ("GreedyBayes", lambda seed: GreedyBayes(seed=seed)),
        ("Noise1", lambda seed: NoiseTrader(seed)),
        ("Noise2", lambda seed: NoiseTrader(seed)),
        ("Noise3", lambda seed: NoiseTrader(seed)),
    ]
    result = run_tournament(players, rounds=300, ticks=300, seed=42)
    print("300 rounds, 4 players, seat-rotated, seed=42\n")
    print(result)


if __name__ == "__main__":
    main()
