"""Command-line entry point: ``python -m figgie <command>``.

Commands:
  eval    Run a seat-rotated tournament and print PnL stats.
  demo    Play a single round and print the goal suit, tape length, and PnL.
"""

from __future__ import annotations

import argparse
import sys


def _force_utf8() -> None:
    """Suit glyphs (♠♣♥♦) are UTF-8; a cp1252 Windows console would crash on them."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass

from .engine import FiggieGame
from .eval import run_tournament
from .agents import NoiseTrader, GreedyBayes


def _cmd_eval(args: argparse.Namespace) -> None:
    # Default matchup: one GreedyBayes vs (n-1) NoiseTraders.
    players: list[tuple[str, object]] = [
        ("GreedyBayes", lambda seed: GreedyBayes(seed=seed))]
    for i in range(args.players - 1):
        players.append((f"Noise{i}", lambda seed: NoiseTrader(seed)))
    result = run_tournament(players, rounds=args.rounds, ticks=args.ticks,
                            seed=args.seed)
    print(f"{args.rounds} rounds, {args.players} players, "
          f"{args.ticks} ticks/round, seed={args.seed}\n")
    print(result)


def _cmd_demo(args: argparse.Namespace) -> None:
    import random
    agents = [GreedyBayes()] + [NoiseTrader(i) for i in range(args.players - 1)]
    game = FiggieGame(agents, ticks=args.ticks, rng=random.Random(args.seed))
    res = game.play_round()
    print(f"deck config: {res.config}   goal suit: {res.goal_suit}")
    print(f"trades: {len(res.trades)}")
    print(f"final goal-card counts: "
          f"{[h[res.goal_suit] for h in res.final_hands]}")
    print(f"PnL: {res.pnl}   (sum={sum(res.pnl)})")


def main(argv: list[str] | None = None) -> None:
    _force_utf8()
    p = argparse.ArgumentParser(prog="figgie", description="Figgie simulator CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("eval", help="run a seat-rotated tournament")
    pe.add_argument("--rounds", type=int, default=300)
    pe.add_argument("--ticks", type=int, default=300)
    pe.add_argument("--players", type=int, default=4, choices=(4, 5))
    pe.add_argument("--seed", type=int, default=0)
    pe.set_defaults(func=_cmd_eval)

    pd = sub.add_parser("demo", help="play and print a single round")
    pd.add_argument("--ticks", type=int, default=300)
    pd.add_argument("--players", type=int, default=4, choices=(4, 5))
    pd.add_argument("--seed", type=int, default=0)
    pd.set_defaults(func=_cmd_demo)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
