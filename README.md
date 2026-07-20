# figgie-sim

A faithful [Figgie](https://figgie.com) simulator and **bot-development framework**.
Figgie is Jane Street's open-outcry trading card game: deduce the hidden *goal
suit* from your hand and the order flow, corner it, and win the pot.

This repo is built for people writing bots — clean engine, a small typed Agent
API, exact Bayesian inference helpers, a reproducible seat-rotated tournament
harness, and a real test suite. It is not a UI for humans to play.

## Install

```bash
pip install -e .          # editable install
pip install -e .[dev]     # + pytest
```

Requires Python 3.10+. No runtime dependencies.

> **Windows note:** suit values print as glyphs (`♠♣♥♦`). The `figgie` CLI forces
> UTF-8, but if *your own* script prints a suit on a legacy `cp1252` console it
> will raise `UnicodeEncodeError`. Set `PYTHONIOENCODING=utf-8` (or use Windows
> Terminal) to avoid it.

## Quickstart

```python
import random
from figgie import FiggieGame
from figgie.agents import GreedyBayes, NoiseTrader

agents = [GreedyBayes()] + [NoiseTrader(i) for i in range(3)]
game = FiggieGame(agents, ticks=300, rng=random.Random(0))
res = game.play_round()

print(res.goal_suit)          # e.g. ♣
print(res.pnl)                # per-seat profit, sums to 0
```

CLI:

```bash
python -m figgie demo --seed 1                 # play & print one round
python -m figgie eval --rounds 500 --seed 42   # seat-rotated tournament
```

## Write a bot

Subclass `Agent` and implement `act`. You get an `Observation` (public market
state + *your* hand and cash) and return exactly one action.

```python
from figgie import Agent, Observation, Action, Buy, Sell, Pass
from figgie.cards import SUITS
from figgie.inference import goal_probabilities_from_hand

class MyBot(Agent):
    def new_round(self, player_id, num_players):
        pass  # reset per-round state here

    def act(self, obs: Observation) -> Action:
        p = goal_probabilities_from_hand(obs.hand)          # P(suit is goal)
        for s in SUITS:
            book = obs.books[s]
            fair = p[s] * 30                                 # your valuation
            if book.offer and book.offer.player != obs.player_id \
                    and book.offer.price < fair and obs.cash >= book.offer.price:
                return Buy(s)                                # cheap goal cards
            if book.bid and book.bid.player != obs.player_id \
                    and obs.hand[s] > 0 and book.bid.price > fair:
                return Sell(s)                               # dump junk high
        return Pass()
```

### Actions

| Action | Meaning |
|---|---|
| `PlaceBid(suit, price)` | Post/improve the best bid. Executes immediately if it crosses an opposing offer (you pay the resting offer price). |
| `PlaceOffer(suit, price)` | Post/improve the best offer. Executes if it crosses an opposing bid. |
| `Buy(suit)` | Lift the current best offer. |
| `Sell(suit)` | Hit the current best bid. |
| `Pass()` | Do nothing. |

### Knowing what's legal

Illegal actions are never silently reinterpreted. In lenient mode (default) the
engine returns `ActionResult(ok=False, reason=...)`; construct the game with
`strict=True` to raise `IllegalAction` instead — useful while debugging a bot.

```python
from figgie import validate_action, legal_actions

reason = validate_action(action, obs.player_id, obs.hand, obs.cash, obs.books)
# reason is None if legal, else a human-readable string.

acts = legal_actions(obs)                 # enumerate legal moves (RL-friendly)
acts = legal_actions(obs, prices=range(1, 13))   # custom price grid
```

## Tournaments

Naively pinning a bot to seat 0 confounds skill with seat (seats get different
hands off a fixed RNG stream). `run_tournament` rotates every named agent
through every seat equally, and is bit-for-bit reproducible from `seed` when
factories thread the seed into their RNG.

```python
from figgie.eval import run_tournament
from figgie.agents import GreedyBayes, NoiseTrader

result = run_tournament(
    players=[
        ("bayes", lambda seed: GreedyBayes(seed=seed)),
        ("n1",    lambda seed: NoiseTrader(seed)),
        ("n2",    lambda seed: NoiseTrader(seed)),
        ("n3",    lambda seed: NoiseTrader(seed)),
    ],
    rounds=500, ticks=300, seed=42,
)
print(result)   # mean PnL/round with 95% confidence intervals
```

## Rules enforced

- 40-card deck: one 12-card suit, one 8-card suit, two 10-card suits — one of
  **12 equiprobable configurations**.
- **Goal suit** = the same-color partner of the 12-card suit (so it holds 8 or
  10 cards, never 12). Its color always matches the 12-card suit.
- **4 or 5 players.** $200 pot, anted evenly ($50/$40). 40 cards dealt evenly
  (10 or 8 each).
- Open-outcry market: one best bid and one best offer per suit. **One card per
  trade. Every trade cancels every quote in every suit.**
- **No short selling** (offer only suits you hold); bids capped by cash; quotes
  must improve the current best; no self-crossed books.
- **Settlement**: $10 per goal card to each holder; the majority holder(s) split
  the pot remainder ($100 if the goal suit has 10 cards, $120 if 8). Ties split
  evenly. The pot is always fully and exactly distributed.

Invariants verified in the test suite: cards are conserved and match the deal,
cash is zero-sum, and PnL sums to zero every round.

## Architecture

```
figgie/
  cards.py        Suit, colors, the 12 deck configs, goal suit, bonus
  market.py       Quote / Book / Trade / QuoteEvent
  actions.py      PlaceBid / PlaceOffer / Buy / Sell / Pass, ActionResult, IllegalAction
  observation.py  Observation (public/private boundary lives here)
  agent.py        Agent base class
  engine.py       FiggieGame, settlement, validate_action, legal_actions
  inference.py    exact Bayesian hand posterior -> goal-suit probabilities
  agents/         NoiseTrader (baseline), GreedyBayes (reference value bot)
  eval.py         run_tournament (seat rotation, PnL + 95% CI)
  cli.py          python -m figgie {demo,eval}
tests/            pytest: cards, market legality, engine invariants, inference
```

`figgie_sim.py` and `agents.py` at the repo root are backward-compat shims for
the pre-package layout; new code should import from `figgie`.

## Testing

```bash
pytest -q
```

## License

MIT.
