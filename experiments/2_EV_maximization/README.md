# Experiment 2 — Maximizing a Trader's EV Across Different Fields

**Goal.** Tune the trader (GreedyBayes) to maximize its expected value — mean
PnL/round — and check whether the *best* strategy depends on **who it plays
against**. We optimize separately against two opponent fields:

- **Mix** — 1 stock GreedyBayes + 2 NoiseTraders (one competent rival)
- **Self-play** — 3 stock GreedyBayes (everyone is smart)

**Why this builds on Experiment 1.** Exp#1 established (a) that resolving a
~$10/round edge to 95% confidence needs ~200 rounds, and (b) that **common
random numbers** — evaluating every candidate on the *same* deals — sharply cut
the rounds needed to *rank* strategies. This experiment leans on both: every
parameter config is scored on one shared set of 300 deals, so the grid cells are
paired and the ranking is far less noisy than 300 independent runs would be.

## What it sweeps

The trader's three knobs:

- `buy_edge` — a card must be priced below `EV * buy_edge` before we buy
  (lower = pickier buyer).
- `sell_edge` — a bid must be above `EV * sell_edge` before we sell
  (higher = pickier seller).
- `kicker` — valuation scale: `EV = P(goal) * (10 + kicker)`.

1. A **5×5 grid** over `buy_edge × sell_edge` at `kicker=8` → a heatmap per field.
2. A **1-D `kicker` sweep** at each field's best aggression cell.

## Run it

```bash
python experiments/2_EV_maximization/run.py
```

~11 minutes (self-play games run four value bots, so they're the slow ones).
Deterministic from `BASE_SEED`.

## Outputs

| File | What |
|---|---|
| `ev_heatmaps.png` | EV over (`buy_edge`, `sell_edge`) for each field; best cell starred, cell values annotated. |
| `kicker_sweep.png` | EV vs `kicker` at each field's best cell, with 95% CIs. |
| `ev_sweep.csv` | Raw: `field, kicker, buy_edge, sell_edge, mean_pnl, ci95, rounds`. |
| `FINDINGS.txt` | Best config + EV per field, printed by the script. |

## What to read off the figures

- **The optimum moves with the opponent.** Against the Mix field you can afford
  to be greedier; against smart self-play you have to be pickier (lower
  `buy_edge`, higher `sell_edge`) just to stay above zero.
- **The edge collapses as opponents get smarter.** Huge PnL against a field with
  NoiseTraders is mostly extracted *from the noise*, not from skill edge over a
  peer — the self-play surface sits near zero. That is the honest ceiling of this
  bot, and it motivates the next rung (modeling the bonus race / trade flow).

## Caveats (kept honest)

1. **Self-play surface is near-flat.** The whole self-play grid spans only about
   −33 to +8 and the winning cells sit within the per-cell 95% CI (±~$6). The
   robust conclusion is *"more conservative beats stock, and no config runs away
   with it,"* not that one specific cell is provably best.
2. **Its optimum is on the grid boundary** (`buy=0.6, sell=1.0` — the pickiest
   buyer / least-picky seller corner), so the true self-play optimum may lie
   further out. I did not extend the grid because those neighbouring cells are
   already within noise of each other — chasing the corner would add runtime for
   a difference we can't resolve. Worth an extended grid only if self-play tuning
   becomes the focus.
3. **Kicker has a sharp, economically sensible optimum** (see `kicker_sweep.png`):
   both fields peak around `kicker=8` and fall off a cliff for large kicker
   (kicker=24 → −$87 in Mix), because overvaluing goal cards means overpaying for
   them. This is a good sign the engine's price/settlement loop is coherent.
