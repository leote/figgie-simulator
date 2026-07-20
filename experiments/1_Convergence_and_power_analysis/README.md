# Experiment 1 — Convergence & Power Analysis

**Why this one first.** Before comparing any two Figgie strategies, you have to
know how much data a comparison needs. Figgie PnL is dominated by the deal, so a
mean over too few rounds is noise. There is no point running a crowding
experiment or a parameter sweep until you know whether 200 rounds can separate
two bots or whether you need 5,000. This experiment builds that measurement
infrastructure — every later experiment gets to cite it for its sample size.

It also has the best bug-catching ratio: if the convergence curve drifts, jumps,
or refuses to settle, that's an engine/harness problem caught *before* it
silently poisons the fancier experiments.

## What it does

One script, `run.py`, two parts:

**A. Convergence.** GreedyBayes vs 3 NoiseTraders, ~5,000 seat-rotated rounds
with fixed seeds. Plot the cumulative mean PnL/round with a shrinking 95% CI
band, and read off two round counts:
- where the CI stops overlapping zero (the edge is *statistically significant*), and
- where the CI half-width drops below \$5 (tight enough to resolve a \$10/round
  difference between two bots).

**B. Variance reduction with common random numbers (CRN).** Compare GreedyBayes
(`kicker=8`) to a small variant (`kicker=7`, ~$12/round edge) two ways:
- **Independent** deals — each bot sees its own random deals, then subtract.
- **Paired** — both bots play the *same* deals (same seeds), then subtract.

Paired subtraction cancels the *shared* deal-noise, so its CI is tighter for the
same number of rounds. This is a standard trading-firm technique for comparing
strategies with less data.

**Honest caveat (and the deeper lesson).** CRN only cancels noise the two runs
*share*. Figgie's market is reactive: changing the bot changes which fills
opponents get and wipes different books, so the two game trajectories partly
decorrelate even on an identical deal. We measure exactly how much they still
correlate, and the CRN benefit tracks it:

| variant (kicker 8 vs) | PnL correlation on shared deal | CRN reduction |
|---|---|---|
| 4.0 (big change) | 0.39 | 1.2× |
| 6.0 | 0.48 | 1.4× |
| 7.0 (used here) | 0.60 | 1.6× |
| 7.5 | 0.68 | 1.8× |
| 8.0 (identical) | 1.00 | ∞ (paired diff is exactly 0) |

So CRN pays off most when comparing *similar* variants — which is the realistic
A/B-testing case — and the identical-bot row (correlation 1.0, zero paired
variance) confirms the pairing machinery is exactly right.

## Run it

```bash
pip install -e .          # from the repo root, if not already
python experiments/1_Convergence_and_power_analysis/run.py
```

Takes ~1–2 minutes (it plays ~20k games). Deterministic from the fixed seeds.

## Outputs

| File | What |
|---|---|
| `convergence.png` | Part A: cumulative mean PnL/round + 95% CI band, with the two threshold rounds marked. |
| `crn_paired_vs_independent.png` | Part B: CI half-width vs rounds, paired vs independent (log y). |
| `greedybayes_pnl_per_round.csv` | Raw per-round PnL from Part A (`round, seat, pnl`). |

## Findings

The exact numbers from the last 5,000-round run are written to `FINDINGS.txt`.
In short:

1. GreedyBayes beats 3 NoiseTraders by a large, obvious margin, so "is the edge
   > 0?" is answered in a handful of rounds — but **resolving a $10/round
   difference to 95% confidence takes ~200 rounds.** That is the sample-size
   number later experiments should cite.
2. Common random numbers make a same-vs-tweaked comparison ~1.6× tighter here
   (≈2.6× fewer rounds), and the size of that gain is set by how correlated the
   two bots' outcomes stay on a shared deal (see the table above).
3. The convergence curve settles smoothly to a stable mean with a monotonically
   shrinking band — no drift, no jumps — so the engine and harness are behaving.

## Sanity checks this bought us

- Cumulative mean converges (no drift/jumps) → dealing, settlement, and PnL
  accounting are stable over 5,000 rounds.
- Identical-bot pairing gives a per-round difference of *exactly* zero → seeding
  is fully deterministic and the CRN harness shares randomness correctly.
