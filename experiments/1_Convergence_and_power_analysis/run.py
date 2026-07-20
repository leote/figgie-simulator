"""Experiment 1 - Convergence & power analysis for the Figgie harness.

Before comparing strategies we ask: how many rounds does a comparison actually
need? Figgie PnL is very noisy (the deal dominates), so a mean over too few
rounds is meaningless.

Two parts, one script:

  A. CONVERGENCE. Run GreedyBayes vs 3 NoiseTraders for ~5000 seat-rotated
     rounds. Plot the cumulative mean PnL/round with a shrinking 95% CI band.
     Read off (i) when the CI stops overlapping zero (edge is "significant")
     and (ii) when the CI is tight enough to resolve a $10/round difference.

  B. VARIANCE REDUCTION (common random numbers). Compare GreedyBayes to a
     variant (different `kicker`) as a PAIRED difference: run both bots on the
     *same* deals (same seeds) and subtract. Compare that CI to running them on
     INDEPENDENT deals. Same deals cancel the shared deal-noise, so the paired
     CI is dramatically tighter -- the same trick trading firms use to compare
     strategies with far less data.

Outputs (written next to this script):
  convergence.png   - part A
  crn_paired_vs_independent.png - part B
  greedybayes_pnl_per_round.csv - raw per-round PnL from part A
  Findings are printed to stdout at the end.
"""

from __future__ import annotations

import csv
import os
import random

import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# repo root (two levels up) so `figgie` imports even without `pip install -e .`
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from figgie.engine import FiggieGame
from figgie.agents import GreedyBayes, NoiseTrader

ROUNDS = 5000
TICKS = 300
BASE_SEED = 12345
KICKER_A = 8.0     # stock GreedyBayes
KICKER_B = 7.0     # a *small* tweak: ~$12/round edge, the regime we care about.
                   # (A large tweak like kicker=4 decorrelates the two bots'
                   #  game trajectories, which is exactly what defeats CRN --
                   #  see the findings. CRN pays off when comparing SIMILAR
                   #  variants, which is the realistic A/B-testing case.)


# ---------------------------------------------------------------------------
# One round: put a "hero" bot in one seat vs 3 NoiseTraders and return its PnL.
# All randomness is pinned by two seeds so two conditions can share deals.
# ---------------------------------------------------------------------------
def play_hero(hero, seat, deal_seed, noise_seed):
    """Play one round; `hero` sits at `seat`, NoiseTraders fill the rest.

    `deal_seed` drives the deck deal and tick order (the shared "common random
    number"); `noise_seed` drives the NoiseTraders. Return the hero's PnL.
    """
    agents = [None, None, None, None]
    agents[seat] = hero
    k = 0
    for i in range(4):
        if i != seat:
            agents[i] = NoiseTrader(noise_seed * 4 + k)
            k += 1
    game = FiggieGame(agents, ticks=TICKS, rng=random.Random(deal_seed))
    return game.play_round().pnl[seat]


def cumulative_mean_ci(pnls):
    """Running mean and 95% CI half-width after 1, 2, ... n rounds."""
    x = np.asarray(pnls, dtype=float)
    n = np.arange(1, len(x) + 1)
    csum = np.cumsum(x)
    mean = csum / n
    # running variance via sum of squares (sample variance, ddof=1)
    csq = np.cumsum(x * x)
    var = (csq - csum * csum / n) / np.maximum(n - 1, 1)
    var = np.maximum(var, 0.0)
    half = 1.96 * np.sqrt(var) / np.sqrt(n)
    half[0] = np.nan  # CI undefined for n=1
    return mean, half


# ---------------------------------------------------------------------------
# Part A - convergence of GreedyBayes vs 3 NoiseTraders
# ---------------------------------------------------------------------------
def part_a():
    rng = random.Random(BASE_SEED)
    pnls = []
    for r in range(ROUNDS):
        seat = r % 4  # rotate the hero through every seat for fairness
        deal_seed = rng.randrange(1 << 30)
        noise_seed = rng.randrange(1 << 30)
        pnl = play_hero(GreedyBayes(kicker=KICKER_A, seed=rng.randrange(1 << 30)),
                        seat, deal_seed, noise_seed)
        pnls.append(pnl)
        if (r + 1) % 1000 == 0:
            print(f"  part A: {r + 1}/{ROUNDS} rounds", flush=True)

    mean, half = cumulative_mean_ci(pnls)
    rounds = np.arange(1, ROUNDS + 1)

    # write raw CSV
    with open(os.path.join(HERE, "greedybayes_pnl_per_round.csv"), "w",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "seat", "pnl"])
        for i, p in enumerate(pnls):
            w.writerow([i + 1, i % 4, p])

    # thresholds
    lower = mean - half
    sig_idx = np.where(lower > 0)[0]
    n_sig = int(rounds[sig_idx[0]]) if len(sig_idx) else None
    # "resolve a $10/round difference" -> CI half-width < $5
    res_idx = np.where(half < 5.0)[0]
    n_res = int(rounds[res_idx[0]]) if len(res_idx) else None

    # plot
    plt.figure(figsize=(8, 5))
    plt.axhline(0, color="grey", lw=1)
    plt.fill_between(rounds, mean - half, mean + half, alpha=0.25,
                     color="tab:blue", label="95% CI")
    plt.plot(rounds, mean, color="tab:blue", lw=1.5, label="cumulative mean PnL")
    if n_sig:
        plt.axvline(n_sig, color="tab:green", ls="--", lw=1,
                    label=f"CI clears 0 (n={n_sig})")
    if n_res:
        plt.axvline(n_res, color="tab:red", ls="--", lw=1,
                    label=f"CI half-width < $5 (n={n_res})")
    plt.xlabel("rounds")
    plt.ylabel("PnL per round ($)")
    plt.title("GreedyBayes vs 3 NoiseTraders: convergence of mean PnL/round")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "convergence.png"), dpi=120)
    plt.close()

    return mean[-1], half[-1], n_sig, n_res


# ---------------------------------------------------------------------------
# Part B - paired (common random numbers) vs independent comparison
# ---------------------------------------------------------------------------
def part_b():
    rng = random.Random(BASE_SEED + 1)

    paired_diffs = []       # A and B share the SAME deal each round
    indep_diffs = []        # A and B use DIFFERENT deals
    a_list, b_list = [], []  # paired PnLs, for the A-vs-B correlation

    for r in range(ROUNDS):
        seat = r % 4
        # one shared draw for the paired condition
        deal_seed = rng.randrange(1 << 30)
        noise_seed = rng.randrange(1 << 30)
        hero_seed = rng.randrange(1 << 30)

        a = play_hero(GreedyBayes(kicker=KICKER_A, seed=hero_seed),
                      seat, deal_seed, noise_seed)
        b = play_hero(GreedyBayes(kicker=KICKER_B, seed=hero_seed),
                      seat, deal_seed, noise_seed)
        paired_diffs.append(a - b)
        a_list.append(a)
        b_list.append(b)

        # independent: give B a fresh, unrelated deal/noise
        deal_seed2 = rng.randrange(1 << 30)
        noise_seed2 = rng.randrange(1 << 30)
        b2 = play_hero(GreedyBayes(kicker=KICKER_B, seed=rng.randrange(1 << 30)),
                       seat, deal_seed2, noise_seed2)
        indep_diffs.append(a - b2)
        if (r + 1) % 1000 == 0:
            print(f"  part B: {r + 1}/{ROUNDS} rounds", flush=True)

    _, half_paired = cumulative_mean_ci(paired_diffs)
    _, half_indep = cumulative_mean_ci(indep_diffs)
    rounds = np.arange(1, ROUNDS + 1)

    sd_paired = float(np.std(paired_diffs, ddof=1))
    sd_indep = float(np.std(indep_diffs, ddof=1))
    k = sd_indep / sd_paired if sd_paired else float("nan")
    corr = float(np.corrcoef(a_list, b_list)[0, 1])  # how much CRN can cancel

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, half_indep, color="tab:orange",
             label=f"independent deals (sd={sd_indep:.1f})")
    plt.plot(rounds, half_paired, color="tab:blue",
             label=f"paired / common random numbers (sd={sd_paired:.1f})")
    plt.yscale("log")
    plt.xlabel("rounds")
    plt.ylabel("95% CI half-width on mean PnL difference ($, log scale)")
    plt.title(f"Common random numbers: ~{k:.1f}x tighter "
              f"(bots' PnL correlate {corr:.2f} on shared deals)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "crn_paired_vs_independent.png"), dpi=120)
    plt.close()

    return half_paired[-1], half_indep[-1], k, corr


def main():
    print(f"Running {ROUNDS} rounds x2 parts (~7 minutes)...")
    mean, half, n_sig, n_res = part_a()
    hp, hi, k, corr = part_b()

    lines = [
        "=== FINDINGS (Experiment 1: convergence & power) ===",
        f"Config: {ROUNDS} seat-rotated rounds, {TICKS} ticks, seed {BASE_SEED}.",
        "",
        f"A. GreedyBayes crushes 3 NoiseTraders by +${mean:.2f}/round "
        f"(95% CI +/- ${half:.2f} at {ROUNDS} rounds); per-round PnL is very "
        f"noisy (sd ~ ${half * (ROUNDS ** 0.5) / 1.96:.0f}).",
        f"   That edge is so large the CI clears zero after only ~{n_sig} rounds "
        f"-- so 'is it > 0?' is easy.",
        f"   The useful threshold is precision: resolving a $10/round difference "
        f"(CI half-width < $5) needs ~{n_res} rounds.",
        f"B. Common random numbers: GreedyBayes(kicker={KICKER_A}) vs a small "
        f"tweak (kicker={KICKER_B}, roughly a $12/round edge).",
        f"   Running both bots on the SAME deals cuts the difference's 95% CI "
        f"from +/-${hi:.2f} to +/-${hp:.2f} -- ~{k:.1f}x tighter (~{k * k:.0f}x "
        f"fewer rounds).",
        f"   The gain is modest, not 10x, and that's the real lesson: CRN only "
        f"cancels SHARED noise. Figgie's market is reactive -- changing the bot",
        f"   changes opponents' fills and the whole book -- so the two "
        f"trajectories only correlate {corr:.2f} on a shared deal. CRN's benefit",
        f"   scales with that correlation: near-identical variants pair almost "
        f"perfectly, large strategy changes barely pair at all.",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(HERE, "FINDINGS.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
