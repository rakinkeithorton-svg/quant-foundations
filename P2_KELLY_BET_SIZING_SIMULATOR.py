"""
Kelly Bet Sizing Simulator
--------------------------
Game rules (a game that is genuinely in your favour):
  - Each round is a coin-flip-style bet that pays even money (win $1 per $1 bet)
  - You win with probability P_WIN = 0.60, lose with probability 0.40
  - You bet a fixed FRACTION of your current bankroll every round
  - Start with $100, play 500 rounds, repeat for 10,000 independent paths

Question: which fraction of the bankroll should you bet?
"""
import math
import random

P_WIN = 0.60
PAYOUT = 1.0          # net profit per $1 bet when you win (even money)
START = 100.0
N_BETS = 500
N_PATHS = 10_000
RUIN_LEVEL = 1.0      # "ruined" = ending below 1% of the starting bankroll
FRACTIONS = [0.05, 0.10, 0.20, 0.40, 0.60]


# ---------- Part 1: theory ----------

def kelly_fraction(p, b):
    """Kelly formula: f* = p - q/b  (p = win prob, b = net odds)."""
    q = 1 - p
    return p - q / b


def growth_rate(f, p, b):
    """Expected log-growth of bankroll per bet when betting fraction f.
    g(f) = p*ln(1 + b*f) + q*ln(1 - f)
    Positive -> bankroll grows over time. Negative -> it shrinks, even
    though every single bet has positive expected value."""
    q = 1 - p
    return p * math.log(1 + b * f) + q * math.log(1 - f)


# ---------- Part 2: simulation ----------

def play_path(f, n_bets, keep_history=False):
    """Play one full path and return the final bankroll
    (and the whole history if keep_history=True)."""
    bankroll = START
    history = [bankroll]
    for _ in range(n_bets):
        stake = bankroll * f
        if random.random() < P_WIN:
            bankroll += stake * PAYOUT
        else:
            bankroll -= stake
        if keep_history:
            history.append(bankroll)
    return (bankroll, history) if keep_history else bankroll


def simulate(f, n_paths, n_bets):
    """Run many paths and summarise the final bankrolls."""
    finals = [play_path(f, n_bets) for _ in range(n_paths)]
    finals.sort()
    return {
        "median": finals[n_paths // 2],
        "mean": sum(finals) / n_paths,
        "p10": finals[int(n_paths * 0.10)],
        "p90": finals[int(n_paths * 0.90)],
        "below_start": sum(x < START for x in finals) / n_paths,
        "ruined": sum(x < RUIN_LEVEL for x in finals) / n_paths,
    }


# ---------- Part 3: main ----------

if __name__ == "__main__":
    random.seed(42)

    f_star = kelly_fraction(P_WIN, PAYOUT)
    print(f"Win prob {P_WIN:.0%}, even money.  Kelly fraction f* = {f_star:.0%}")
    print(f"Edge per bet (EV per $1 staked) = {P_WIN * PAYOUT - (1 - P_WIN):+.2f}\n")

    header = (f"{'bet %':>6} {'g per bet':>10} {'median':>12} {'mean':>14} "
              f"{'10th pct':>10} {'90th pct':>14} {'<start':>7} {'ruined':>7}")
    print(header)
    print("-" * len(header))

    for f in FRACTIONS:
        g = growth_rate(f, P_WIN, PAYOUT)
        s = simulate(f, N_PATHS, N_BETS)
        print(f"{f:>6.0%} {g:>+10.4f} {s['median']:>12,.2f} {s['mean']:>14,.2f} "
              f"{s['p10']:>10,.2f} {s['p90']:>14,.2f} "
              f"{s['below_start']:>7.1%} {s['ruined']:>7.1%}")

    # The bet size where growth turns negative (found by scanning)
    f = 0.0001                       # start just above 0 (g(0) is exactly 0)
    while growth_rate(f, P_WIN, PAYOUT) > 0:
        f += 0.0001
    print(f"\nGrowth rate turns negative at about f = {f:.1%} "
          f"(roughly twice Kelly).")

    # Optional chart of sample paths, if matplotlib is installed
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
        for ax, f in zip(axes, [0.05, 0.20, 0.60]):
            for _ in range(40):
                _, hist = play_path(f, N_BETS, keep_history=True)
                ax.plot([max(h, 0.01) for h in hist], lw=0.7, alpha=0.7)
            ax.axhline(START, color="black", ls="--", lw=0.8)
            ax.set_yscale("log")
            ax.set_title(f"Bet {f:.0%} of bankroll")
            ax.set_xlabel("bet number")
        axes[0].set_ylabel("bankroll ($, log scale)")
        plt.tight_layout()
        plt.savefig("kelly_paths.png", dpi=150)
        print("Saved chart: kelly_paths.png")
    except ImportError as e:
        print(f"Chart skipped, import failed: {e}")