"""Draw the README chart from results/metrics.json (run evaluate.py first)."""
import json
from pathlib import Path

from chart_style import render

ROOT = Path(__file__).resolve().parents[1]
g = json.loads((ROOT / "results" / "metrics.json").read_text())["group_split"]
chosen = g["log_odds_threshold_chosen_on_training_oof"]


def draw(ax, c):
    for key, colour, label, dy in (("cost_curve_training_oof", c["neutral"], "training rows,\nout-of-fold", 16),
                                   ("cost_curve_test", c["accent"], "held-out test", -10)):
        rows = [r for r in g[key] if r["threshold"] >= -8]
        xs = [r["threshold"] for r in rows]
        ys = [r["cost_per_1000"] for r in rows]
        ax.plot(xs, ys, color=colour, lw=2)
        at = xs.index(15.0)
        ax.text(15, ys[at] + dy, label, ha="center", va="center", fontsize=11, color=c["ink"])
    ax.axvline(chosen, color=c["exception"], lw=1.5, ls="--")
    ax.text(chosen + 0.8, 140, f"threshold picked on\ntraining rows ({chosen:+.1f})", fontsize=11,
            color=c["ink"], va="top")
    ax.set_ylim(0, 150)
    ax.set_xlabel("Spam threshold, log-odds (0 = 50%, 9.2 = 99.99%)")
    ax.set_ylabel("Cost per 1,000 emails")


render(draw, "review-cost", ROOT / "assets",
       title="A cut-off near 50% keeps review cost low",
       subtitle="A legitimate email sent to spam costs 10, a missed spam costs 1")
