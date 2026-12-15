"""Plot benchmark results: cost improvement over the naive baseline vs. beta.

Run after `python src/benchmark.py`, which writes results/benchmark_results.csv.
"""
import csv
import os

import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT_DIR, "results", "benchmark_results.csv")
OUT_PATH = os.path.join(ROOT_DIR, "results", "improvement_vs_beta.png")

BLUE, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def main():
    with open(CSV_PATH) as f:
        rows = list(csv.DictReader(f))
    beta = [float(r["beta"]) for r in rows]
    gain = [float(r["improvement_pct"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.scatter(beta, gain, s=60, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)

    ax.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(2.2, 35, "Dashed line at β = 1: below it the solver merges routes,\n"
            "above it the solver makes batched trips back to the depot",
            color=MUTED, fontsize=9, va="center")

    ax.set_xlabel("β (how strongly carried weight increases cost)", color=TEXT)
    ax.set_ylabel("Cost reduction vs. naive baseline (%)", color=TEXT)
    ax.set_title("Solver performance on 50 random graphs (20–100 nodes)",
                 color=TEXT, loc="left", fontsize=12)
    ax.set_ylim(-5, 105)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)

    fig.tight_layout()
    fig.savefig(OUT_PATH, facecolor="white")
    print(f"Chart saved to {os.path.relpath(OUT_PATH, ROOT_DIR)}")


if __name__ == "__main__":
    main()
