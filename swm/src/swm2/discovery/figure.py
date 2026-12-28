"""LEARNING_CURVES.png: unexplained share of new interventions after 0 to 10 runs on the final worlds, from the raw records. ``python -m swm2.discovery.figure``"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import records as R

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
LINES = [("main", "declared learner", "#257de0"), ("eng:net", "engineered, strengths learned from 2,200 worlds", "#f47230"), ("eng:eb", "engineered, no earlier experience", "#00b894")]
PANELS = [("known", "Practised laws"), ("laws", "Ten laws never practised"), ("simulators", "Three other simulators"), ("crucible", "Crucible worlds")]


def curve(q, a):
    get = lambda x: np.log(np.array(R.load(f"F.{q}.{x}")[f"F.{q}.{x}"]["result"]["curve"]) + 0.01)
    c = np.mean([get(f"main{k}") for k in range(3)], 0) if a == "main" else get(a)
    return np.exp(c.mean(0))


def draw(path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, ax = plt.subplots(1, 4, figsize=(13, 4.3), sharey=True)
    for x, (q, title) in zip(ax, PANELS):
        for a, name, col in LINES:
            c = curve(q, a)
            x.plot(range(11), c, color=col, lw=2, label=name, solid_capstyle="round")
            x.plot([10], c[-1:], "o", color=col, ms=6, mec="white", mew=1.5)
        x.axhline(1, color=SOFT, lw=1, ls=(0, (2, 3)))
        x.set_yscale("log")
        x.set_ylim(0.04, 8)
        x.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 4], ["5%", "10%", "20%", "50%", "100%", "200%", "400%"])
        x.minorticks_off()
        x.set_xticks([0, 2, 4, 6, 8, 10])
        x.grid(axis="y", color=GRID, lw=0.8)
        x.set_axisbelow(True)
        x.tick_params(length=0)
        for s in ("top", "right", "left"):
            x.spines[s].set_visible(False)
        x.spines["bottom"].set_color(GRID)
        x.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
        x.set_xlabel("experiments run")
    ax[0].set_ylabel("variance of new interventions\nnot explained (geometric mean)")
    ax[0].text(10, 1.08, "nothing acts", ha="right", va="bottom", color=SOFT, fontsize=9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.055, 1.0), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=160, facecolor="white")


if __name__ == "__main__":
    draw(os.path.join(R.ROOT, "LEARNING_CURVES.png"))
