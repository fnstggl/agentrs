"""North-star chart: cost and accuracy of acquiring a NEW task as accumulated experience grows (official run,
prequential). Static PNG; reads results/swm3/conceptarc/official.json."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[3] / "results" / "swm3" / "conceptarc"
o = json.loads((D / "official.json").read_text())
B = o["prequential_blocks"]
x = [int(b["experienced_before"].split("-")[0]) + 16 for b in B]
BLUE, GREY, INK, INK2, GRID = "#257de0", "#8a8a8a", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
panels = [("usd", "Dollar cost to acquire one new task", lambda v: v * 1000, "USD per task (×10⁻³)"),
          ("any3", "Accuracy on the new task (per test input, 3 attempts)", lambda v: v * 100, "% of test inputs correct")]
for ax, (m, title, f, ylab) in zip(axes, panels):
    fr = [f(b[f"fresh_{m}"]) for b in B]
    on = [f(b[f"online_{m}"]) for b in B]
    ax.plot(x, fr, color=GREY, lw=2, ls=(0, (5, 3)), marker="o", ms=4)
    ax.plot(x, on, color=BLUE, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate("memoryless agent", (x[-1], fr[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK2, fontsize=9)
    ax.annotate("continual learner", (x[-1], on[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.set_xlabel("tasks already experienced by the learner (blocks of 32 new tasks)")
    ax.set_ylabel(ylab)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xticks(x, [b["experienced_before"] for b in B])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    lo, hi = min(fr + on), max(fr + on)
    pad = (hi - lo) * 0.25 + 1e-9
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(x[0] - 12, x[-1] + 48)
d = o["diff_online_minus_fresh"]
fig.suptitle(f"ConceptARC official protocol, {o['n_tasks']} tasks, same frozen model (Claude Haiku 5.5).\nContinual − memoryless over all tasks: "
             f"accuracy {d['any3'][0]*100:+.1f} pts [{d['any3'][1]*100:+.1f}, {d['any3'][2]*100:+.1f}], "
             f"cost {d['usd'][0]*1000:+.2f}×10⁻³ USD [{d['usd'][1]*1000:+.2f}, {d['usd'][2]*1000:+.2f}]",
             x=0.01, ha="left", fontsize=9.5, color=INK)
fig.text(0.01, 0.005, "Each point: mean over the 32 tasks of that block; every task is scored before the learner learns from it "
         "(label-free). Same tasks, same order, for both agents.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.90))
fig.savefig(D / "northstar_official.png")
print(D / "northstar_official.png")
