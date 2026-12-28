"""Everything of the final report that is a number, a program or a picture, made from the saved records and nothing else.

python -m swm2.discovery2.report [--rehearsal]
  results/swm3/discovery2/CONCLUSIONS.md      the 18 verdicts with all numbers their rules used
  results/swm3/discovery2/AUTONOMOUS.md       what the system itself wrote: programs, edits of learners, edits of improvers - accepted and rejected
  results/swm3/discovery2/TRACES.md           investigations step by step
  results/swm3/discovery2/COSTS.md            compute, all categories, failed runs included
  results/swm3/discovery2/figures/*.png
  results/swm3/discovery2/DELIVERABLES.md     section 76: exists, partly, missing
  results/swm3/discovery2/MANIFEST.json       every artifact with hash, size and the job that makes it
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

from . import claims as C
from . import rec as R
from . import views as V

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OUT = R.ROOT


# ---- text ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def num(v):
    if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float, np.floating)) for x in v):
        return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    if isinstance(v, dict):
        return "; ".join(f"{k}: {num(q)}" for k, q in v.items())
    if isinstance(v, (float, np.floating)):
        return f"{v:.3g}"
    return str(v)


def conclusions():
    L = ["# The 18 conclusions, recomputed from the records", "", "Verdicts follow the rules frozen before the confirmation worlds were drawn (`claims.py`). Intervals: 95 %, kinds of worlds, worlds and trainings resampled.", ""]
    res = {}
    for k, v in C.CLAIMS.items():
        try:
            res[k] = C.judge(k, v)
        except LookupError as e:
            res[k] = {"status": "NOT TESTED", "why": f"missing records: {e}"}
    L += ["| # | Question | Verdict | Main measurement |", "|---|---|---|---|"] + [f"| {k} | {C.CLAIMS[k]['question']} | **{r['status']}** | {r.get('best') or r.get('why')} |" for k, r in res.items()]
    for k, r in res.items():
        L += ["", f"## {k}. {C.CLAIMS[k]['question']}", "", f"**{r['status']}**. {r.get('best') or r.get('why')}", "", f"Rule: {C.CLAIMS[k]['rule']}.", ""]
        L += [f"- {q}: {num(z)}" for q, z in (r.get("measured") or {}).items()]
    return "\n".join(L) + "\n", res


def programs(rows, n=400):
    return [f"  - `{x}`" for x in rows[:n]]


def autonomous():
    L = ["# Written by the system itself", "", "Extracted from the records without selection by a person. Accepted and rejected candidates are both listed; hypotheses of the researcher are in `HYPOTHESES.md`.", "", "## Programs invented from one surprise", "",
         "| record | kind of world | invented | candidates looked at | error in the next world, mean over 1-12 experiments: without, with, with a random program |", "|---|---|---|---|---|"]
    for pre in ("E3\\.surprise(?:_few|_grown|_later|_after_life)?", "C3[gh]?"):
        for j, r in V.have(pre + r"\.(?!growth)[\w.]+").items():
            if "ideas" in r:
                x = r["x"]
                L.append(f"| {j} | {r['family']} | {', '.join(f'`{i}`' for i in r['ideas']) or 'nothing passed'} | {r['looked']} | {np.mean(x['without.same']):.2f}, {np.mean(x['idea.same']):.2f}, {np.mean(x['random.same']):.2f} |")
    L += ["", "## Edits of learners", "", "Every line is one search. `kept` were adopted because practice improved; the gain is measured on worlds the search never saw.", ""]
    for pre in ("E8", "E9"):
        for j, d in V.have(pre + r"\.trial\.(?!search).*").items():
            for r in d.get("rows", []):
                if "kept" in r:
                    L.append(f"- {j}, replicate {r['rep']}: tried {r['tried']}, kept {len(r['kept'])}, gain {r['gain']:+.3f}: " + ("; ".join(f"{k['slot']} := `{k['program']}`" for k in r["kept"]) or "nothing"))
    L += ["", "## Training rules", "", "Long searches that start from the plain gradient. Inputs of `update`: gradient, its running mean, its running size, weight, last change, progress, trend of the loss, size in the layer; of `pace`: progress, steps / 100. After every round the result was checked on new practice problems; `taken` lists the rounds whose result replaced the rule.", "",
          "| search | measurements | programs tried | gain on problems the search never saw | update | pace | rounds taken |", "|---|---|---|---|---|---|---|"]
    for j, d in V.have(r"E8\.trial\.search_.*").items():
        r = d["rows"][0]
        L.append(f"| {j[9:]} | {r['spent']:.0f} | {r['tried']} | {r['gain']:+.3f} | `{r['programs']['update']}` | `{r['programs']['pace']}` | {', '.join(str(q['round']) for q in d['log'] if q['taken']) or 'none'} of {len(d['log'])} |".replace("|(", "| ("))
    L += ["", "## Edits of improvers", "", "An improver works on its own six programs. `kept` passed its own rule of acceptance; the independent test (30 new problems, outside its reach) decided whether the next generation uses them.", ""]
    for j, d in V.have(r"E9\.make\.(?:raw_self|self|rec).*").items():
        t = d.get("independent test")
        tried = list(dict.fromkeys((q["slot"], q["program"]) for q in d.get("log", []) if "slot" in q))
        L.append(f"- **{j}**: {len(tried)} edits measured; kept " + ("; ".join(f"{k['slot']} := `{k['program']}` ({k['gain']:+.2f} +- {k['se']:.2f})" for k in d["kept"]) or "nothing") + (f"; independent test {t['gain']:+.3f} +- {t['se']:.3f}: {'taken' if t['taken'] else 'not taken'}" if t else ""))
        kept = {(k["slot"], k["program"]) for k in d["kept"]}
        L.append("  - not kept: " + "; ".join(f"{a} := `{b}`" for a, b in tried if (a, b) not in kept)[:1800])
    return "\n".join(L) + "\n"


def costs():
    rows = [json.loads(q) for q in open(os.path.join(OUT, "COMPUTE_LEDGER.jsonl"))]
    by, L = {}, ["# Compute", "", "One core of the machine of this session, no GPU, no money. Failed and repeated runs are included.", "", "| Category | Runs | Failed | CPU hours |", "|---|---|---|---|"]
    for r in rows:
        q = by.setdefault(r["category"], [0, 0, 0.0])
        q[0] += 1
        q[1] += r["status"] != "complete"
        q[2] += r["cpu_s"] / 3600
    L += [f"| {k} | {a} | {b} | {c:.2f} |" for k, (a, b, c) in sorted(by.items(), key=lambda q: -q[1][2])]
    L += [f"| all | {len(rows)} | {sum(q[1] for q in by.values())} | {sum(q[2] for q in by.values()):.2f} |", "", "| Experiment | CPU hours |", "|---|---|"]
    ex = {}
    for r in rows:
        ex[r["job"].split(".")[0]] = ex.get(r["job"].split(".")[0], 0) + r["cpu_s"] / 3600
    return "\n".join(L + [f"| {k} | {v:.2f} |" for k, v in sorted(ex.items())]) + "\n"


def traces():
    L = ["# Traces", "", "Written by `trace.py` from what the system held at that moment. The records `runs/TRACE.*.json` contain everything; long lists are cut here.", ""]

    def show(v, d=0):
        pad = "  " * d
        if isinstance(v, dict):
            out = []
            for k, q in v.items():
                if isinstance(q, (dict, list)) and len(json.dumps(q, default=str)) > 160:
                    out += [f"{pad}- **{k}**"] + show(q, d + 1)
                else:
                    out.append(f"{pad}- **{k}**: {json.dumps(q, default=str)}")
            return out
        if isinstance(v, list):
            out = []
            for i, q in enumerate(v[:14]):
                s = json.dumps(q, default=str)
                out += [f"{pad}- {s}"] if len(s) < 260 else [f"{pad}- *{i + 1}*"] + show(q, d + 1)
            return out + ([f"{pad}- ... {len(v) - 14} more in the record"] if len(v) > 14 else [])
        return [f"{pad}- {v}"]
    for j, r in V.have(r"TRACE\..*").items():
        L += [f"## {j}", ""] + show(r) + [""]
    return "\n".join(L) + "\n"


def manifest():
    from . import freeze
    T = dict(freeze.table())
    T.update(freeze.plan(990000, True))
    if os.path.exists(freeze.DRAW):
        T.update(freeze.plan(R.read_json(freeze.DRAW)["start"]))
    W, out = {w: k for k, v in T.items() for w in v.get("writes", ())}, {}
    d = os.path.dirname(R.art("x"))
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        out[f] = {"bytes": os.path.getsize(p), "sha256": R.file_hash(p), "made by": W.get(f) or W.get(re.sub(r"\.(start|\d+)\.pkl$", ".pkl", f))}
    return {"how": "python experiments/swm3/discovery2/run.py go \"<job>\" 1", "artifacts": out, "bytes": sum(v["bytes"] for v in out.values())}


# ---- pictures -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
DELIVERABLES = (                                                                             # directive, section 76: what counts as evidence that it exists -> (jobs that must all be valid, files)
    ("working integrated learning system", (r"E10\.exam\.after_base\..*", r"C4\.grown_base\..*", r"E3\.life\.full\..*"), ("src:grown.py", "src:learner.py")),
    ("repaired experimental integrity", (r"A0\..*",), ("PREVIOUS_EXPERIMENT_AUDIT.md", "test:test_previous.py")),
    ("several serious trainable architectures", (r"E4\.train\..*",), ("src:nets.py", "src:kernel.py", "src:attend.py")),
    ("much larger variety of mathematical mechanisms", (r"E5\..*",), ("src:families.py", "src:engines.py")),
    ("learned policy for several experiments", (r"E2\..*", r"C2\..*"), ("src:policy.py",)),
    ("trainable updating of beliefs", (r"E4\.train\.(kernel|basis|slots|attend)\..*", r"C1\.(kernel|basis|slots|attend)\..*"), ()),
    ("autonomous construction of representations", (r"E3\.life\..*", r"C3\.growth\..*"), ("src:induce.py", "src:graph.py")),
    ("one surprise carried to another world", (r"E3\.surprise.*", r"C3g?h?\.(?!growth).*"), ()),
    ("persistent memory judged by later use", (r"E10\.remember\..*", r"C4\.(library|counts|episodes|both)\..*"), ("src:sustain.py",)),
    ("environment with real training of networks", (r"E7\.problems\.(tr|dv).*",), ("src:ml.py",)),
    ("transfer matrices from simulation to real training", (r"E6\..*", r"C5\..*"), ("src:transfer.py",)),
    ("bounded search for the structure of learning algorithms", (r"E8\.trial\..*",), ("src:improve.py", "src:targets.py")),
    ("improvement procedure that can be edited", (r"E9\.make\..*",), ("src:improve.py",)),
    ("generations compared on the same targets", (r"E9\..*", r"C7\..*"), ()),
    ("independent verification system", (), ("src:audit.py", "test:test_audit.py", "EXPERIMENT_CONTRACT.json")),
    ("deliberately broken implementations", (), ("src:broken.py",)),
    ("curves for training adequacy", (r"E4\.train\..*_long",), ("figures/adequacy.png",)),
    ("learning curves over experiments", (r"C1\..*",), ("figures/same_histories.png",)),
    ("learning curves over previous experience", (r"E10\..*", r"C4\..*"), ("figures/experience.png",)),
    ("learning curves over variety of mechanisms", (r"E5\..*",), ("figures/diversity.png",)),
    ("learning curves over computation", (r"E7\.quality\..*", r"C6\.quality\..*"), ("figures/real_training.png",)),
    ("results for every kind of mechanism", (r"C1\.(kernel|basis|hand)\..*",), ("figures/by_kind.png",)),
    ("cold start and shared cost", (r"C6\..*",), ("COSTS.md",)),
    ("complete history of accepted and rejected changes", (r"E8\.trial\..*", r"E9\.make\..*"), ("AUTONOMOUS.md",)),
    ("record of negative results", (), ("FAILURE_LEDGER.md",)),
    ("commands that reproduce everything", (), ("RESEARCH_STATE.md", "run")),
    ("archive and manifest of raw records and checkpoints", (), ("MANIFEST.json",)),
    ("test from a clean checkout", (), ("CLEAN_CHECKOUT.md",)),
    ("what the system found apart from what Claude built", (r"E3\.surprise\..*",), ("AUTONOMOUS.md", "HYPOTHESES.md")),
    ("recommendation for the next decisive experiment", (), ("REPORT.md",)))


def deliverables():
    """Section 76: exists, partly there or missing - decided by valid records and files, not by hand."""
    from . import audit as A
    c = R.read_json(A.CONTRACT)
    jobs, L = [j for e in c["experiments"].values() for j in e["jobs"]], ["# The 30 deliverables", "", "Decided by `report.py` from valid records and existing files.", "", "| # | Deliverable | State | Valid records | Missing |", "|---|---|---|---|---|"]
    src, test, run = R.HERE, os.path.join(R.HERE, "../../../tests/swm2/discovery2"), os.path.join(R.HERE, "../../../experiments/swm3/discovery2/run.py")
    ok = {j["job"]: not A.verify(j, c.get("frozen")) for j in jobs}
    for i, (name, pats, files) in enumerate(DELIVERABLES, 1):
        J_ = [k for k in ok if any(re.fullmatch(p, k) for p in pats)]
        none = [p.replace("\\", "") for p in pats if not any(re.fullmatch(p, k) for k in ok)]
        path = lambda f: os.path.join(src, f[4:]) if f[:4] == "src:" else os.path.join(test, f[5:]) if f[:5] == "test:" else run if f == "run" else os.path.join(OUT if OUT != R.ROOT and os.path.exists(os.path.join(OUT, f)) else R.ROOT, f)
        lost = [f for f in files if not os.path.exists(path(f))] + [f"{k}" for k in J_ if not ok[k]][:3] + [f"no job {p}" for p in none]
        n = sum(ok[k] for k in J_)
        state = "exists" if not lost else "missing" if (n == 0 and pats) or (not pats and len([f for f in files if not os.path.exists(path(f))]) == len(files)) else "partly"
        L.append(f"| {i} | {name} | **{state}** | {n} of {len(J_)} | {', '.join(lost).replace('|', '/') or '-'} |")
    return "\n".join(L) + "\n"


def axes(w=7.2, h=4.2, n=1, **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as P
    P.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                       "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1, "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True, "legend.frameon": False})
    fig, ax = P.subplots(1, n, figsize=(w, h), squeeze=False, **kw)
    return fig, ax[0]


def title(fig, head, sub):
    fig.text(0.012, 0.985, head, fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.012, 0.925, sub, fontsize=9.5, color=MUTED, va="top")


def ends(ax, items, least):
    """Names at the line ends, moved apart where they would touch."""
    items = sorted(items, key=lambda q: q[1])
    y = [q[1] for q in items]
    for _ in range(200):
        for i in range(1, len(y)):
            if y[i] - y[i - 1] < least:
                m = (y[i] + y[i - 1]) / 2
                y[i - 1], y[i] = m - least / 2, m + least / 2
    lo, hi = ax.get_xlim()
    at = max(q[0] for q in items) + (hi - lo) * 0.045                                        # all names in one column, with a thin line back to their curve
    for (x, y0, t, c), v in zip(items, y):
        ax.annotate(t, xy=(x, y0), xytext=(at, v), va="center", fontsize=9, color=INK, annotation_clip=False, arrowprops=dict(arrowstyle="-", color=c, lw=0.8, shrinkA=0, shrinkB=5))


def lines(name, head, sub, curves, xlabel, ylabel, ticks=None, log=False, least=0.09, room=0.80, h=4.4):
    """curves: [(label, x, y, colour index)]"""
    fig, (ax,) = axes(h=h)
    for t, x, y, c in curves:
        ax.plot(x, y, color=COL[c], lw=2, solid_capstyle="round", label=t)
        ax.plot(x[-1:], y[-1:], "o", ms=8, color=COL[c], mec="white", mew=2)
    if log:
        ax.set_xscale("log")
    if ticks:
        ax.set_xticks(ticks[0], ticks[1])
        ax.minorticks_off()
    ax.set_xlabel(xlabel), ax.set_ylabel(ylabel)
    fig.subplots_adjust(left=0.1, right=room, top=0.84, bottom=0.13)
    if log:
        for t, x, y, c in curves:
            ax.annotate(t, (x[-1], y[-1]), (10, 0), textcoords="offset points", va="center", fontsize=9)
    else:
        ends(ax, [(x[-1], y[-1], t, COL[c]) for t, x, y, c in curves], least)
    title(fig, head, sub)
    save(fig, name)


def save(fig, name):
    import matplotlib.pyplot as P
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(OUT, "figures", name + ".png"), dpi=200, facecolor="white")
    P.close(fig)


def mean_by(x, f):
    return np.mean([x[f == g].mean(0) for g in np.unique(f)], 0)


NAMES = {"kernel": "grows with evidence", "basis": "learned functions, fixed", "hand": "hand-written terms", "gp_raw": "no practice", "attend": "Transformer over evidence", "slots": "recurrent belief", "frozen": "random functions"}
YLAB = "log(unexplained share + 0.01), lower is better"


def fig_histories():
    c = []
    for i, k in enumerate(("kernel", "basis", "hand", "gp_raw", "attend", "slots")):
        x, f, ks = C.histories(k)
        c.append((NAMES[k], ks, mean_by(x.mean(0), f), i))
    lines("same_histories", "Same observations, different learners", "24 kinds of mechanisms nobody had looked at; every learner sees the same experiments", c, "experiments seen", YLAB, room=0.74)


def fig_kinds():
    a, f, _ = C.histories(C.SYSTEM)
    b, _, _ = C.histories("hand")
    o, _, _ = C.histories(C.SYSTEM, "other")
    K = sorted(np.unique(f), key=lambda k: a[:, f == k, -1].mean())
    fig, (ax,) = axes(7.2, 6.6)
    ax.grid(axis="y", visible=False), ax.grid(axis="x", visible=True)
    for i, k in enumerate(K):
        v = [z[:, f == k, -1].mean() for z in (a, b, o)]
        ax.plot(v[:2], [i, i], color=GRID, lw=3, zorder=1)
        for x, c, dy in zip(v, (COL[0], COL[1], COL[2]), (0.17, -0.17, 0) if abs(v[0] - v[1]) < 0.2 else (0, 0, 0)):   # equal results next to each other, not on top of each other
            ax.plot(x, i + dy, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
    ax.axvline(-2, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.set_ylim(-0.8, len(K) + 0.4)
    ax.text(-1.95, len(K) - 0.1, "12.5 % unexplained", fontsize=9, color=MUTED, ha="left")
    ax.set_yticks(range(len(K)), K)
    ax.set_xlabel("log(unexplained share + 0.01) after 12 experiments, lower is better")
    for x, t in zip((COL[0], COL[1], COL[2]), ("system", "hand-written terms", "system with evidence of another world")):
        ax.plot([], [], "o", ms=8, color=x, label=t)
    fig.legend(loc="lower center", ncol=3, fontsize=9)
    fig.subplots_adjust(left=0.25, right=0.97, top=0.88, bottom=0.14)
    title(fig, "Every unfamiliar kind of mechanism", "Error after 12 experiments, mean of three trainings")
    save(fig, "by_kind")


def fig_experience():
    from . import sustain as Y
    c = []
    for i, (k, W, t) in enumerate((("both", (15, 60, 240), "network and programs"), ("net", (40, 120, 280, 600), "network only"), ("library", (15, 60, 240), "programs only"), ("counts", (60, 960), "counts of fixed programs"))):
        y = []
        for w in W:
            e, f, ks = C.experience(f"{k}.w{w}")
            y.append(float(mean_by(np.array([[Y.cost(q, ks, -2.0) for q in s] for s in e]).mean(0), f)))
        c.append((t, list(W), y, i))
    b = C.costs("base")
    base = float(mean_by(b[0].mean(0), b[1]))
    fig, (ax,) = axes(h=4.4)
    for t, x, y, i in c:
        ax.plot(x, y, color=COL[i], lw=2, label=t), ax.plot(x, y, "o", ms=8, color=COL[i], mec="white", mew=2)
    ax.axhline(base, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.annotate(f"no practice: {base:.1f}", (1, base), (6, 0), xycoords=("axes fraction", "data"), textcoords="offset points", va="center", fontsize=9, color=MUTED)
    ax.set_xscale("log"), ax.set_xticks([15, 60, 240, 960], ["15", "60", "240", "960"]), ax.minorticks_off(), ax.set_ylim(0, 1.08 * max(max(y) for _, _, y, _ in c))
    ax.set_xlabel("worlds met before"), ax.set_ylabel("experiments to 12.5 % unexplained")
    fig.legend(loc="lower center", ncol=4, fontsize=8.5)
    fig.subplots_adjust(left=0.09, right=0.84, top=0.84, bottom=0.22)
    title(fig, "Does earlier experience make learning cheaper?", "Unfamiliar kinds of mechanisms; 24 = goal not reached; mean of three lives; learner with a fixed noise level")
    save(fig, "experience")


def fig_memory(names=None):
    """E18 and E21 side by side: earlier worlds of the same kind; earlier other kinds, unlike ones (E20) or ones that share parts (E21)."""
    from . import arrangements as A
    read = lambda n: R.read_json(os.path.join(R.ROOT, n)) if os.path.exists(os.path.join(R.ROOT, n)) else {}
    e18, e20 = read("ENCOUNTERS.json"), read("CROWD.json")
    names = names or (R.read_json(A.DRAWN)["alphabets"] if os.path.exists(A.DRAWN) else [])
    if not (e18 and e20 and names) or any(not R.done(f"E21.{a}.{s}.{f}") for a in names for s, q in (("exam", 1), ("big", 2)) for f in A.kinds(a)[q]):
        raise LookupError("E18, E20 or E21")
    from .sustain import cost
    X, f = A.tables(names)[0]
    B, g = A.tables(names)[1]
    to = lambda M, k: float(np.exp(mean_by(np.array([np.log(cost([0.01, *e], [0, *A.KS], -2)) for e in M]), k)))
    fig, ax = axes(w=10.4, h=4.5, n=2, sharey=True)
    c = {k.split()[1]: v for k, v in e18["experiments to 12.5 % (geometric mean, 24 = not reached)"]["new kinds"].items() if k.startswith("met ")}
    n = sorted(c, key=int)
    ax[0].plot(range(len(n)), [c[k] for k in n], color=COL[0], lw=2), ax[0].plot(len(n) - 1, c[n[-1]], "o", ms=8, color=COL[0], mec="white", mew=2)
    ax[0].set_xticks(range(len(n)), n), ax[0].set_xlabel("earlier worlds of the same kind"), ax[0].set_ylabel("experiments to 12.5 % unexplained")
    ax[0].set_title("Meeting the same kind again (E18)", fontsize=10, loc="left", color=INK)
    q = e20["experiments to 12.5 %"]
    L_ = [("unlike kinds (E20)", [int(k) for k in q], list(q.values()), 1), ("shared parts (E21)", list(A.LEVELS), [to(X[str(k)], f) for k in A.LEVELS], 0), ("shared parts, larger worlds", list(A.LEVELS), [to(B[str(k)], g) for k in A.LEVELS], 2)]
    for t, x, y, i in L_:
        ax[1].plot(x, y, color=COL[i], lw=2), ax[1].plot(x[-1:], y[-1:], "o", ms=8, color=COL[i], mec="white", mew=2)
    ax[1].set_ylim(0, 1.1 * max(max(y) for _, _, y, _ in L_)), ax[1].set_xlabel("other kinds met before, this one never"), ax[1].tick_params(labelleft=True)
    ax[1].set_title("Kinds never met before", fontsize=10, loc="left", color=INK)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.78, bottom=0.13, wspace=0.12)
    ends(ax[1], [(x[-1], y[-1], t, COL[i]) for t, x, y, i in L_], 0.42)
    title(fig, "When does experience make a new mechanism cheaper?", "Geometric mean of the experiments needed, 24 = goal not reached. Unlike kinds and kinds with shared parts are different test worlds")
    save(fig, "memory")


def fig_surprise():
    from . import labs as L
    R_, f, _ = C.surprises(L.families("surprise_confirm") if C.PRE == "C" else L.families("surprise"))
    ks = R_[0]["ks"]
    m = lambda a: mean_by(np.array([r["x"][a] for r in R_]), f)
    lines("one_surprise", "One surprising world, one invention, the next world", "Kinds with a missing primitive; the invention comes from world A, the error is measured in world B", [("written by a person", ks, m("oracle.same"), 1), ("own invention", ks, m("idea.same"), 0), ("random program", ks, m("random.same"), 2), ("no program", ks, m("without.same"), 3)],
          "experiments in world B", YLAB, room=0.78, least=0.14)


def fig_training():
    from . import curves
    rows = list(C.many(r"6\.quality\.(\d+)").values())
    T = curves.table(rows)
    want = [("learner E6.all360.s0 2 adamw", "learner, physics and real practice"), ("learner E6.none360.s0 2 adamw", "learner, real practice only"), ("best list adamw", "fixed list of schedules"), ("halving adamw", "successive halving"), ("oracle adamw", "always the best schedule")]
    fig, ax = axes(9.2, 4.0, n=3, sharey=True)
    for a, (g, q) in zip(ax, T.items()):
        a.grid(axis="y", visible=False), a.grid(axis="x", visible=True)
        for i, (k, t) in enumerate(want[::-1]):
            m, lo, hi = [np.exp(-v) for v in q[k]["against tuned adamw"]]
            a.plot([lo, hi], [i, i], color=COL[0], lw=2), a.plot(m, i, "o", ms=8, color=COL[0], mec="white", mew=2)
        a.axvline(1, color=MUTED, lw=1.5, ls=(0, (4, 3)))
        a.set_xscale("log"), a.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"]), a.minorticks_off()
        a.set_title(f"goal: {float(g):.0%} from the best", fontsize=9.5, color=MUTED, loc="left")
        a.set_yticks(range(len(want)), [t for _, t in want[::-1]])
    ax[1].set_xlabel("cost of training runs, tuned AdamW = 1 (lower is better)")
    fig.subplots_adjust(left=0.3, right=0.98, top=0.79, bottom=0.14, wspace=0.12)
    title(fig, "Real training: cost until the goal", "Unfamiliar data and architectures; the learner's own computing is not included here")
    save(fig, "real_training")


def fig_improvers():
    """Mean over the three kinds of learners nobody practised on, damaged."""
    D = C.raw_trials()
    m = lambda g, s=None: np.mean([v for k, v in D.items() if k[0] == g and (s is None or k[1] == s)])
    S = sorted({k[1] for k in D})
    fig, (ax,) = axes(h=4.2)
    G = ("I0", "raw_self1", "raw_self2", "raw_self3")
    for i, s in enumerate(S):
        y = [m(g, s) for g in G]
        ax.plot(range(4), y, color=COL[i], lw=2, label=f"line {int(s) + 1}, works on itself too"), ax.plot(range(4), y, "o", ms=8, color=COL[i], mec="white", mew=2)
    ax.plot([0, 1, 3], [m("I0"), m("raw_prac1"), m("raw_prac3")], color=MUTED, lw=2, ls=(0, (4, 3)), label="practice only, all lines")
    ax.plot([0, 1, 3], [m("I0"), m("prac1"), m("prac3")], color=INK, lw=2, ls=(0, (1, 2)), label="practice only, best programs of a person")
    ax.set_xticks(range(4), ["start", "generation 1", "generation 2", "generation 3"]), ax.set_ylabel("repaired (log error, higher is better)")
    ax.set_xlim(-0.15, 3.3), fig.legend(loc="lower center", ncol=3, fontsize=8.5)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.26)
    title(fig, "Do improvers get better?", "Three independent lines, three kinds of learners never practised on, equal numbers of measurements")
    save(fig, "improvers")


def fig_diversity():
    T = V.nets("E5", "fresh")
    if len([k for k in T if k.startswith("kinds")]) < 4:
        raise LookupError("E5")
    c = []
    for i, k in enumerate(("1", "4", "12")):
        c.append((f"{k} experiment" + ("s" if k != "1" else ""), [5, 10, 20, 40], [T[f"kinds{n}"]["error"][k][0] for n in (5, 10, 20, 40)], i))
    lines("diversity", "More kinds of mechanisms, the same amount of practice", "300 practice worlds and equal steps in all cases; error on laws of 40 known kinds never seen", c, "different kinds in the 300 practice worlds", YLAB, ticks=([5, 10, 20, 40], ["5", "10", "20", "40"]), log=True, room=0.82)


def fig_adequacy():
    A = V.adequacy()
    c = []
    for i, (k, t) in enumerate((("kernel.s0", "grows with evidence"), ("basis_long", "learned functions"), ("attend_long", "Transformer over evidence"), ("slots_long", "recurrent belief"))):
        if f"E4.{k}" in A:
            v = A[f"E4.{k}"]["validation"]
            c.append((t, [q[0] for q in v], [q[1] for q in v], i))
    if len(c) < 3:
        raise LookupError("long trainings")
    lines("adequacy", "Was training long enough?", "Validation error of the longest training of every architecture", c, "training steps", YLAB, room=0.76)


FIG = [fig_histories, fig_kinds, fig_experience, fig_memory, fig_surprise, fig_training, fig_improvers, fig_diversity, fig_adequacy]


def dependence():
    """How much of a mean over kinds rests on one kind. Computed after the confirmation, decides nothing."""
    rows = []

    def add(claim, what, d, f):
        d, f = np.atleast_2d(d), np.asarray(f)
        K = np.unique(f)
        m = {k: float(d[:, f == k].mean()) for k in K}
        top = max(m, key=lambda k: m[k])
        rest = C.boot(d[:, f != top], f[f != top]) if len(K) > 3 else None
        rows.append(f"| {claim} | {what} | {C.fmt(C.boot(d, f))} | {np.median(list(m.values())):+.2f} | {np.mean([v > 0 for v in m.values()]):.0%} of {len(K)} | {top} ({m[top]:+.2f}) | {C.fmt(rest) if rest else 'too few kinds'} |")

    a, f, _ = C.histories(C.SYSTEM)
    o = C.histories(C.SYSTEM, "other")[0]
    add("1", "own against foreign evidence, 12 experiments", (o - a)[:, :, -1], f)
    for k in C.FIXED:
        add("2", f"against {NAMES.get(k, k)}", (C.histories(k)[0] - a).mean(2), f)
    add("2", "against learned functions, fixed", (C.histories("basis")[0] - a).mean(2), f)
    E, w = C.ends([r for d in C.many(r"2\.physical\.(\d+)").values() for r in d["rows"]], "cluster")
    A = C.lines(E, "Q:E2.w.boot1")
    add("3", "learned choice against random", A - E["random"], w)
    add("3", "learned choice against the best fixed rule", A - E["info"], w)
    G_ = [r for d in C.many(r"3\.growth\.(\w+)").values() for r in d["rows"] if r["updater"] == "law"]
    add("5", "own programs against none", np.array([np.mean(r["x"]["none"]) - np.mean(r["x"]["own"]) for r in G_]), [r["family"] for r in G_])
    _, g, e = C.surprises()
    add("6", "own invention against none, all kinds", e("without.same") - e("idea.same"), g)
    area = lambda n: C.experience(n)[0][:, :, 1:].mean(2)
    h = C.experience("after_raw_base")[1]
    l = lambda n: np.log(np.maximum(C.costs(n)[0], 0.5))
    add("7", "practised against unpractised, log experiments to the goal", l("after_raw_base") - l("grown_base"), h)
    add("7", "practised against unpractised, error over 1-16 experiments", area("after_raw_base") - area("grown_base"), h)
    return "\n".join(["# How much rests on single kinds of mechanisms", "",
                      "Computed after the confirmation and therefore without influence on any verdict. The verdicts use the mean over all kinds, as registered. A mean that shrinks a lot without its best kind describes that kind more than the average one.", "",
                      "| conclusion | comparison | mean, all kinds | median kind | better on | kind with the largest gain | mean without it |", "|---|---|---|---|---|---|---|", *rows, ""])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    global OUT
    if "--rehearsal" in argv:
        C.PRE, OUT = "R.C", os.path.join(R.ROOT, "rehearsal")
        os.makedirs(OUT, exist_ok=True)
        ledger = os.path.join(R.ROOT, "COMPUTE_LEDGER.jsonl")
        if not os.path.exists(os.path.join(OUT, "COMPUTE_LEDGER.jsonl")):
            os.symlink(ledger, os.path.join(OUT, "COMPUTE_LEDGER.jsonl"))
    put = lambda n, t: open(os.path.join(OUT, n), "w").write(t)
    t, res = conclusions()
    put("CONCLUSIONS.md", t), put("AUTONOMOUS.md", autonomous()), put("COSTS.md", costs()), put("TRACES.md", traces())
    try:
        put("SINGLE_KINDS.md", dependence())
    except LookupError as e:
        print("missing SINGLE_KINDS.md", str(e)[:100])
    R.write_json(os.path.join(OUT, "MANIFEST.json"), manifest())
    for f in FIG:
        try:
            f()
            print("ok     ", f.__name__)
        except LookupError as e:
            print("missing", f.__name__, str(e)[:100])
    put("DELIVERABLES.md", deliverables())                                                   # last: it looks at the files made above
    print({k: v["status"] for k, v in res.items()})


if __name__ == "__main__":
    main()
