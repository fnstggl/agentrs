"""Cost to reach a fixed quality, all computation counted: C_average(N) = C_meta / N + C_adaptation, and the number of tasks after which experience has paid for itself.
Reads saved records only and writes results/swm3/investigation/EFFICIENCY.md. Computation is counted in candidates looked at (the same closed-form step everywhere) and CPU seconds."""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "swm3", "investigation"))


def even(meta, own, other):
    """Tasks until meta / N + own <= other; None: never."""
    return None if own >= other else int(np.ceil(meta / (other - own)))


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return f"{x.mean():.2f}"
    from scipy import stats
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():.2f} [{x.mean() - h:.2f}, {x.mean() + h:.2f}]"


def memory(runs, seeds):
    rows, N = [], (1, 2, 4, 8, 16, 32, 64)
    for s in seeds:
        d = json.load(open(f"{runs}/remembering_{s}.json"))
        own, full = d["arms"]["learned ahead"]["nest2 48"], d["arms"]["direct ahead"]["nest2 48"]
        k = len(full["gain"])
        rows.append(dict(meta=d["experience"]["candidates"], own=own["per_problem"], full=full["per_problem"], q=np.mean(own["gain"][:k]), Q=np.mean(full["gain"]), cpu=(d["experience"]["cpu_s"], own["cpu_s"] / len(own["gain"]), full["cpu_s"] / k)))
    m = lambda k: np.array([r[k] for r in rows], float)
    t = ["## One mechanism inside another, 48 rows (memory experiment)", "", f"{len(rows)} worlds ({seeds[0]} to {seeds[-1]}). Quality: mean log independent loss relative to the start, lower is better.", "",
         "| | with self-made memory | exhaustive pair search without memory |", "|---|---|---|", f"| quality | {ci(m('q'))} | {ci(m('Q'))} |", f"| candidates per task | {m('own').mean():,.0f} | {m('full').mean():,.0f} |",
         f"| CPU seconds per task | {np.mean([r['cpu'][1] for r in rows]):.2f} | {np.mean([r['cpu'][2] for r in rows]):.2f} |", f"| experience before the first task: candidates | {m('meta').mean():,.0f} | 0 |", f"| CPU seconds | {np.mean([r['cpu'][0] for r in rows]):.1f} | 0 |", "",
         "| Tasks N | average candidates per task with memory, experience included | share of the search without memory |", "|---|---|---|"]
    for n in N:
        c = m("meta") / n + m("own")
        t.append(f"| {n} | {c.mean():,.0f} | {(c / m('full')).mean():.3f} |")
    e = [even(r["meta"], r["own"], r["full"]) for r in rows]
    t += ["", f"Break-even in candidates: after {min(e)} to {max(e)} tasks. In CPU seconds: after {ci([even(r['cpu'][0], r['cpu'][1], r['cpu'][2]) or np.nan for r in rows])} tasks.", ""]
    return t


def trainings(X, away, own="own", home=("teacher", "waves", "clusters", "logic")):
    """X: records of tryouts.py. Regret after 0 .. 16 trainings on the target, and the average number of trainings per target to be as good as 16 random tries, experience included."""
    M, none = ("0", "1", "2", "4", "8", "16"), "no experience: random"
    names = [own, "own small", "random", "frozen", "elimination", "everything", own + ", adapting", "exchanged", none, "no experience: usual list", "no experience: Gaussian process"]
    g = lambda a, K: np.array([np.mean([[np.mean(x["arms"][a][k][m]) for m in M] for k in K], 0) for x in X])
    t = ["## Trainings of real networks (investigations with experience)", "", f"{len(X)} youths. Regret: mean log loss of the named update rule above the best of 256, on fresh networks; mean of the unfamiliar kinds ({', '.join(away)}), in brackets familiar kinds.", "",
         "| investigator | trainings before the first target | " + " | ".join(f"after {m}" for m in M) + " |", "|---|---|" + "---|" * len(M)]
    for a in names:
        u, f = g(a, away).mean(0), g(a, home).mean(0)
        t.append(f"| {a} | {X[0]['trainings'].get(a, 0)} | " + " | ".join(f"{p:.3f} ({q:.3f})" for p, q in zip(u, f)) + " |")
    aim = g(none, away).mean(0)[-1]
    t += ["", f"**To be as good as 16 random tries** (regret {aim:.3f}):", "", "| investigator | trainings per target | per target with experience spread over 10 / 100 / 1000 targets | experience paid back after |", "|---|---|---|---|"]
    for a in names:
        k = next((int(m) for m, v in zip(M, g(a, away).mean(0)) if v <= aim), None)
        if k is None:
            t.append(f"| {a} | not reached with 16 | | |")
        else:
            c, n = X[0]["trainings"].get(a, 0), None
            n = even(c, k, 16) if c else 0
            t.append(f"| {a} | {k} | " + " / ".join(f"{c / N + k:.1f}" for N in (10, 100, 1000)) + f" | {'never' if n is None else f'{n} targets' if n else 'nothing to pay back'} |")
    return t + ["", "Trainings on new targets are not smaller or cheaper than those of the experience; both count one each. The outcomes shown to an investigator are single trainings; only the judgement uses three more.", ""]


def research(runs):
    """What the finding of the method cost, which no break-even above contains: every job ever finished here, rejected designs and controls included (R000010/F31)."""
    sec = [json.load(open(p)).get("seconds", 0) for p in glob.glob(f"{runs}/done_*.json")]
    return ["## Three different totals", "", "1. *Per task:* the search for one new problem, with memory or without. 2. *Experience of the learner:* everything it looked at before the first new task, its own dead ends included; the break-even above counts this. "
            f"3. *Research:* development, rejected designs, controls, rivals and examinations; {len(sec)} finished jobs, {sum(sec) / 3600:.1f} CPU hours at the time of writing (failed runs: `COST_ACCOUNTING.md`; the assistant's own time and tests are in neither). "
            "No break-even is claimed for the third.", ""]


def main(runs=os.path.join(OUT, "runs")):
    from swm2.investigation import evidence as V
    have = [q for q in V.MEM_SEEDS if os.path.exists(f"{runs}/remembering_{q}.json")]
    if len(have) < len(V.MEM_SEEDS):                                                         # no interim look at a registered family (it happened once: PREREG_MEMORY, amendment 4)
        print("registered worlds incomplete:", len(have), "of", len(V.MEM_SEEDS), "- development worlds instead")
        have = [q for q in (0, 1) if os.path.exists(f"{runs}/remembering_{q}.json") and "direct ahead" in json.load(open(f"{runs}/remembering_{q}.json"))["arms"]]
    t = ["# Efficiency", "", "Written by `experiments/swm3/handoff/efficiency.py` from saved records.", ""]
    if have:
        t += memory(runs, have)
    T = [f"{runs}/tryouts_{q}.json" for q in V.TRY_SEEDS]
    if all(os.path.exists(q) for q in T):
        t += trainings([json.load(open(q)) for q in T], tuple(V.TRY_AWAY))
    t += research(runs)
    open(os.path.join(OUT, "EFFICIENCY.md"), "w").write("\n".join(t) + "\n")
    print("\n".join(t))


if __name__ == "__main__":
    main(*sys.argv[1:])
