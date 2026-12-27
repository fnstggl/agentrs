"""Writes TRANSFER_RESULTS.md and RSI_RESULTS.md from saved records. A registered family appears only when all of its units exist (no interim look); until then the development
record is shown and called that. Verdicts come from ``evidence.status`` and from nowhere else."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "src")))
from swm2.investigation import evidence as V  # noqa: E402

OUT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "swm3", "investigation"))


def family(name, seeds, develop):
    """-> (records, are they the registered ones?)"""
    p = lambda s: os.path.join(V.RUNS, f"{name}_{s}.json")
    if all(os.path.exists(p(s)) for s in seeds):
        return [json.load(open(p(s))) for s in seeds], True
    return [json.load(open(p(s))) for s in develop if os.path.exists(p(s))], False


def ci(x, digits=2):
    x = np.asarray(x, float)
    if len(x) < 2:
        return f"{x.mean():.{digits}f}"
    from scipy import stats
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():.{digits}f} [{x.mean() - h:.{digits}f}, {x.mean() + h:.{digits}f}]"


def origin(X, ok, what):
    return f"*{len(X)} registered {what}, mean and 95% interval over them.*" if ok else f"*Development only ({len(X)} {what}); the registered runs are not complete. No claim rests on these numbers.*"


def verdicts(S, start):
    t = ["| Claim | Result | Difference |", "|---|---|---|"]
    for k, v in S.items():
        if k.startswith(start):
            r = v.get("numbers") or {}
            if not v["result"]:
                t.append(f"| {k.split(': ', 1)[1]} | NOT TESTED | registered runs not complete |")
                continue
            t.append(f"| {k.split(': ', 1)[1]} | {v['result']} | " + (f"{r['mean']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]" if "mean" in r else (v.get("why") or "")[:120]) + " |")
    return t + [""]


def transfer(S):
    X, ok = family("crossing_run", V.MOVE_SEEDS, (0,))
    t = ["# Transfer between domains (workstream 8)", "", "Written by `experiments/swm3/handoff/results.py`. Design, arms and expectations: `PREREG_TRANSFER.md`.", "", "## Verdicts", "", *verdicts(S, "transfer: "),
         "## A judge of computations, practised in one domain, used on held-out real tables", "", origin(X, ok, "training seeds"), "", "Mean log loss against doing nothing; lower is better.", "", "| Arm | 32 rows | 64 rows | 128 rows | mean |", "|---|---|---|---|---|"]
    if X:
        for a in X[-1]["exam"]:
            if all(a in x["exam"] for x in X):
                m = np.array([[np.mean(x["exam"][a][str(n)]["gain"]) for n in (32, 64, 128)] for x in X])
                t.append(f"| {a} | " + " | ".join(ci(m[:, k], 3) for k in range(3)) + f" | {ci(m.mean(1), 3)} |")
    X, ok = family("procedures", V.LADDER_SEEDS, (0,))
    t += ["", "## A search procedure edited in ladder worlds, used on targets it never practised on", "", origin(X, ok, "lineages"), "", *([exams(X, ("flat", "physics", "tables"))] if X else [])]
    return t


def exams(X, cells):
    t = ["| Procedure | " + " | ".join(cells) + " |", "|---" * (len(cells) + 1) + "|"]
    for a in X[-1]["exam"]:
        if all(a in x["exam"] for x in X):
            t.append(f"| {a} | " + " | ".join(ci([np.mean(x["exam"][a][c]["gain"]) for x in X]) for c in cells) + " |")
    return "\n".join(t)


def improvers(S):
    t = ["# Recursive improvement (workstream 9)", "", "Written by `experiments/swm3/handoff/results.py`. Recursion on the training of neural networks is the work of the A40 worker and reported there.", "",
         "**What changes from generation to generation here:** the memory an improver searches with (ladder), and eight settings of its search (self-editing). The search, the kind of edits and the way outcomes are learned from are written by Claude.", ""]
    X, ok = family("climbing", V.LADDER_SEEDS, (1,))
    t += ["## Improvers whose discoveries are the tools of the next generation", "", *verdicts(S, "improvers: "), origin(X, ok, "ladder worlds"), ""]
    if X:
        t += ["Mechanisms found of 4 in each stage, same tasks, at least equal computation:", "", "| Lineage | stage 1 | stage 2 | stage 3 | stage 4 |", "|---|---|---|---|---|"]
        for k in X[-1]["lineages"]:
            t.append(f"| {k} | " + " | ".join(ci([x["lineages"][k]["stages"][g]["found"] for x in X], 1) for g in range(4)) + " |")
        t += ["", "Every generation given the same stage of a level (found of 4):", "", "| Improver | level 2 | level 3 | level 4 |", "|---|---|---|---|"]
        for g in range(4):
            t.append(f"| I{g} | " + " | ".join(ci([x["producers"][f"I{g} on level {h}"]["found"] for x in X], 1) for h in (2, 3, 4)) + " |")
        cells = [c for c in ("level 1", "level 2", "level 3", "level 4", "new 3", "new 4") if all(c in x["exam"]["recursive"] for x in X)]
        t += ["", "Learners that solve new tasks from 48 rows with what an improver hands over (mean log loss, lower is better):", "", "| Memory from | " + " | ".join(cells) + " |", "|---" * (len(cells) + 1) + "|"]
        for a in X[-1]["exam"]:
            if all(a in x["exam"] for x in X):
                t.append(f"| {a} | " + " | ".join(ci([np.mean(x["exam"][a][c]["gain"]) for x in X]) if all(c in x["exam"][a] for x in X) else "" for c in cells) + " |")
    X, ok = family("procedures", V.LADDER_SEEDS, (0,))
    t += ["", "## Improvers that edit their own search", "", *verdicts(S, "self-editing: "), origin(X, ok, "lineages"), ""]
    if X:
        t += [exams(X, ("worlds", "few", "flat", "physics", "tables")), "", *steps(X), "Who made the memory and who uses it (one more world):", "", "| | mean log loss |", "|---|---|", *[f"| {k} | {ci([np.mean(x['swap'][k]) for x in X])} |" for k in X[-1]["swap"]], "", *price(X)]
    X, ok = family("doubting", V.LADDER_SEEDS, (0, 1))
    t += ["## When an inherited memory does not apply", "", *verdicts(S, "beliefs: "), origin(X, ok, "worlds"), ""]
    return t


def steps(X):
    """Net gain over three generations can come from one of them (R000010/F30): every step on its own, on new worlds. Descriptive, from the registered records; it is not a verdict."""
    chain = ["I0", "recursive 1", "recursive 2", "recursive 3"]
    if any(c not in x["exam"] for x in X for c in chain):
        return []
    v = np.array([[np.mean([np.mean(x["exam"][c][w]["gain"]) for w in ("worlds", "few")]) for c in chain] for x in X])
    d = v[:, :-1] - v[:, 1:]
    t = ["Every generation on its own (loss of the generation before minus its own, new worlds, mean of 48 and 24 rows):", "", "| Step | gain | lineages with a gain above 0.05 |", "|---|---|---|",
         *[f"| {a} to {b} | {ci(d[:, k])} | {int((d[:, k] > 0.05).sum())} of {len(X)} |" for k, (a, b) in enumerate(zip(chain, chain[1:]))], ""]
    if len(X) > 1:
        from scipy import stats
        low = [d[:, k].mean() - stats.t.ppf(0.975, len(X) - 1) * d[:, k].std(ddof=1) / len(X) ** 0.5 for k in range(3)]
        t += ["Improvement is " + ("**repeated**: every step has an interval above zero." if min(low) > 0 else "**not shown to be repeated**: at least one step has an interval that reaches zero. The registered claim is about the net gain only."), ""]
    return t


def price(X):
    """Tasks after which four earlier lives have paid for themselves against the first procedure: computation of the lives over what is saved cannot be given in one number, because quality differs; so both are shown."""
    look = lambda x, k: sum(s.get("candidates", 0) if not isinstance(s.get("candidates"), list) else sum(s["candidates"]) for s in x["lineages"][k])
    early = lambda x: sum(s.get("candidates", 0) if not isinstance(s.get("candidates"), list) else sum(s["candidates"]) for L in x["earlier"] for s in L)
    try:
        t = ["Computation (candidates looked at while improving):", "", "| Lineage | own three generations | earlier lives |", "|---|---|---|"]
        for k in X[-1]["lineages"]:
            t.append(f"| {k} | {np.mean([look(x, k) for x in X]):,.0f} | " + (f"{np.mean([early(x) for x in X]):,.0f}" if k in ("carried", "misled", "heir") else "0") + " |")
        return [*t, ""]
    except (KeyError, TypeError):
        return []


def main():
    S = V.status()
    for f, g in (("TRANSFER_RESULTS.md", transfer), ("RSI_RESULTS.md", improvers)):
        open(os.path.join(OUT, f), "w").write("\n".join(g(S)).rstrip() + "\n")
        print("written", f)


if __name__ == "__main__":
    main()
