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
            many = next((q for q in r if q.startswith("over_") and "low" in r[q]), None)     # a claim that needs two kinds of units shows the first; both are in public/claims.json
            r = {**r, **r[many]} if many else r
            if not v["result"]:
                bad = v.get("execution") == "CONTAMINATED"
                t.append(f"| {k.split(': ', 1)[1]} | {'CONTAMINATED' if bad else 'NOT TESTED'} | {v.get('why', 'records refused') if bad else 'registered runs not complete'} |")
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
    t += by_table(X) if X else []
    t += ["", "## Expectations learned from functions that never return", "", *verdicts(S, "expectations: "), *expectations(False)]
    t += ["", "## Investigations of real network training, experience from made-up networks", "", *verdicts(S, "real training: "), *trainings()]
    X, ok = family("procedures", V.LADDER_SEEDS, (0,))
    t += ["", "## A search procedure edited in ladder worlds, used on targets it never practised on", "", origin(X, ok, "lineages"), "", *([exams(X, ("flat", "physics", "tables"))] if X else [])]
    return t


def by_table(X):
    """Does the result hang on one table? (independent review of 2026-12-27) Descriptive; the training seeds share the 16 held-out tables."""
    v = lambda x, a: np.concatenate([x["exam"][a][str(n)]["gain"] for n in (32, 64, 128)])
    tag = [np.concatenate([x["exam"]["none 0"][str(n)]["tables"] for n in (32, 64, 128)]) for x in X]
    names = sorted(set(np.concatenate(tag)))
    part = {k: np.mean([v(x, "tables 1500")[g == k].sum() / len(g) for x, g in zip(X, tag)]) for k in names}
    top = min(part, key=part.get)
    arms = ("tables 1500", "others 1500", "none 1500", "others 150", "misled 150", "none 150", "conventional", "scrambled", "privileged")
    t = ["", f"### Without the table that contributes most ({top}: {100 * np.mean([np.mean(g == top) for g in tag]):.0f}% of the problems, {part[top]:+.3f} of {np.mean([v(x, 'tables 1500').mean() for x in X]):+.3f})", "",
         "Zero = the linear reader alone, nothing added. Above zero: harm.", "", "| Arm | all tables | without it | tables on which adding computations helps |", "|---|---|---|---|"]
    for a in arms:
        ok = np.mean([[v(x, a)[g == k].mean() < 0 for k in names if (g == k).any()].count(True) for x, g in zip(X, tag)])
        t.append(f"| {a} | {ci([v(x, a).mean() for x in X], 3)} | {ci([v(x, a)[g != top].mean() for x, g in zip(X, tag)], 3)} | {ok:.1f} of {len(names)} |")
    d = lambda a, b, k: ci([v(x, a)[g != top if k else slice(None)].mean() - v(x, b)[g != top if k else slice(None)].mean() for x, g in zip(X, tag)], 3)
    t += ["", f"False lessons minus true lessons, both before 150 updates on tables: {d('misled 150', 'others 150', 0)}; without that table {d('misled 150', 'others 150', 1)}. No lessons minus false lessons: {d('none 150', 'misled 150', 0)}. "
          "**Most of the help comes with false lessons too, and what true ones add rests on one table.**"]
    t += ["", "No first practice minus practice elsewhere, both before 150 updates, by number of rows: " + "; ".join(f"{n}: " + ci([np.mean(x["exam"]["none 150"][str(n)]["gain"]) - np.mean(x["exam"]["others 150"][str(n)]["gain"]) for x in X], 3) for n in (32, 64, 128)) + "."]
    t += ["", "Practice elsewhere against practice on tables, by the amount of practice on tables that follows (above zero: tables were better):", "", "| then | all tables | without that table |", "|---|---|---|",
          *[f"| {n} updates | {d(f'others {n}', f'tables {n}', 0)} | {d(f'others {n}', f'tables {n}', 1)} |" for n in (0, 150, 1500)], "",
          "Update at which practice was stopped by kept-out states: " + "; ".join(f"{a} " + ", ".join(str(x["learning"][a]["taken_at"]) for x in X) for a in ("mixed", "others", "tables") if all(a in x["learning"] for x in X)) + "."]
    return t


def knowledge(X):
    """What do the outcomes of earlier lives add? Rank correlation between the promise of a random edit and what it brought (about 45 edits per lineage), pooled and inside one parent."""
    from scipy.stats import rankdata, spearmanr
    from swm2.investigation import procedure as P
    from swm2.investigation import sources as S
    R = {}
    for x in X:
        s = x["seed"]
        E, H = V.edits_seen(x, s), P.history(x["earlier"])
        A, B = (np.stack([P.where(e[k]) for e in E]) for k in (0, 1))
        y, own = np.array([e[2] for e in E]), np.array([hash((e[3], repr(sorted(e[0].items())))) for e in E])
        flat = [r for h in H for r in h]
        Z = np.stack([P.where(L[-1]["procedure"]) for L in x["earlier"]])
        far = lambda q: np.linalg.norm(q[:, None] - Z[None], axis=2).min(1)

        def both(f):
            a, b = rankdata(f).astype(float), rankdata(y).astype(float)
            for g in set(own):
                a[own == g] -= a[own == g].mean()
                b[own == g] -= b[own == g].mean()
            c = spearmanr(f, y)[0]
            return 0.0 if not np.isfinite(c) else float(c), float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-9))

        def model(rows):
            e = P.Experience(rows)
            q, (_, l, v, _, w) = e.fit()
            return both(e.cov((A, B), q, l, v) @ w)
        r = S.rng("foresight, secondary", s)
        R.setdefault("true outcomes of 72 earlier edits", []).append(model(flat))
        R.setdefault("outcomes exchanged inside every generation", []).append(np.mean([model([(a, b, h[j][2]) for h in H for (a, b, _), j in zip(h, r.permutation(len(h)))]) for _ in range(10)], 0))
        R.setdefault("outcomes exchanged among all 72", []).append(np.mean([model([(a, b, flat[j][2]) for (a, b, _), j in zip(flat, r.permutation(len(flat)))]) for _ in range(10)], 0))
        R.setdefault("no outcomes: closer to the nearest end point of an earlier life", []).append(both(far(B) - far(A)))
        R.setdefault("no knowledge: number of settings changed", []).append(both((np.abs(A - B) > 1e-9).sum(1)))
    return ["What the experience knows about edits it never saw (rank correlation with what they brought):", "", "| Prediction from | pooled | among edits of one parent |", "|---|---|---|",
            *[f"| {k} | {ci([a for a, _ in v])} | {ci([b for _, b in v])} |" for k, v in R.items()], ""]


def fairness(S):
    """Raw differences and the computation of the rival, for claims that need equal computation (amendment 1 of PREREG_PROCEDURE.md)."""
    t = ["Differences before the rule about equal computation, and the rival's share of candidates looked at:", "", "| Claim | raw difference | rival's share, mean (lowest) | reason |", "|---|---|---|---|"]
    for k, v in S.items():
        r = v.get("numbers") or {}
        if k.startswith("self-editing: ") and "computation_of_rival" in r:
            q = r["computation_of_rival"]
            t.append(f"| {k.split(': ', 1)[1]} | {r['raw']['mean']:+.3f} [{r['raw']['low']:+.3f}, {r['raw']['high']:+.3f}] | {np.mean(q):.2f} ({min(q):.2f}) | {r.get('why', '')} |")
    return [*t, ""] if len(t) > 4 else []


def room(X):
    """Improvement can end because nothing is left to improve; learning a target better is more than doing less harm."""
    cap = lambda x, a: np.mean([np.minimum(x["exam"][a][c]["gain"], 0).mean() if c == "tables" else np.mean(x["exam"][a][c]["gain"]) for c in V.AWAY])
    same = lambda a, b: sum(x["exam"][a]["worlds"]["gain"] == x["exam"][b]["worlds"]["gain"] for x in X)
    return [f"Unfamiliar targets, I0 minus carried 3 with harm on tables counted as zero: {ci([cap(x, 'I0') - cap(x, 'carried 3') for x in X])}. "
            f"Same score on every problem of new worlds as recursive 3 (nothing left to tell them apart): learned 3 in {same('recursive 3', 'learned 3')}, heir 3 in {same('recursive 3', 'heir 3') if all('heir 3' in x['exam'] for x in X) else 0} of {len(X)} lineages.", ""]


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
        t += [exams(X, ("worlds", "few", "flat", "physics", "tables")), "", *steps(X), *fairness(S), *knowledge(X), *room(X), "Who made the memory and who uses it (one more world):", "", "| | mean log loss |", "|---|---|", *[f"| {k} | {ci([np.mean(x['swap'][k]) for x in X])} |" for k in X[-1]["swap"]], "", *price(X)]
    X, ok = family("outcomes", V.OWN_SEEDS, (0,))
    t += ["## The same improver, 24 fresh lineages without earlier lives: does it learn from its own edits?", "", *verdicts(S, "own edits: "), origin(X, ok, "lineages"), "", *own(X), *(switch(X) if ok else [])]
    t += ["## A learner that reads its own experience again", "", "The learner made from 512 tasks of 16 rows reads the same tasks again and makes the next learner; `half` has 256 of them (domain verdicts: TRANSFER_RESULTS.md).", "", *verdicts({k: v for k, v in S.items() if k.split(": ")[-1] in REREAD}, "expectations: "), *expectations(True)]
    t += ["## Research on real training, generation by generation", "", *verdicts(S, "research generations: "), *generations()]
    X, ok = family("doubting", V.LADDER_SEEDS, (0, 1))
    t += ["## When an inherited memory does not apply", "", *verdicts(S, "beliefs: "), origin(X, ok, "worlds"), ""]
    return t


def expectations(thin):
    """Every domain by itself (descriptive): an average of four domains can hide one with the opposite sign (V41)."""
    try:
        D = {d: V._expectations(V.RUNS, V.GUESS_SEEDS, (d,), thin) for d in V.GUESS_DOMAINS}
    except V.Missing:
        return ["*Registered runs not complete.*", ""]
    m = lambda f: " | ".join(ci([f(x) for x in X]) for X in D.values()) + " | " + ci(np.mean([[f(x) for x in X] for X in D.values()], 0))
    pairs = [("generation 1", "generation 2"), ("generation 2", "generation 3"), ("generation 3", "generation 4"), ("generation 4", "generation 5"), ("longer", "generation 2"), ("stranger", "generation 2"), ("generation 1", "half")] if thin else \
            [("given", "learned 128"), ("chosen", "learned 128"), ("alone", "learned 128"), ("chosen", "both"), ("given", "broad"), ("alone", "broad"), ("other", "learned 128"), ("exchanged", "learned 128")]
    head = ["| " + " | ".join(["", *D, "mean"]) + " |", "|" + "---|" * (len(D) + 2)]
    return ["Mean log loss on new tasks, 12 seeds, lower is better:", "", *head, *[f"| {a} | {m(lambda x: x[a])} |" for a in next(iter(D.values()))[0]], "",
            "Differences in every domain (positive: the second is better); verdicts above rest on the mean only:", "", *head, *[f"| {a} minus {b} | {m(lambda x: x[a] - x[b])} |" for a, b in pairs], ""]


def trainings():
    """Every kind of target by itself, over youths and over targets (descriptive, V39)"""
    try:
        D, kind = V.tried(V.RUNS, V.TRY_SEEDS)
    except V.Missing:
        return ["*Registered runs not complete.*", ""]
    head = ["| | " + " | ".join(V.TRY_AWAY) + " |", "|" + "---|" * (len(V.TRY_AWAY) + 1)]
    t = ["Regret (mean log loss of the named update rule above the best of 256; mean after 1, 2, 4 and 8 experiments), 12 youths, lower is better:", "", *head]
    t += [f"| {a} | " + " | ".join(f"{v[:, kind == k].mean():.3f}" for k in V.TRY_AWAY) + " |" for a, v in D.items()]
    t += ["", "Difference to `own`, interval over youths / over targets:", "", *head]
    return [*t, *[f"| {a} | " + " | ".join(f"{ci((D[a] - D['own'])[:, kind == k].mean(1), 3)} / {ci((D[a] - D['own'])[:, kind == k].mean(0), 3).split(' ', 1)[1]}" for k in V.TRY_AWAY) + " |" for a in D if a != "own"], ""]


REREAD = ("a better learner learns more from the same experience", "and once more", "a second reading is worth more than twice the experience", "the reader must know the domain")


def generations():
    try:
        D, kind = V.heirs(V.RUNS)
    except V.Missing:
        return ["*Registered runs not complete.*", ""]
    m = lambda v, g: np.mean([v[:, g, kind == k].mean(1) for k in V.TRY_AWAY], 0)
    return ["Regret of a fresh learner that learned from 576 trainings chosen by each of them, 12 youths, lower is better:", "", "| Chooser | generation 1 | generation 2 | generation 3 |", "|---|---|---|---|",
            *[f"| {a} | " + " | ".join(ci(m(v, g), 3) for g in range(3)) + " |" for a, v in D.items()], ""]


def switch(X):
    """The ancestor with nothing but the one repaired default (procedures.switch), a control thought of after the fact"""
    try:
        Y = [json.load(open(os.path.join(V.RUNS, f"switch_{x['seed']}.json"))) for x in X]
    except FileNotFoundError:
        return []
    v = lambda e: np.mean([np.mean(e[w]["gain"]) for w in ("worlds", "few")])
    c = lambda e: np.mean([e[w]["candidates"] for w in ("worlds", "few")]) / 1e6
    y = np.array([v(q["exam"]) for q in Y])
    t = ["**Control after the fact** (the switch was found by reading the lineages): the ancestor with `support` 1 and nothing else changed.", "", "| Improver | loss | minus the ancestor with the switch | million candidates |", "|---|---|---|---|",
         f"| ancestor with the switch | {ci(y)} | | {np.mean([c(q['exam']) for q in Y]):.1f} |"]
    return [*t, *[f"| {a} | {ci([v(x['exam'][a]) for x in X])} | {ci([v(x['exam'][a]) for x in X] - y)} | {np.mean([c(x['exam'][a]) for x in X]):.1f} |" for a in X[-1]["exam"]], ""]


def own(X):
    """Descriptive: every arm, and how far its result is the one switch ``support`` 2 to 1 (PREREG_EDITS.md, note after the freeze)."""
    v = lambda x, a: np.mean([np.mean(x["exam"][a][w]["gain"]) for w in ("worlds", "few")])
    has = lambda x, a: a != "I0" and x["exam"][a]["procedure"].get("support") == 1
    t = ["Mean log loss on new worlds (48 and 24 rows), lower is better; the switch is `support` 1: store a discovery after one task instead of two.", "", "| Improver | loss | lineages with the switch | with it | without it |", "|---|---|---|---|---|"]
    for a in X[-1]["exam"]:
        w, o = [v(x, a) for x in X if has(x, a)], [v(x, a) for x in X if not has(x, a)]
        t.append(f"| {a} | {ci([v(x, a) for x in X])} | {len(w)} of {len(X)} | {ci(w) if w else ''} | {ci(o) if o else ''} |")
    for a, b, k in (("recursive 3", "learned 3", "blind edits minus learning from outcomes"), ("fooled 3", "learned 3", "exchanged outcomes minus true ones"), ("frozen 3", "recursive 3", "edits of the ancestor minus accumulated edits")):
        d = [v(x, a) - v(x, b) for x in X if has(x, a) and has(x, b)]
        t += ["", f"Among lineages in which both have the switch, {k}: {ci(d)} ({len(d)} lineages)."] if len(d) > 1 else []
    return [*t, ""]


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
