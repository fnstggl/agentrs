"""The 18 scientific verdicts, recomputed from raw records. Rules and margins are part of the freeze (``CLAIMS``); no verdict is stored anywhere and read back.

Every rule returns: status, best (the main measurement in words and numbers), measured (all numbers the rule used). Intervals are two-sided 95 % from a hierarchical bootstrap: kinds of worlds (or
problems, targets), worlds inside them and independent trainings are all resampled. SUPPORTED needs the interval above the margin; UNSUPPORTED needs it below; everything between is INCONCLUSIVE.
"""
from __future__ import annotations

import re

import numpy as np

from . import views as V

PRE = "C"                                                                                    # "R.C" for the rehearsal on development worlds
JUDGES = {}
SYSTEM, FIXED = "kernel", ("hand", "frozen", "gp_raw")                                       # the learner under test (chosen on development worlds, before the freeze) and what it has to beat
CLAIMS = {
    "1": {"question": "Does the system learn genuinely unfamiliar laws?", "experiments": ["C1"], "margin": 0.5, "share": 2 / 3, "goal": -2.0,
          "rule": "after 12 experiments the error with its own evidence is lower than with the evidence of another world by more than the margin (log units), and at least two thirds of the 24 unfamiliar kinds reach 12.5 % unexplained variance or less; unsupported if the first fails or fewer than one third get there"},
    "2": {"question": "Does it extract more useful knowledge from identical observations?", "experiments": ["C1"], "margin": 0.1, "rule": "mean error over 1-12 experiments lower than the best strong baseline without learned representation (hand-written terms with trained weighing, random features with trained weighing, Gaussian process) by more than 0.1 log units, on the same histories"},
    "3": {"question": "Does it independently choose more informative experiments?", "experiments": ["C2"], "margin": 0.05, "rule": "on unfamiliar physical worlds the learned chooser ends better than the best fixed rule (chosen among random, information, filling, focus by their own results, which favours them) by more than 0.05"},
    "4": {"question": "Does it recognize experiments with delayed value?", "experiments": ["C2"], "margin": 0.1, "rule": "on fresh tasks with prerequisites, also with more instruments than ever practised, better than the best one-step chooser that knows the truth and better than the same network trained on immediate gains, each by more than 0.1"},
    "5": {"question": "Does it construct computational representations that were absent from its initial architecture?", "experiments": ["C3"], "margin": 0.05, "rule": "programs invented from the world's own evidence lower the error on later experiments by more than 0.05 with the same updater, and by more than programs invented from shuffled evidence"},
    "6": {"question": "Can a discovery from one experiment transfer to another world?", "experiments": ["C3"], "margin": 0.05, "rule": "kinds with a missing primitive: with the invention from world A the error in world B is lower by more than 0.05, and lower than with a random program and with an invention from another kind"},
    "7": {"question": "Does previous experience improve acquisition efficiency after controlling for prior knowledge?", "experiments": ["C4"], "margin": 0.1, "rule": "all learners predict the same before the first experiment; the practised learner needs at least 10 % fewer experiments (log ratio of cost to 12.5 % unexplained variance) than the unpractised one and than the one with a generous hand-written library"},
    "8": {"question": "Does that advantage persist as previous experience increases?", "experiments": ["C4"], "margin": 0.02, "rule": "error over 1-16 experiments still falls by more than 0.02 between the last two amounts of experience for the network and for the library"},
    "9": {"question": "Does it generalize to structurally unfamiliar mathematical families?", "experiments": ["C1", "C4"], "margin": 0.1, "share": 0.8, "rule": "the practised learner beats the same learner before any practice by more than 0.1 on average over 24 unfamiliar kinds, and on at least 80 % of the kinds"},
    "10": {"question": "Does it transfer between independent environments?", "experiments": ["C5"], "margin": 0.05, "rule": "start from physics practice against fresh start with the same real-training experience, at 20 and at 360 problems, both above 0.05; and above a start from the same numbers in shuffled order"},
    "11": {"question": "Does simulated learning improve real AI research?", "experiments": ["C6"], "margin": 0.05, "rule": "cost until the goal in real training (log ratio): learner with physics practice cheaper than the same learner without, by more than 5 %"},
    "12": {"question": "Can the system discover a training algorithm that reduces actual neural training cost?", "experiments": ["C6"], "margin": 0.05, "rule": "update rule built by the improver, chosen on practice problems, cheaper than the best of tuned gradient descent, momentum and AdamW, the last two also with a cosine schedule (chosen on the same practice problems), by more than 5 % in multiplications"},
    "13": {"question": "Can the system autonomously improve its own learner?", "experiments": ["C7"], "margin": 0.02, "rule": "learning rules written by the improver after its practice (without a person's help) for the learner that already has the learned law lower its error on unfamiliar mechanisms by more than 0.02"},
    "14": {"question": "Can it autonomously improve its own improvement procedure?", "experiments": ["C7"], "margin": 0.02, "rule": "two lines of improvers start from programs that learn what changes are worth but do not use it; on damaged versions of three kinds of learners never met before the third generation that also works on its own programs is better than the third generation with fixed programs and the same number of evaluations by more than 0.02, in each of the three lineages. Reported next to it and not decisive: the same comparison from the best beginning a person wrote"},
    "15": {"question": "Do gains continue across successive generations?", "experiments": ["C7"], "margin": 0.0, "rule": "on the same problems each generation of the self-edited line (from the beginning that does not use its expectations) better than the one before (first against the beginning, second against first, third against second), every interval above zero"},
    "16": {"question": "Does the system outperform conventional training after all computational costs are included?", "experiments": ["C6"], "margin": 0.05, "rule": "multiplications until the goal including the learner's own thinking, its practice and its tuning shared over the confirmation problems, against tuned AdamW with its tuning shared the same way"},
    "17": {"question": "What evidence supports or contradicts the possibility of eventual orders-of-magnitude efficiency gains?", "experiments": ["C4", "C6"], "margin": 2.302585, "rule": "supported only if a tenfold saving is measured somewhere (interval above log 10); unsupported if the largest measured saving is below tenfold and gains flatten with experience; otherwise inconclusive"},
    "18": {"question": "What is currently the most important obstacle to developing a substantially more efficient general learning algorithm?", "experiments": ["C1", "C2", "C3"], "margin": 0.0, "rule": "replace one part at a time by a privileged one (missing primitive given; best choice of experiment; three times the evidence; three times the training) and rank the gains; supported if the largest gain's interval lies above the mean of the second"},
}


def judge(name, spec):
    f = JUDGES.get(spec.get("judge", name))
    if f is None:
        return {"status": "NOT TESTED", "why": "no rule for this claim"}
    return f(spec)


def rule(name):
    return lambda f: JUDGES.setdefault(name, f)


def verdict(ci, margin, adequate=True):
    """ci = [mean, low, high] of a gain. Supported: the whole interval above ``margin``; unsupported: the interval below it; otherwise, or if training was still improving, inconclusive."""
    m, lo, hi = ci
    if lo > margin:
        return "SUPPORTED"
    if not adequate:
        return "INCONCLUSIVE"
    return "UNSUPPORTED" if hi < margin or hi <= 0 else "INCONCLUSIVE"


def worst(*v):
    """All parts are needed: one refuted part refutes, one open part leaves open."""
    return "UNSUPPORTED" if "UNSUPPORTED" in v else "INCONCLUSIVE" if "INCONCLUSIVE" in v else "SUPPORTED"


def boot(X, by, n=4000, seed=0):
    """X [trainings, units] of paired gains, units in clusters ``by``. Mean of cluster means, 95 % interval; trainings, clusters and units inside clusters resampled."""
    X, r = np.atleast_2d(np.asarray(X, float)), np.random.default_rng(seed)
    by = np.asarray(by)
    k = [np.where(by == g)[0] for g in np.unique(by)]
    M = np.stack([X[:, i].mean(1) for i in k], 1)                                            # [trainings, clusters]
    A = X.mean(0)
    se = np.array([A[i].std(ddof=1) / np.sqrt(len(i)) if len(i) > 1 else 0.0 for i in k])
    out = np.zeros(n)
    for q in range(n):
        t, c = r.integers(0, len(X), len(X)), r.integers(0, len(k), len(k))
        out[q] = (M[t].mean(0)[c] + se[c] * r.normal(0, 1, len(k))).mean()
    return [round(float(v), 4) for v in (M.mean(), np.quantile(out, 0.025), np.quantile(out, 0.975))]


def fmt(ci):
    return f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]"


def rec(name):
    from . import rec as R
    if not R.done(PRE + name):
        raise LookupError(PRE + name)
    return R.result(PRE + name)


def many(pat):
    """{rest of the name: result}; the pattern's groups are the key."""
    D = {}
    for j, r in V.have(re.escape(PRE) + pat).items():
        g = re.fullmatch(re.escape(PRE) + pat, j).groups()
        D[g if len(g) != 1 else g[0]] = r
    if not D:
        raise LookupError(PRE + pat)
    return D


# ---- 1, 2, 9: the same histories -----------------------------------------------------------------------------------------------------------------------------------------------------------
def histories(kind, ev="own"):
    """[trainings, worlds, runs], kinds of the worlds, numbers of runs."""
    r = rec(f"1.{kind}.{ev}")["arms"]
    T = sorted(k for k in r if k != "nothing moves")
    x = np.stack([np.concatenate([np.array(r[t][s]["x"]) for s in r[t]]) for t in T])
    f = sum((list(r[T[0]][s]["fam"]) for s in r[T[0]]), [])
    return x, np.array(f), list(next(iter(r[T[0]].values()))["ks"])


@rule("1")
def _1(c):
    a, f, ks = histories(SYSTEM)
    b, _, _ = histories(SYSTEM, "other")
    g = boot((b - a)[:, :, -1], f)
    kinds = {k: float(a[:, f == k, -1].mean()) for k in np.unique(f)}
    ok = np.mean([v <= c["goal"] for v in kinds.values()])
    s = verdict(g, c["margin"])
    if s == "SUPPORTED":
        s = "SUPPORTED" if ok >= c["share"] else "UNSUPPORTED" if ok < 1 / 3 else "INCONCLUSIVE"
    return {"status": s, "best": f"own against foreign evidence {fmt(g)}; {ok:.0%} of {len(kinds)} unfamiliar kinds at 12.5 % unexplained variance or less after {ks[-1]} experiments", "measured": {"gain from own evidence": g, "share of kinds": ok, "by kind": kinds}}


@rule("2")
def _2(c):
    a, f, ks = histories(SYSTEM)
    m = {k: histories(k)[0] for k in FIXED}
    best = min(m, key=lambda k: m[k].mean())
    g = {k: boot((v - a).mean(2), f) for k, v in m.items()}
    g |= {f"{best} at {k} experiments": boot((m[best] - a)[:, :, i], f) for i, k in enumerate(ks) if k in (1, 4, 12)}
    old = {}
    try:
        old = corrected()
    except LookupError:
        pass
    return {"status": verdict(g[best], c["margin"]), "best": f"against the best strong baseline ({best}), same evidence: {fmt(g[best])} log units", "measured": {**g, "corrected against old first-cycle learner": old}}


def corrected():
    D = many(r"1\.old\.(\w+)\.s(\d)")
    out = {}
    for w in next(iter(D.values()))["sets"]:
        f = next(iter(D.values()))["sets"][w]["family"]
        for a in ("credit", "runs", "full"):
            S = [s for q, s in D if q == a and ("old", s) in D]
            d = np.stack([V.lg(D["old", s]["sets"][w]["curve"]) - V.lg(D[a, s]["sets"][w]["curve"]) for s in S])
            out[f"{a} {w.split('c_')[-1]}"] = {n: boot(d[:, :, i].mean(2), f) for n, i in (("1", slice(1, 2)), ("2-4", slice(2, 5)), ("6-10", slice(6, 11)), ("16-32", slice(16, 33)))}
    return out


@rule("9")
def _9(c):
    a, f, _ = histories(SYSTEM)
    b = histories("gp_raw" if SYSTEM == "kernel" else "frozen")[0]
    d = (b - a).mean(2)
    g, kinds = boot(d, f), {k: round(float(d[:, f == k].mean()), 3) for k in np.unique(f)}
    share = float(np.mean([v > 0 for v in kinds.values()]))
    s = verdict(g, c["margin"])
    if s == "SUPPORTED" and share < c["share"]:
        s = "INCONCLUSIVE"
    w = min(kinds, key=kinds.get)
    return {"status": s, "best": f"the learner with practice against the same learner without {fmt(g)}; better on {share:.0%} of {len(kinds)} kinds, worst {w} {kinds[w]:+.2f}", "measured": {"gain": g, "by kind": kinds}}


# ---- 3, 4: choosing experiments --------------------------------------------------------------------------------------------------------------------------------------------------------------
def ends(rows, by):
    n = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    E = {k: np.array([r[k]["end"] for r in rows]) for k in n}
    return E, np.array([r[by] for r in rows])


def lines(E, name):
    return np.stack([v for k, v in sorted(E.items()) if re.fullmatch(re.escape(name) + r"\.s\d", k)])


@rule("3")
def _3(c):
    E, f = ends([r for d in many(r"2\.physical\.(\d+)").values() for r in d["rows"]], "cluster")
    fixed = {k: float(np.mean(E[k])) for k in ("random", "info", "fill", "focus")}
    best = max(fixed, key=fixed.get)
    A = lines(E, "Q:E2.w.boot1")
    g = {k: boot(A - E[k], f) for k in fixed} | {"same network, immediate gain only": boot(A - lines(E, "Q:E2.w.one"), f)}
    return {"status": verdict(g[best], c["margin"]), "best": f"learned chooser against the best fixed rule ({best}): {fmt(g[best])}; against random {fmt(g['random'])}", "measured": g}


@rule("4")
def _4(c):
    out, S = {}, []
    for k in ("puzzle2", "puzzle3", "puzzle3g5"):
        R_ = rec(f"2.{k}")["rows"]
        E, t = ends(R_, "task")
        A = lines(E, "Q:E2.p.boot1")
        out[k] = {"against the best one-step choice": boot(A - E["plan1"], t), "against the same network, immediate gain only": boot(A - lines(E, "Q:E2.p.one"), t), "against the written solution": boot(A - E["script"], t),
                  "first experiment prepares": float(np.mean([r[q]["acts"][0] in ("scan", "warm") for r in R_ for q in r if q.startswith("Q:E2.p.boot1")]))}
        S += [verdict(v, c["margin"]) for v in list(out[k].values())[:2]]
    g = out["puzzle3g5"]["against the best one-step choice"]
    return {"status": worst(*S), "best": f"three-step chains with more instruments than practised: {fmt(g)} against the best one-step choice that knows the truth; prepares first in {out['puzzle3g5']['first experiment prepares']:.0%}", "measured": out}


# ---- 5, 6: inventing -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@rule("5")
def _5(c):
    rows = [r for d in many(r"3\.growth\.(\w+)").values() for r in d["rows"] if r["updater"] == "law"]
    f = np.array([r["family"] for r in rows])
    e = {g: np.array([np.mean(r["x"][g]) for r in rows]) for g in ("none", "own", "unrelated", "shuffled", "noise")}
    g = {k: boot(e["none"] - e[k], f) for k in e if k != "none"} | {"own against shuffled": boot(e["shuffled"] - e["own"], f)}
    made = {k: float(np.mean([r["made"].get(k) is not None for r in rows])) for k in ("own", "unrelated", "shuffled", "noise")}
    return {"status": worst(verdict(g["own"], c["margin"]), verdict(g["own against shuffled"], 0.0)), "best": f"programs invented from own evidence: {fmt(g['own'])} over {len(np.unique(f))} kinds, something adopted in {made['own']:.0%} of worlds (shuffled evidence {made['shuffled']:.0%})", "measured": {**g, "adopted": made}}


def surprises(kinds=None):
    R_ = [r for r in many(r"3\.(?!growth)(\w+)\.(\d+)").values() if not kinds or r["family"] in kinds]
    return R_, np.array([r["family"] for r in R_]), lambda a: np.array([np.mean(r["x"][a]) for r in R_])


@rule("6")
def _6(c):
    from . import labs as L
    new = L.families("surprise_confirm") if PRE == "C" else L.families("surprise")
    R_, f, e = surprises(new)
    g = {k: boot(e(b) - e("idea.same"), f) for k, b in (("against no program", "without.same"), ("against a random program", "random.same"), ("against an invention from another kind", "wrong.same"))}
    g["written by a person"] = boot(e("without.same") - e("oracle.same"), f)
    g["in a world of another kind"] = boot(e("without.other") - e("idea.other"), f)
    A, fa, ea = surprises()
    g["all unfamiliar kinds"] = boot(ea("without.same") - ea("idea.same"), fa)
    n = float(np.mean([bool(r["ideas"]) for r in R_]))
    G_ = {k: many(rf"3{x}\.(\w+)\.(\d+)") for k, x in (("programs before capacity", "g"), ("capacity before programs", "h"))}
    S_ = sorted(set.intersection(*[set(v) for v in G_.values()]))
    fs, z = np.array([q[0] for q in S_]), {k: {a: np.array([np.mean(v[q]["x"][a]) for q in S_]) for a in ("without.same", "idea.same")} for k, v in G_.items()}
    for k, v in z.items():
        g[f"network that grows, {k}"] = boot(v["without.same"] - v["idea.same"], fs)
    a, b = z.values()
    g["network that grows: error with the invention, programs first against capacity first"] = boot(b["idea.same"] - a["idea.same"], fs)
    return {"status": worst(verdict(g["against no program"], c["margin"]), verdict(g["against a random program"], 0.0), verdict(g["against an invention from another kind"], 0.0)),
            "best": f"kinds with a missing primitive: {fmt(g['against no program'])} in the next world ({n:.0%} of {len(R_)} pairs invented something; a person's program gives {fmt(g['written by a person'])})", "measured": g}


# ---- 7, 8, 17: experience ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def experience(arm):
    """[lives, worlds, numbers of runs 0..16]"""
    if arm in ("base", "rich", "after_raw_base", "after_raw_rich"):
        T = {"0": rec("4." + arm)}
    else:
        a, w = (arm.split(".") + [None])[:2]
        T = many(rf"4\.{a}\.s(\d)" + (rf"\.{w}" if w else ""))
    r0 = next(iter(T.values()))
    return np.stack([np.array([r["e"] for r in T[s]["rows"]]) for s in sorted(T)]), np.array([r["family"] for r in r0["rows"]]), r0["ks"]


def costs(arm, goal=-2.0):
    from . import sustain as Y
    e, f, ks = experience(arm)
    return np.array([[Y.cost(w, ks, goal) for w in s] for s in e]), f


ARMS7 = {"grown_base": "practised network", "after_lived": "practised network and practised programs", "believe": "practised network, programs and trust in explanations", "both.w240": "first network and practised programs", "net.w600": "first network",
         "library.w240": "practised programs only", "counts.w960": "counts of fixed programs only", "episodes.w960": "remembered worlds only"}


@rule("7")
def _7(c):
    """The strongest learner with and without practice; everything else about it is the same. The other arms are reported, they decide nothing."""
    l = lambda a: np.log(np.maximum(costs(a)[0], 0.5))
    f = costs("after_raw_base")[1]
    e0 = [experience(a)[0][:, :, 0] for a in ("after_raw_base", "after_raw_rich", "base", "rich", *ARMS7)]
    same = max(float(np.abs(e0[0].mean(0) - x.mean(0)).max()) for x in e0)
    out = {}
    for a, t in ARMS7.items():
        raw, rich = ("after_raw_base", "after_raw_rich") if a in ("grown_base", "after_lived", "believe") else ("base", "rich")
        out[t] = {"against the same learner without practice": boot(l(raw) - l(a), f), "against it with a generous library written by a person": boot(l(rich) - l(a), f)}
    area = lambda a: experience(a)[0][:, :, 1:].mean(2)
    out["error over 1-16 experiments"] = {"practised network against none": boot(area("after_raw_base") - area("grown_base"), f), "practised programs added": boot(area("grown_base") - area("after_lived"), f),
                                          "learned trust in explanations added": boot(area("after_lived") - area("believe"), f)}
    g = out[ARMS7["grown_base"]]
    n = {a: float(costs(a)[0].mean()) for a in ("after_raw_base", "after_raw_rich", *ARMS7, "base", "rich")}
    s = worst(*[verdict(v, c["margin"]) for v in g.values()]) if same < 1e-6 else "INCONCLUSIVE"
    return {"status": s, "best": f"experiments to 12.5 % unexplained: {n['after_raw_base']:.1f} without practice, {n['after_raw_rich']:.1f} with a hand-written library, {n['grown_base']:.1f} with practice; log ratio {fmt(g['against the same learner without practice'])}",
            "measured": {**out, "experiments": n, "largest difference before the first experiment": same}}


@rule("8")
def _8(c):
    out, f = {}, experience("base")[1]
    area = lambda a: experience(a)[0][:, :, 1:].mean(2)
    for k, W in (("net", (40, 120, 280, 600)), ("library", (15, 60, 240)), ("both", (15, 60, 240))):
        out[k] = {f"{a} to {b} worlds": boot(area(f"{k}.w{a}") - area(f"{k}.w{b}"), f) for a, b in zip(W, W[1:])}
    last = {k: list(v.values())[-1] for k, v in out.items()}
    return {"status": worst(verdict(last["net"], c["margin"]), verdict(last["library"], c["margin"])), "best": f"last step of experience: network 280 to 600 worlds {fmt(last['net'])}, library 60 to 240 worlds {fmt(last['library'])}", "measured": out}


@rule("17")
def _17(c):
    l = lambda a, g=-2.0: np.log(np.maximum(costs(a, g)[0], 0.5))
    f = costs("base")[1]
    g = {f"experience, goal {q}": boot(l("after_raw_base", q) - l("grown_base", q), f) for q in (-1.0, -2.0, -3.0)}
    M, by, _ = money()
    g |= {f"real training, {k}": boot(M["best conventional"] - v, by) for k, v in M.items() if k.startswith("learner")}
    top = max(g, key=lambda k: g[k][0])
    roof = np.minimum(M["oracle momentum"], M["oracle adamw"])
    g["ceiling: always the best schedule of the menu at once, against the best conventional list"] = boot(M["best conventional"] - roof, by)
    flat = verdict(list(_8(CLAIMS["8"])["measured"]["net"].values())[-1], CLAIMS["8"]["margin"]) != "SUPPORTED"
    s = "SUPPORTED" if g[top][1] > c["margin"] else "UNSUPPORTED" if g[top][2] < c["margin"] and flat else "INCONCLUSIVE"
    return {"status": s, "best": f"largest measured saving: factor {np.exp(g[top][0]):.2f} [{np.exp(g[top][1]):.2f}, {np.exp(g[top][2]):.2f}] ({top}); gains with more experience {'flatten' if flat else 'continue'}", "measured": g}


# ---- 10 --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def mlnets(arm):
    T = many(rf"5\.{arm}\.s(\d)")
    z = [next(iter(T[s].values())) for s in sorted(T)]
    return np.stack([np.array(q["x"]) for q in z]), np.array(z[0]["fam"])


@rule("10")
def _10(c):
    out = {}
    for n in (20, 360):
        b, f = mlnets(f"none{n}")
        for a in ("all", "updater", "features", "shuffled"):
            out[f"{a}, {n} real problems"] = boot((b - mlnets(f"{a}{n}")[0]).mean(2), f)
        out[f"all against shuffled, {n}"] = boot((mlnets(f"shuffled{n}")[0] - mlnets(f"all{n}")[0]).mean(2), f)
    m = mlnets("matched")[0]
    out["all against equally long practice on real problems only"] = boot((m - mlnets("all360")[0]).mean(2), f)
    out["mixed against equally long practice on real problems only"] = boot((m - mlnets("mixed")[0]).mean(2), f)
    s = worst(*[verdict(out[f"all, {n} real problems"], c["margin"]) for n in (20, 360)], *[verdict(out[f"all against shuffled, {n}"], 0.0) for n in (20, 360)])
    return {"status": s, "best": f"physics start against fresh start: {fmt(out['all, 20 real problems'])} with 20 real problems, {fmt(out['all, 360 real problems'])} with 360", "measured": out}


# ---- 11, 12, 16: real training -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def money():
    """Log cost until the goal, in full runs, for every method on the same problems and starts; the learner takes the cheaper kind of training only if it knows it beforehand, so both kinds are averaged."""
    B = rec("6.base")["rows"]
    key = [(r["problem"], r["start"]) for r in B]
    by = np.array([r["family"] for r in B])
    l = lambda x: np.log(np.maximum(np.asarray(x, float), 1 / 36))
    M = {k: l([r[k][0] for r in B]) for k, v in B[0].items() if isinstance(v, list)}
    for (t, arm), rows in _group(many(r"6\.learner\.(\w+)\.(\w+)\.(\d+)")).items():
        D = {(r["problem"], r["start"]): r for r in rows}
        for kd in ("momentum", "adamw"):
            M[f"learner {t} {arm} {kd}"] = l([D[k][f"none {kd}"][0] for k in key])
    conv = {k: M[k] for k in ("tuned sgd", "tuned momentum", "tuned adamw", "best list momentum", "best list adamw")}
    M["best conventional"] = conv[min(conv, key=lambda k: conv[k].mean())]
    return M, by, B


def _group(D):
    out = {}
    for (t, a, _), d in D.items():
        out.setdefault((t, a), []).extend(d["rows"])
    return out


@rule("11")
def _11(c):
    M, f, _ = money()
    out = {}
    for arm in ("plain", "list2"):
        for a, b in (("physics", "fresh"), ("both", "fresh"), ("mixed", "fresh")):
            out[f"{a} against {b}, {arm}"] = boot(np.mean([M[f"learner {b} {arm} {k}"] - M[f"learner {a} {arm} {k}"] for k in ("momentum", "adamw")], 0), f)
    g = out["both against fresh, plain"]
    return {"status": verdict(g, c["margin"]), "best": f"learner prepared by physics and real training against real training only: log cost ratio {fmt(g)}; physics only {fmt(out['physics against fresh, plain'])}", "measured": out}


@rule("12")
def _12(c):
    z = rec("6.league")
    R_, pr = z["rows"], z["practice"]
    f = np.array([r["family"] for r in R_])
    from .rules import PLAIN
    known = [k for k in PLAIN if k in pr]
    best = min(known, key=lambda k: pr[k])
    l = lambda k: np.log([r[k] for r in R_])
    g = {f"{k} against {b}": boot(l(b) - l(k), f) for k in ("found (improver)", "found (improver, nothing learned)", "found (random search)") if k in R_[0] for b in known}
    m = g[f"found (improver) against {best}"]
    return {"status": verdict(m, c["margin"]), "best": f"rule {z['chosen on practice'].get('found (improver)')} against tuned {best}: log cost ratio {fmt(m)} over {len(np.unique(f))} data/architecture pairs", "measured": {**g, "chosen": z["chosen on practice"]}}


def thinking(runs):
    """Multiplications the learner spends on choosing one run: 96 schedules, five beliefs, 36 steps, every pair of 4 channels and 6 nodes through the feature network; against one real run of 108 steps."""
    net = 9 * 48 + 48 * 48 + 48 * 8 + 8
    return 96 * 5 * 36 * 4 * 6 * net * runs


@rule("16")
def _16(c):
    M, f, B = money()
    from . import transfer as X
    info = {}
    import os

    from .rec import art
    pre = "R.cf" if PRE != "C" else "cf"
    for q in range(8):
        if os.path.exists(art(f"e7_{pre}{q}.pkl")):
            for p in X.load_problems([f"{pre}{q}"]):
                info[p["index"]] = p
    run = np.array([info[r["problem"]]["runs"][r["start"]]["adamw"]["cost"] * X.TL for r in B])     # multiplications of one full real run
    tries = {(r["problem"], r["start"]): r["none adamw"][1] for rows in [v for k, v in _group(many(r"6\.learner\.(\w+)\.(\w+)\.(\d+)")).items() if k == ("both", "list2")] for r in rows}
    think = np.array([thinking(max(tries[r["problem"], r["start"]] - 2, 0)) for r in B], float)
    n, prep = len(B), float(preparation())
    tune = rec("6.base")["tuning runs"]["tuned adamw"] * float(run.mean())
    a = np.exp(M["learner both list2 adamw"]) * run
    b = np.exp(M["tuned adamw"]) * run
    out = {"experiments alone": boot(np.log(b) - np.log(a), f), "with its thinking": boot(np.log(b) - np.log(a + think), f), "with thinking, practice and tuning": boot(np.log(b + tune / n) - np.log(a + think + (prep + 2 * tune) / n), f)}
    k = out["with thinking, practice and tuning"]
    return {"status": verdict(k, c["margin"]), "best": f"all costs shared over {n} trainings: log ratio {fmt(k)}; experiments alone {fmt(out['experiments alone'])}", "measured": {**out, "one real run (multiplications)": float(np.median(run)), "one choice (multiplications)": float(thinking(1)), "practice (multiplications)": prep, "tuning (multiplications)": tune}}


def preparation():
    """Multiplications of the practice behind the learner "both": physics training (1500 steps) and real-curve training (600 steps); per step 12 worlds, two passes over up to 12 runs and 3 questions, factor 3 for the backward pass."""
    net = 9 * 48 + 48 * 48 + 48 * 8 + 8
    pairs_ = 4 * 6
    per = 12 * 3 * (2 * 6 * 24 + 2 * 3 * 36) * pairs_ * net
    return per * (1500 + 600)


# ---- 13-15 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@rule("13")
def _13(c):
    out = {}
    for (a, t, q), r in many(r"7\.learner\.(\w+)\.(\w+)\.(\d+)").items():
        e = {k: np.array([np.mean(x["e"][1:]) for x in v]) for k, v in r["arms"].items()}
        f = np.array([x["family"] for x in r["arms"]["start"]])
        out.setdefault((a, t), []).extend([e["start"] - v for k, v in e.items() if k != "start"])
    g = {f"{t}, {a}": boot(np.stack(v), f) for (a, t), v in out.items()}
    each = {f"{t}, {a}": [round(float(x.mean()), 3) for x in v] for (a, t), v in out.items()}
    T = tried()
    healthy = tried("healthy")
    m = g["hybrid, taught"]
    return {"status": verdict(m, c["margin"]), "best": f"rules written for the learner that has the learned law: {fmt(m)} on unfamiliar mechanisms (untrained improver {fmt(g['hybrid, improver'])}, random programs {fmt(g['hybrid, uniform'])}); for the learner without it {fmt(g['programs, taught'])}; three other new learners as a person left them {fmt(healthy['prac1'])}",
            "measured": {**g, "every search": each, "new learners, healthy": healthy, "new learners, damaged": T}}


def raw_trials(kind="damaged"):
    """{(arm, lineage or None, learner, problem): gain}; the untrained improver is the same in every lineage, but every lineage has its own problems."""
    out = {}
    for (t, s), d in many(rf"7\.{kind}\.([a-z_]+)\.s(\d)").items():
        for r in d["rows"]:
            for a, v in r["arms"].items():
                out[a, s, t, r["problem"]] = v["gain"]
    return out


def tried(kind="damaged"):
    D, out = raw_trials(kind), {}
    for a in sorted({k[0] for k in D}):
        k = [q for q in D if q[0] == a]
        out[a] = boot([[D[q] for q in k]], [f"{q[2]}" for q in k])
    return out


def against(a, b, kind="damaged"):
    """Paired by learner, problem and lineage. Returns the interval over learner-lineage cells and the mean of every lineage."""
    D = raw_trials(kind)
    X = {(s, t): np.array([v - D[b, s, t, q] for (x, s_, t_, q), v in D.items() if x == a and (s_, t_) == (s, t)]) for _, s, t, _ in {(0, k[1], k[2], 0) for k in D}}
    S, T = sorted({k[0] for k in X}), sorted({k[1] for k in X})
    L_ = {s: round(float(np.mean([X[s, t].mean() for t in T])), 4) for s in S}
    r, out = np.random.default_rng(0), []
    for _ in range(4000):                                                                    # lineages, learners and problems resampled
        out.append(np.mean([r.choice(X[s, t], len(X[s, t])).mean() for s in r.choice(S, len(S)) for t in r.choice(T, len(T))]))
    return [round(float(v), 4) for v in (np.mean([v.mean() for v in X.values()]), np.quantile(out, 0.025), np.quantile(out, 0.975))], L_


@rule("14")
def _14(c):
    m, L_ = against("raw_self3", "raw_prac3")
    pairs_ = {"from the best beginning of a person: third against fixed structure": ("self3", "prac3"), "third against the best fixed structure of a person": ("raw_self3", "prac3"), "third against the untrained beginning": ("raw_self3", "I0"),
              "ordinary learning, best fixed structure, against the untrained beginning": ("prac3", "I0"), "ordinary learning with exchanged results against the untrained beginning (control)": ("mixed_up", "I0"), "real against exchanged results": ("prac1", "mixed_up")}
    more = {k: against(*v)[0] for k, v in pairs_.items()}
    healthy = {k: against(*v, "healthy")[0] for k, v in {"third against fixed structure": ("raw_self3", "raw_prac3"), **pairs_}.items()}
    s = verdict(m, c["margin"])
    if s == "SUPPORTED" and min(L_.values()) <= 0:
        s = "INCONCLUSIVE"
    return {"status": s, "best": f"from a beginning that ignores its own expectations: third self-edited improver against equally practised fixed structure {fmt(m)}, lineages {L_}; from the best beginning a person wrote {fmt(more['from the best beginning of a person: third against fixed structure'])}. "
            f"Ordinary learning with fixed structure against the untrained beginning: {fmt(more['ordinary learning, best fixed structure, against the untrained beginning'])}", "measured": {"main": m, "lineages": L_, **more, "learners as a person left them": healthy}}


@rule("15")
def _15(c):
    out = {f"{a} against {b}": against(a, b) for a, b in (("raw_self1", "I0"), ("raw_self2", "raw_self1"), ("raw_self3", "raw_self2"))}
    also = {f"{a} against {b}": against(a, b) for a, b in (("self1", "I0"), ("self2", "self1"), ("self3", "self2"), ("prac1", "I0"), ("prac3", "prac1"), ("raw_prac1", "I0"), ("raw_prac3", "raw_prac1"))}
    return {"status": worst(*[verdict(v[0], c["margin"]) for v in out.values()]), "best": "; ".join(f"{k} {fmt(v[0])}" for k, v in out.items()), "measured": {**out, **also}}


# ---- 18 ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@rule("18")
def _18(c):
    from . import labs as L
    a, f, ks = histories("basis")
    out = {"three times the evidence (4 to 12 experiments)": boot((a[:, :, ks.index(4)] - a[:, :, ks.index(12)]), f)}
    b = histories("cont")[0]
    out["twice the training on the same worlds"] = boot((a - b).mean(2), f)
    R_, fs, e = surprises(L.families("surprise_confirm") if PRE == "C" else L.families("surprise"))
    out["the missing primitive written by a person"] = boot(e("without.same") - e("oracle.same"), fs)
    E, fp = ends([r for d in many(r"2\.physical\.(\d+)").values() for r in d["rows"]], "cluster")
    fixed = max(("random", "info", "fill", "focus"), key=lambda k: E[k].mean())
    out["the better of learned and fixed choice of experiments, against random"] = boot((lines(E, "Q:E2.w.boot1") if lines(E, "Q:E2.w.boot1").mean() > E[fixed].mean() else E[fixed][None]) - E["random"], fp)
    o = sorted(out, key=lambda k: -out[k][0])
    s = "SUPPORTED" if out[o[0]][1] > out[o[1]][0] else "INCONCLUSIVE"
    return {"status": s, "best": f"largest gain from replacing one part: {o[0]} {fmt(out[o[0]])}; next: {o[1]} {fmt(out[o[1]])}", "measured": out}
