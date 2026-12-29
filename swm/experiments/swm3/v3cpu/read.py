"""The only reader of results under the contract v3 on the CPU branch: read.py NAME -> results/swm3/v3cpu/RESULT_{name}.json

Checks the owner's contract (with its tests), then every record: receipt of a checked launcher, digest of the plan, digest of the rows. The main contrasts come from the owner's v3/score.py, unchanged
and as a program of its own; uncertainty over sources and writers, further arms and the statements are added here."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]

from swm2.v3cpu import pins                                                                  # noqa: E402
from launch import path                                                                      # noqa: E402

ARMS = ("active8", "active32", "replay32", "noedit32", "restart32", "fixed32", "baseline8", "baseline32")


class Refused(RuntimeError):
    pass


def records(name):
    raw = open(path("plans", name + ".json"), "rb").read()
    plan, digest, rows = json.loads(raw), hashlib.sha256(raw).hexdigest(), {}
    seen = set()
    for job in plan["jobs"]:
        f = path("runs", name, job + ".head.json")
        if not os.path.exists(f):
            raise Refused(f"{name}: {job} is missing")
        h, body = json.load(open(f)), open(path("runs", name, job + ".jsonl"), "rb").read()
        if not pins.valid(h.get("receipt")):
            raise Refused(f"{name}: {job} was not started by a launcher that checked the contract")
        if h["plan"] != digest or h["rows_sha256"] != hashlib.sha256(body).hexdigest():
            raise Refused(f"{name}: {job} belongs to another plan or was changed")
        seen.add(h["receipt"]["code"])
        rows[job] = [json.loads(l) for l in body.splitlines()]
    if len(seen) != 1:
        raise Refused(f"{name}: jobs of different code {sorted(seen)}")
    return plan, rows, seen.pop()


def owner_score(plan, units, rows):
    """v3/score.py as a separate program"""
    with tempfile.TemporaryDirectory() as d:
        p = {k: plan[k] for k in ("run", "mode", "budget", "cost_unit", "margin")} | {"units": units}
        keep = ("run", "family", "task", "seed", "query", "arm", "start", "loss", "cost", "distinct")
        open(os.path.join(d, "P"), "w").write(json.dumps(p))
        open(os.path.join(d, "R"), "w").write("".join(json.dumps({k: r[k] for k in keep}) + "\n" for r in rows))
        q = subprocess.run(["python3", "-I", "-B", os.path.join(pins.ROOT, "v3", "score.py"), os.path.join(d, "P"), os.path.join(d, "R")], capture_output=True, text=True)
        if q.returncode:
            raise Refused(q.stderr.strip())
        return json.loads(q.stdout)


def interval(d, family, rounds=4000):
    """d [writers, problems], source of every problem -> mean (sources equal, as in v3/score.py) and 95% interval when sources and writers are both drawn anew"""
    F = sorted(set(family))
    ix = np.array([F.index(f) for f in family])
    m = np.stack([d[:, ix == j].mean(1) for j in range(len(F))], 1)                           # [writers, sources]
    r = np.random.default_rng(0)
    b = [m[np.ix_(r.integers(0, len(m), len(m)), r.integers(0, len(F), len(F)))].mean() for _ in range(rounds)]
    return [round(float(m.mean()), 4), round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def strict(d, family):
    """The same mean with an interval that takes few sources seriously: sources and trainings as crossed random effects, Student's t with Satterthwaite's degrees of freedom (asked for by the results verifier of V54: with 6 or
    7 sources the bootstrap above is too narrow). Never narrower than sources alone would make it"""
    from scipy import stats
    F = sorted(set(family))
    ix = np.array([F.index(f) for f in family])
    m = np.stack([d[:, ix == j].mean(1) for j in range(len(F))], 1)
    w, s = m.shape
    a, b, g = m.mean(1), m.mean(0), m.mean()
    ms = w * ((b - g) ** 2).sum() / (s - 1)
    if w > 1:
        mw, mr = s * ((a - g) ** 2).sum() / (w - 1), ((m - a[:, None] - b[None] + g) ** 2).sum() / ((w - 1) * (s - 1))
        v = ms + mw - mr
        df = v * v / max(ms ** 2 / (s - 1) + mw ** 2 / (w - 1) + mr ** 2 / ((w - 1) * (s - 1)), 1e-30) if v > ms else s - 1
        v = max(v, ms)
    else:
        v, df = ms, s - 1
    h = float(stats.t.ppf(.975, max(df, 1)) * np.sqrt(v / (w * s)))
    return [round(float(g), 4), round(float(g) - h, 4), round(float(g) + h, 4)]


def nested(d, world, training):
    """d [cultures]: cultures of a world averaged first; worlds within trainings, trainings drawn from many -> mean, 95% interval (READING_RULES_LIVES_CULTURES.md, 2)"""
    from scipy import stats
    w = sorted(set(world))
    m = np.array([d[[i for i, x in enumerate(world) if x == j]].mean() for j in w])
    t = np.array([next(training[i] for i, x in enumerate(world) if x == j) for j in w])
    T = [m[t == k] for k in sorted(set(t))]
    each, g = np.array([x.mean() for x in T]), m.mean()
    lower, k = sum(((x - x.mean()) ** 2).sum() for x in T), len(m) - len(T)
    upper = sum(len(x) * (x.mean() - g) ** 2 for x in T)
    a, b = (upper / (len(T) - 1) if len(T) > 1 else 0.0), (lower / k if k else 0.0)
    v, df = (a, len(T) - 1) if a > b else ((upper + lower) / (len(m) - 1), len(m) - 1)       # trainings differ no more than worlds do: all worlds alike
    h = float(stats.t.ppf(.975, df) * np.sqrt(v / len(m)))
    return [round(float(g), 4), round(float(g) - h, 4), round(float(g) + h, 4)]


def part(q, m=0.0, behind=False):
    """Verdict of one part of a prediction, rule 1 of READING_RULES_LIVES_CULTURES.md"""
    if behind:
        return "SUPPORTED" if q[1] > -m else "UNSUPPORTED" if q[2] < -m else "INCONCLUSIVE"
    return "SUPPORTED" if q[0] >= m and q[1] > 0 else "UNSUPPORTED" if q[2] < m or q[2] <= 0 else "INCONCLUSIVE"


def whole(parts):
    v = [p["verdict"] for p in parts.values()]
    return {"verdict": "SUPPORTED" if all(x == "SUPPORTED" for x in v) else "UNSUPPORTED" if "UNSUPPORTED" in v else "INCONCLUSIVE", "parts": parts}


def claims(L, fam):
    """What ``PREREG_RELATE_CONFIRM.md`` asks of relate-confirm, each with both intervals"""
    g = lambda v, a: L[v, a]
    lead = lambda v, n, b: g("", f"{b}{n}") - g(v, f"active{n}")
    d = {f"lead of {v} at {n} over {t}": lead(v, n, b) for v in ("learned", "descent", "none") for n in (32, 128) for t, b in (("the mixture", "baseline"), ("the fixed network", "fixed"), ("mixture with fitted scales", "scaled and mixture")) if ("", f"{b}{n}") in L}
    d |= {f"extra progress of {v} 8 to 32 over {t}": (g(v, "active8") - g(v, "active32")) - (g("", f"{b}8") - g("", f"{b}32")) for v in ("learned", "descent") for t, b in (("the mixture", "baseline"), ("the fixed network", "fixed"), ("mixture with fitted scales", "scaled and mixture")) if ("", f"{b}8") in L}
    d |= {f"{a} over {b}, {arm}": g(b, arm) - g(a, arm) for a, b in (("descent", "none"), ("learned", "none"), ("learned", "descent"), ("learned", "blind")) for arm in ("active32", "active128", "restart32 long", "restart128")}
    d |= {f"harm by a donor's messages, {v}": g(v, "late donor") - g(v, "late own") for v in ("learned", "descent")}
    return {k: {"bootstrap": interval(x, fam), "t": strict(x, fam)} for k, x in d.items()}


def registered(out):
    """R1 to R6 of PREREG_RELATE_CONFIRM.md with its amendment, by rule; written 2026-12-28 22:26 UTC with the campaign almost done and none of its scores read. A bound has to hold in both intervals. Where the text leaves the
    rival open (R2, "its lead"), it has to hold against both rivals"""
    M = [k for k in out if k.endswith("mech")]
    T = next(k for k in out if k not in M)
    q = lambda k, c: out[k]["claims"][c]
    two = lambda x, yes, no: "SUPPORTED" if yes(x["bootstrap"]) and yes(x["t"]) else "UNSUPPORTED" if no(x["bootstrap"]) and no(x["t"]) else "INCONCLUSIVE"
    above, below = (lambda x: x[1] > 0, lambda x: x[2] <= 0), (lambda x: x[2] < 0, lambda x: x[1] >= 0)
    say = lambda c, k, rule: {"verdict": two(q(k, c), *rule), **q(k, c)}
    every = lambda parts: whole(parts)
    rivals = ("the mixture", "mixture with fitted scales")
    hard = {k: min(rivals, key=lambda t: q(k, f"lead of learned at 32 over {t}")["t"][0]) for k in out}      # the stronger rival is the one with the smaller lead
    o = {"R1 lead at 32 rows over the stronger rival": every({f"{k}, {hard[k]}": say(f"lead of learned at 32 over {hard[k]}", k, above) for k in out}),
         "R2 the lead grows from 8 to 32 rows in mech": every({t: say(f"extra progress of learned 8 to 32 over {t}", "mech", above) for t in rivals}),
         "R3 the lead shrinks on tables (positive learning, declining relative performance)": every({"the mixture": say("extra progress of learned 8 to 32 over the mixture", T, below)})}
    o["R2 the lead grows from 8 to 32 rows in mech"]["reported, newmech"] = {t: q("newmech", f"extra progress of learned 8 to 32 over {t}") for t in rivals}
    o["R3 the lead shrinks on tables (positive learning, declining relative performance)"]["reported"] = {t: q(T, f"extra progress of learned 8 to 32 over {t}") for t in ("the fixed network", "mixture with fitted scales")}
    c = "descent over none, active32"
    o["R4 revision by own failures is worth .01"] = every({k: say(c, k, (lambda x: x[0] >= .01 and x[1] > 0, lambda x: x[2] < .01)) for k in M}) | {"reported": {T: q(T, c)}}
    c = "learned over descent, active32"
    small = {k: q(k, c)["t"][2] < .015 for k in out}
    o["R5a the trained rule adds less than .015 to a carried state"] = {"verdict": "SUPPORTED" if sum(small.values()) >= 2 else "UNSUPPORTED" if sum(q(k, c)["t"][1] > .015 for k in out) >= 2 else "INCONCLUSIVE", "parts": {k: q(k, c) for k in out}}
    o["R5b from a fresh start the trained rule is ahead"] = every({f"{k}, {a}": say(f"learned over descent, {a}", k, above) for k in M for a in ("restart32 long", "restart128")})
    o["R6 a donor's messages after row 8 cost"] = every({k: say("harm by a donor's messages, learned", k, above) for k in out})
    return o


def verdict(q, margin=0.0):
    return "SUPPORTED" if q[1] > margin else "UNSUPPORTED" if q[2] < max(margin, 1e-9) else "INCONCLUSIVE"


def matrix(rows, units):
    """{(variant, arm): losses [writers, problems]}, costs; arms without a writer are repeated for every writer"""
    seeds, tasks = sorted({u["seed"] for u in units}), []
    for u in units:
        if u["task"] not in tasks:
            tasks.append(u["task"])
    L, C, more = {}, {}, {}
    for r in rows:
        k = (r["variant"], r["arm"])
        L.setdefault(k, np.full((len(seeds), len(tasks)), np.nan))
        C.setdefault(k, []).append(r["cost"])
        j = tasks.index(r["task"])
        L[k][seeds.index(r["seed"]) if "seed" in r else slice(None), j] = r["loss"]
        for q in ("best_child", "best_mixture", "look8", "look32"):
            if q in r:
                more.setdefault((*k, q), {})[r.get("seed"), r["task"]] = r[q]
    for k, v in L.items():
        if np.isnan(v).any():
            raise Refused(f"holes in {k}")
    fam = {u["task"]: u["family"] for u in units}
    return L, {k: float(np.mean(v)) for k, v in C.items()}, more, [fam[t] for t in tasks], seeds, tasks


def axes(plan, rows, receipt):
    """R000032/F78: every view is a panel of its own; what counts is how a view changes the distance between two learners on the same problems"""
    out = {}
    pooled = {}
    for kind, units in plan["units"].items():
        R = [r for j, x in rows.items() if j.split(".")[0] == kind for r in x]
        L, C, more, fam, seeds, tasks = matrix(R, units)
        turned = {r["task"]: r["turned"] for r in R}
        I = lambda x: interval(x, fam)
        o = out[kind] = {"problems": len(tasks), "sources": len(set(fam)), "turned inputs": round(float(np.mean([turned[t] for t in tasks])), 2), "problems with nothing to turn": sum(turned[t] < 2 for t in tasks),
                         "loss": {" ".join(k): round(float(v.mean()), 4) for k, v in L.items()}}
        lead = {(a, v): L[v, a] for v in plan["views"] for a in ("forest32", "baseline32", "fixed32", "logistic32", "process32", "restart32", "active32", "forest8", "restart8")}
        c = o["contrasts"] = {}
        for v in ("rotated", "permuted"):
            for a in ("forest32", "baseline32", "fixed32", "process32", "logistic32", "restart32", "active32"):
                c[f"{a} harmed by {v}"] = I(lead[a, v] - lead[a, "original"])
            for a in ("forest32", "baseline32", "process32"):
                for b in ("restart32", "active32"):
                    d = (lead[b, "original"] - lead[a, "original"]) - (lead[b, v] - lead[a, v])
                    c[f"lead of {a} over {b} taken by {v}"] = I(d)
                    pooled.setdefault(f"lead of {a} over {b} taken by {v}", []).append((d, [f"{kind} {f}" for f in fam]))
        for v in plan["views"]:
            c[f"fresh start over carried state, {v}"] = I(lead["active32", v] - lead["restart32", v])
            pooled.setdefault(f"fresh start over carried state, {v}", []).append((lead["active32", v] - lead["restart32", v], [f"{kind} {f}" for f in fam]))
    out["all kinds"] = {k: interval(np.concatenate([d for d, _ in v], 1), sum((f for _, f in v), [])) for k, v in pooled.items()}
    return out


def fork(plan, rows, receipt):
    out = {}
    for kind, units in plan["units"].items():
        R = [r for j, x in rows.items() if j.split(".")[0] == kind for r in x]
        if plan.get("borrow"):
            R += [dict(r, run=plan["run"]) for r in records(plan["borrow"])[1][f"{kind}.conventional"]]
        L, C, more, fam, seeds, tasks = matrix(R, units)
        o = out[kind] = {"problems": len(tasks), "sources": len(set(fam)), "writers": len(seeds), "loss": {" ".join(k).strip(): round(float(v.mean()), 4) for k, v in L.items()}, "cost": {" ".join(k).strip(): round(v) for k, v in C.items()}}
        per = {}
        for v in sorted({k[0] for k in L if k[0]}):
            have = {r["arm"] for r in R if r["variant"] == v}
            sel = [r for r in R if r["arm"] in ARMS and (r["variant"] in ("", v) or (r["variant"] == v.split()[0] and r["arm"] not in have))]
            full = [r for r in sel if "seed" in r] + [dict(r, seed=s) for r in sel if "seed" not in r for s in seeds]
            s = owner_score(plan, units, full)
            g = lambda a: L[v, a] if (v, a) in L else L["", a] if ("", a) in L else L[v.split()[0], a]
            I = lambda x: interval(x, fam)
            a8, a32, b8, b32 = g("active8"), g("active32"), g("baseline8"), g("baseline32")
            c = {"progress of the state 8 to 32": I(a8 - a32), "progress of the conventional learner": I(b8 - b32), "lead at 8": I(b8 - a8), "lead at 32": I(b32 - a32), "extra progress": I((a8 - a32) - (b8 - b32)),
                 "new rows over replay": I(g("replay32") - a32), "over a fresh start (carrying the state)": I(g("restart32") - a32), "over locked structure": I(g("noedit32") - a32), "over a refitted fixed network": I(g("fixed32") - a32)}
            if (v, "compute32") in L:
                c |= {"new rows over computation alone": I(L[v, "compute32"] - a32), "true over dealt labels": I(L[v, "noise32"] - a32), "replay over computation alone": I(L[v, "compute32"] - g("replay32"))}
            per[v] = {"score.py": s["contrasts_positive_is_better"], "with interval": c}
        o["variants"] = per
        if ("learned", "active32") in L:
            D = lambda a, b, n="active32": interval(L[a, n] - L[b, n], fam)
            o["steps"] = {f"learned revision over {b} at {n[6:]}": D(b, "learned", n) for b in ("descent", "none", "blind") if (b, "active32") in L for n in ("active8", "active32", "active64", "active128")}
            o["steps"] |= {f"cost of cutting: {c}": D(f"learned {c}", "learned") for c in plan["cuts"]}
            o["steps"] |= {f"progress lost by cutting: {c}": interval((L["learned", "active8"] - L["learned", "active32"]) - (L[f"learned {c}", "active8"] - L[f"learned {c}", "active32"]), fam) for c in plan["cuts"]}
            if ("learned", "late own") in L:                                                 # R000034/F80
                late = {f"{v}: harm by {a[5:]}": interval(L[v, a] - L[v, "late own"], fam) for v in ("learned", "descent") if (v, "late own") in L for a in ("late donor", "late swap", "late none")}
                rival = min(("descent", "none"), key=lambda b: interval(L[b, "active32"], fam)[0])
                gain, harm, blind = D(rival, "learned"), late["learned: harm by donor"], D("blind", "learned")
                o["late feedback"] = late | {"stronger rival": rival, "learned over it at 32": gain, "learned over the blind rival at 32": blind, "size of the exchange": round(float(np.mean([r["exchanged"] for r in R if r["arm"] == "late donor" and r["variant"] == "learned"])), 3),
                                             "acquisition": "SUPPORTED" if gain[0] >= 0.01 and gain[1] > 0 and harm[1] > 0 else "UNSUPPORTED" if gain[2] < 0.01 or harm[2] < 0 else "INCONCLUSIVE", "investigation": verdict(blind, 0.0)}
            pick = lambda v, x, q: np.array([[more[v, "active24", x][s, t][q] for t in tasks] for s in seeds]) if (v, "active24", x) in more else None
            o["privileged"] = {f"{v} {x[4:]}": {q: round(float(pick(v, x, q).mean()), 4) for q in ("mixture", "believed", "uniform", "best_child", "best_mixture", "mean_child")} for v in ("learned", "descent", "none") for x in ("look8", "look32") if pick(v, x, "mixture") is not None}
            for v in ("learned", "none"):
                o["privileged"][f"best mixture of the hypotheses over the conventional learner at 32, {v}"] = interval(L["", "baseline32"] - pick(v, "look32", "best_mixture"), fam)
            o["steps"]["mixture over the single most believed hypothesis at 32"] = interval(pick("learned", "look32", "believed") - pick("learned", "look32", "mixture"), fam)      # R000033/F79: averaging or form
            o["steps"]["single most believed hypothesis over the conventional learner at 32"] = interval(L["", "baseline32"] - pick("learned", "look32", "believed"), fam)
            o["steps"]["lead at 128"] = interval(L["", "baseline128"] - L["learned", "active128"], fam)
            if ("descent", "restart32 long") in L:
                o["claims"] = claims(L, fam)
        if ("exact", "active32") in L:
            D = lambda a, b: interval(L[a] - L[b], fam)
            o["steps"] = {"exact beliefs over fixed ones": D(("built", "active32"), ("exact", "active32")), "weights learning over beliefs alone": D(("beliefs", "active32"), ("exact", "active32")),
                          "keeping moments over dropping them": D(("moments", "active32"), ("exact", "active32")), "a rewritten child over none": D(("exact", "active32"), ("rewrite", "active32")),
                          "refitted coordinates, state moved along": D(("exact", "active32"), ("refit", "active32")), "refitted coordinates, fresh start": D(("", "restart32"), ("", "restart32 refit")),
                          "refitted coordinates, conventional": D(("", "baseline32"), ("", "baseline32 refit")), "longer study after a fresh start": D(("", "restart32"), ("", "restart32 long"))}
            pick = lambda v, a, q, f=lambda x: x: np.array([[f(more[v, a, q][s, t]) for t in tasks] for s in seeds])
            o["privileged"] = {}
            for v in ("built", "exact"):
                for w in ("look8", "look32"):
                    o["privileged"][f"{v} {w[4:]}"] = {x: round(float(pick(v, "active32" if (v, "active32", w) in more else "active24", w, lambda q: q[x]).mean()), 4) for x in ("mixture", "best_child", "best_mixture", "mean_child")}
            o["privileged"]["restart 32"] = {x: round(float(pick("", "restart32", x).mean()), 4) for x in ("best_child", "best_mixture")}
            o["privileged"]["best mixture of the children over the conventional learner at 32"] = interval(L["", "baseline32"] - pick("", "restart32", "best_mixture"), fam)
    if plan["run"] == "relate-confirm":
        out = {"registered": registered(out), **out}
    return out


SPANS = {"straight": {"first": (1, 2), "2 to 5": (2, 6), "6 to 11": (6, 12)}, "return": {"origin A": (1, 5), "first of B": (5, 6), "rest of B": (6, 9), "first of A again": (9, 10), "A again": (9, 12)}}


def lives(plan, rows, receipt):
    """Gains over the same learner without memory, problem by problem (counted from 0, so problem 1 is the first with a memory). Units: lives (worlds) or tables; writers are drawn anew as well"""
    out = {}
    for kind, units in plan["units"].items():
        R = [r for j, x in rows.items() if j.split(".")[0] == kind for r in x]
        fam, seeds, B, T = [u["source"] for u in units], plan["seeds"], len(units), plan["problems"]
        L = {}
        for r in R:
            if "loss" in r and "seed" in r:
                L.setdefault(r["arm"], np.full((len(seeds), B, T, len(plan["cuts"])), np.nan))[seeds.index(r["seed"]), r["life"]] = r["loss"]
        arms = [a for a in plan["arms"] if a != "told" or kind not in ("same", "other")]
        for a in arms:
            if a not in L or np.isnan(L[a]).any():
                raise Refused(f"holes in {kind} {a}")
        C, at = {}, None
        for r in R:
            if "seed" not in r:
                at = r["at"]
                C.setdefault(r["arm"], np.full((B, len(at)), np.nan))[r["life"]] = r["loss"]
        if len(C) != 5 or any(np.isnan(v).any() for v in C.values()):
            raise Refused(f"holes in the conventional learners of {kind}")
        spans = SPANS.get(kind, SPANS["straight"])
        I = lambda d: interval(d, fam)
        cut = {8: plan["cuts"].index(8), 32: plan["cuts"].index(32)}
        o = out[kind] = {"lives": B, "sources": len(set(fam)), "loss of none": np.round(L["none"].mean((0, 1)), 4).tolist(), "loss of memory": np.round(L["memory"].mean((0, 1)), 4).tolist(),
                         "conventional at 32 rows, problems " + " ".join(map(str, at)): {a: np.round(v.mean(0), 4).tolist() for a, v in C.items()}}
        o["gain over none"] = {f"{a}, {s}, {n} rows": I((L["none"] - L[a])[:, :, slice(*q), cut[n]].mean(2)) for a in arms if a != "none" for s, q in spans.items() for n in cut}
        last = spans["6 to 11"] if "6 to 11" in spans else spans["A again"]
        d = lambda a, b, n=32, q=last: I((L[b] - L[a])[:, :, slice(*q), cut[n]].mean(2))
        o["contrasts, last problems"] = {f"{a} over {b}, {n} rows": d(a, b, n) for a, b in (("memory", "shuffled"), ("memory", "misleading"), ("memory", "fixed"), ("memory", "untracked"), ("memory", "inputs"), ("memory", "directions"), ("memory", "programs"), ("memory", "unwritten"), ("programs", "inputs"), ("programs", "shuffled"), ("invented", "programs"), ("invented", "shuffled"), ("directions", "sir"),
                                                                                                    ("directions", "inputs"), ("told", "memory")) if a in arms for n in cut}
        g = (L["none"] - L["memory"])[..., cut[32]]
        o["growth of the gain from the first to the last problems, 32 rows"] = I(g[:, :, slice(*last)].mean(2) - g[:, :, 1])
        x = lambda a, b, n=32, q=last: strict((L[b] - L[a])[:, :, slice(*q), cut[n]].mean(2), fam)
        up = lambda a, b: strict((L[b] - L[a])[:, :, slice(*last), cut[32]].mean(2) - (L[b] - L[a])[:, :, 1, cut[32]], fam)
        o["judged by"] = {f"{a} over {b}": x(a, b) for a, b in (("memory", "none"), ("memory", "shuffled"), ("memory", "misleading"), ("memory", "fixed"), ("memory", "untracked"), ("memory", "inputs"), ("memory", "programs"), ("programs", "none"), ("programs", "inputs"), ("programs", "shuffled"), ("programs", "memory"),
                                                                              ("invented", "programs"), ("directions", "sir")) if a in arms and b in arms}
        o["judged by"] |= {f"{a} over {b}, growth": up(a, b) for a, b in (("memory", "none"), ("memory", "inputs"), ("memory", "fixed"), ("programs", "inputs"), ("programs", "shuffled"))}
        late = [i for i, t in enumerate(at) if last[0] <= t < last[1]]
        m = L["memory"][:, :, [at[i] for i in late], cut[32]].mean(2)
        o["against conventional learners at 32 rows, last problems"] = {f"memory over {a}": I(v[None, :, late].mean(2) - m) for a, v in C.items()}
        o["judged by"] |= {f"memory over {a}": strict(v[None, :, late].mean(2) - m, fam) for a, v in C.items()}
        o["against conventional learners at 32 rows, last problems"]["what they gain by memory of their own"] = {a: interval((C["conventional alone"] - v)[None][:, :, late].mean(2), fam) for a, v in C.items() if not a.endswith("alone")}
        Q = [r for r in R if r["arm"] == "conventional on the kept quantities"]
        if Q:
            v = np.full((len(seeds), B, len(at) - 1), np.nan)
            for r in Q:
                v[seeds.index(r["seed"]), r["life"]] = r["late"]
            if np.isnan(v).any():
                raise Refused(f"holes in {kind}, conventional on the kept quantities")
            q = v[:, :, [i - 1 for i in late]].mean(2)
            p = L["programs"][:, :, [at[i] for i in late], cut[32]].mean(2)
            if kind not in ("same", "other"):
                o["judged by"]["programs over conventional on the same quantities"] = strict(q - p, fam)
            o["against conventional learners at 32 rows, last problems"] |= {"programs over conventional on the same quantities": I(q - p), "conventional on the kept quantities over conventional alone": I(C["conventional alone"][None][:, :, late].mean(2) - q)}
        S = {k: np.mean([r["share"][k] for r in R if r["arm"] == "memory" and "share" in r], 0) for k in ("inputs", "directions", "programs") if any(k in r.get("share", ()) for r in R)}
        o["share of the memories after 8 and after 32 rows, by problem"] = {k: np.round(v, 2).tolist() for k, v in S.items()}
        F = [r["found"] for r in R if "found" in r]
        if F:
            o["true directions found after every problem"] = np.round(np.mean(F, 0), 3).tolist()
        X = [r["exact"] for r in R if "exact" in r]
        if X:
            o["hidden programs written exactly, after every problem"] = np.round(np.mean(X, 0), 3).tolist()
        N = [[any("here" in p for p in k) for k in r["kept"]] for r in R if r["arm"] == "invented" and "kept" in r]
        if N:
            o["lives whose kept quantities use the invented operation, after every problem"] = np.round(np.mean(N, 0), 2).tolist()
        o["seconds a problem"] = {a: round(float(np.mean([r["seconds"] for r in R if r["arm"] == a and "seconds" in r])), 3) for a in arms}
        o["by kind of function, memory over none, 32 rows, last problems"] = {f: round(float(g[:, [i for i, u in enumerate(units) if u["kind of function"] == f]][:, :, slice(*last)].mean()), 4) for f in sorted({u["kind of function"] for u in units}) if f}
    if set(plan["units"]) >= {"straight", "turned", "one operation", "two operations", "unknown operation", "other"}:
        out["predictions"] = foretold(out)
    return out


def foretold(out):
    """The predictions of the plan of lives, by READING_RULES_LIVES_CULTURES.md"""
    J = {k: v["judged by"] for k, v in out.items()}
    p = lambda k, c, m=0.0, behind=False: {"interval": J[k][c], "verdict": part(J[k][c], m, behind)}
    o = {"the record of inputs carries over": {f"straight, {c}": p("straight", c, m) for c, m in (("memory over none", .02), ("memory over shuffled", 0), ("memory over misleading", 0))},
         "coordinates are found": {f"turned, {c}": p("turned", c) for c in ("memory over inputs", "memory over fixed", "directions over sir", "memory over inputs, growth", "memory over fixed, growth")},
         "quantities are found": {f"{k}, {c}": p(k, c, m, b) for k in ("one operation", "two operations") for c, m, b in (("programs over inputs", .05, False), ("programs over shuffled", .05, False), ("programs over inputs, growth", 0, False), ("memory over programs", .02, True))}
         | {f"unknown operation, {c}": p("unknown operation", c) for c in ("programs over inputs", "programs over shuffled")},
         "operations are invented": {"unknown operation, invented over programs": p("unknown operation", "invented over programs")} | {f"{k}, invented over programs": p(k, "invented over programs", .01, True) for k in ("one operation", "two operations")},
         "trust is learned": {"turned, memory over untracked": p("turned", "memory over untracked"), "other, memory over none": p("other", "memory over none", .005, True)}}
    o = {k: whole(v) for k, v in o.items()}
    n = {f"{k}, memory over {c}": J[k][f"memory over {c}"] for k in ("straight", "turned", "one operation", "two operations", "unknown operation") for c in ("shuffled", "misleading")}
    o["nothing but more hypotheses"] = {"verdict": "UNSUPPORTED" if all(v[1] > 0 for v in n.values()) else "SUPPORTED" if all(v[1] <= 0 for v in n.values()) else "INCONCLUSIVE", "parts": n}
    return o


def cultures(plan, rows, receipt):
    """Gains at 32 (and 8) rows, by culture = operation x world"""
    R = [r for x in rows.values() for r in x]
    W, C, N, T, A = plan["worlds"], len(plan["operations"]), plan["origins"], plan["problems"], plan["arms"]
    L = {a: np.full((W * C, N, T - 1, len(plan["cuts"])), np.nan) for a in A}
    use = {a: np.full((W * C, N), np.nan) for a in A}
    has = {a: np.zeros((W * C, N), int) for a in A}
    named = {"within": ("'here'",), "carried": ("'new",), "others": ("'new",), "bank": ("'new",), "told": ("'true'",)}
    for r in R:
        if "arm" in r:
            i = r["world"] * C + r["culture"]
            L[r["arm"]][i, r["origin"]] = r["loss"]
            has[r["arm"]][i, r["origin"]] = max(0, r.get("words", 1) - 1)                    # words of other origins; one of them is "here"
            use[r["arm"]][i, r["origin"]] = any(w in k for w in named.get(r["arm"], ()) for k in r["kept"])
    if any(np.isnan(v).any() for v in L.values()):
        raise Refused("holes")
    unit, late, early, c32, c8 = [f"{w}.{c}" for w in range(W) for c in range(C)], slice(4, N), slice(1, 3), plan["cuts"].index(32), plan["cuts"].index(8)
    I = lambda d: interval(d[None], unit)
    g = lambda a, b, o, t, c: (L[b] - L[a])[:, o, t, c].mean((1, 2))
    P = {"first three problems": slice(0, 3), "problems 5 to 9": slice(3, None)}
    out = {"cultures": W * C, "loss at 32 rows by origin, problems 5 to 9": {a: np.round(L[a][:, :, 3:, c32].mean((0, 2)), 4).tolist() for a in A}}
    pairs = (("within", "given"), ("carried", "within"), ("carried", "given"), ("carried", "others"), ("others", "within"), ("bank", "carried"), ("bank", "others"), ("told", "carried"), ("told", "given"))
    out["origins 5 to 8"] = {f"{a} over {b}, {p}, {n} rows": I(g(a, b, late, t, c)) for a, b in pairs for p, t in P.items() for n, c in ((32, c32), (8, c8))}
    out["origins 2 and 3"] = {f"{a} over {b}, {p}, 32 rows": I(g(a, b, early, t, c32)) for a, b in pairs[:3] for p, t in P.items()}
    out["all origins, within over given, problems 5 to 9, 32 rows"] = I(g("within", "given", slice(None), P["problems 5 to 9"], c32))
    out["growth of carried over within, 32 rows, problems 5 to 9"] = I(g("carried", "within", late, P["problems 5 to 9"], c32) - g("carried", "within", early, P["problems 5 to 9"], c32))
    world, training = [w for w in range(W) for c in range(C)], [plan["training"][w] if "training" in plan else w % 4 for w in range(W) for c in range(C)]
    X, p9, p3 = lambda d: nested(d, world, training), P["problems 5 to 9"], P["first three problems"]
    late32 = {f"{a} over {b}": X(g(a, b, late, p9, c32)) for a, b in pairs}
    J = out["judged by, origins 5 to 8, problems 5 to 9, 32 rows"] = late32 | {"carried over within, first three problems": X(g("carried", "within", late, p3, c32)), "carried over within, growth": X(g("carried", "within", late, p9, c32) - g("carried", "within", early, p9, c32)),
                                                                              "within over given, all origins": X(g("within", "given", slice(None), p9, c32))}
    both = (has["carried"] > 0) & (has["others"] > 0)
    both[:, :late.start] = False
    d = np.where(both, (L["others"] - L["carried"])[:, :, p9, c32].mean(2), np.nan)
    ok = [i for i in range(W * C) if both[i].any()]
    n = int(both.sum())
    fair = nested(np.nanmean(d[ok], 1), [world[i] for i in ok], [training[i] for i in ok]) if n >= 20 and len({world[i] for i in ok}) > 2 else None
    out["words carried over from other origins, by origin"] = {a: np.round(has[a].mean(0), 2).tolist() for a in ("carried", "others", "bank")}
    out["carried over others where both have a word"] = {"origins": n, "of": W * C * (N - late.start), "interval": fair}
    q = lambda c, m=0.0, behind=False: {"interval": J[c], "verdict": part(J[c], m, behind)}
    out["predictions"] = {"an operation is invented within an origin": whole({"within over given": q("within over given, all origins")}),
                          "experience of other origins makes the next one cheaper": whole({"carried over within": q("carried over within", .02), "larger than in origins 2 and 3": q("carried over within, growth"), "after the first three problems": q("carried over within, first three problems")}),
                          "it is what was invented here": whole({"carried over others, both with a word": {"interval": fair, "verdict": part(fair) if fair else "INCONCLUSIVE"}, "others not behind within": q("others over within", .01, True)}),
                          "the right word is found again": whole({"bank not behind carried": q("bank over carried", .01, True), "bank over others": q("bank over others")})}
    out["by operation, origins 5 to 8, 32 rows"] = {op: {f"{a} over {b}": round(float(g(a, b, late, slice(None), c32)[i::C].mean()), 4) for a, b in pairs} for i, op in enumerate(plan["operations"])}
    out["share of origins whose kept quantities use it, by origin"] = {a: np.round(np.nanmean(v, 0), 2).tolist() for a, v in use.items() if a in named}
    G = [e for r in R if "log" in r for e in r["log"]]
    out["what became of the proposals"] = {s: {"made": sum(e["stage"] == s for e in G), "kept": sum(e["stage"] == s and e["kept"] for e in G)} for s in ("propose", "revise")}
    out["cultures with a word at the end"] = round(float(np.mean([any(e["stage"] == "propose" and e["kept"] for e in r["log"]) for r in R if "log" in r])), 3)
    out["cpu hours"] = round(sum(r["seconds"] for r in R if "seconds" in r) / 3600, 2)
    return out


def stream(plan, rows, receipt):
    """The unlabelled stream (DESIGN_STREAM.md): streams nested in worlds and trainings"""
    R = [r for x in rows.values() for r in x]
    W, N, T, A = plan["worlds"], plan["origins"], plan["problems"], plan["arms"]
    S = len(plan["streams"][0])
    L, words = {a: np.full((W * S, N, T - 1, len(plan["cuts"])), np.nan) for a in A}, {a: np.zeros((W * S, N)) for a in A}
    kind = np.empty((W * S, N), object)
    for r in R:
        if "arm" in r:
            i = r["world"] * S + r["stream"]
            if not np.isnan(L[r["arm"]][i, r["origin"]]).all():
                raise Refused("twice")
            L[r["arm"]][i, r["origin"]], words[r["arm"]][i, r["origin"]], kind[i, r["origin"]] = r["loss"], r["words"], r["operation"]
    if any(np.isnan(v).any() for v in L.values()):
        raise Refused("holes")
    world, training = [w for w in range(W) for _ in range(S)], [plan["learner"][w] for w in range(W) for _ in range(S)]
    late, c32, c8 = slice(N // 2, N), plan["cuts"].index(32), plan["cuts"].index(8)
    X = lambda d: nested(d, world, training)
    g = lambda a, b, o, t, c: (L[b] - L[a])[:, o, t, c].mean((1, 2))
    pairs = [(a, b) for a, b in (("within", "given"), ("stream", "within"), ("stream", "given"), ("stream", "swap"), ("swap", "within"), ("stream", "grouped"), ("stream", "pooled"), ("stream", "recent"), ("long", "stream"), ("long", "within"), ("pooled", "within"), ("recent", "within"), ("grouped", "within"), ("told", "stream"),
                                 ("told", "given")) if a in A and b in A]
    P = {"first three problems": slice(0, 3), "problems 5 to 9": slice(3, None)}
    J = {f"{a} over {b}": X(g(a, b, late, P["problems 5 to 9"], c32)) for a, b in pairs}
    half = N // 2
    out = {"streams": W * S, "judged by, second half of the origins, problems 5 to 9, 32 rows": J, "first three problems, 32 rows": {f"{a} over {b}": X(g(a, b, late, P["first three problems"], c32)) for a, b in pairs},
           "problems 5 to 9, 8 rows": {f"{a} over {b}": X(g(a, b, late, P["problems 5 to 9"], c8)) for a, b in pairs},
           "growth from the first to the second half, 32 rows": {f"{a} over {b}": X(g(a, b, late, P["problems 5 to 9"], c32) - g(a, b, slice(0, half), P["problems 5 to 9"], c32)) for a, b in pairs},
           "words, by origin": {a: np.round(words[a].mean(0), 2).tolist() for a in A if words[a].any()}}
    d = (L["within"] - L["stream"])[:, late][:, :, P["problems 5 to 9"], c32].mean(2)
    t = (L["given"] - L["told"])[:, late][:, :, P["problems 5 to 9"], c32].mean(2) if "told" in A else np.full_like(d, np.nan)
    out["by operation, second half"] = {o: {"origins": int((kind[:, late] == o).sum()), "stream over within": round(float(d[kind[:, late] == o].mean()), 4), "told over given": round(float(t[kind[:, late] == o].mean()), 4)} for o in sorted(set(kind.ravel()))}
    logs, G = [r for r in R if "kin" in r], [e for r in R if "log" in r for e in r["log"]]
    kin = [k for r in logs for k in r["kin"].values()]
    out["kin of a word that share its commonest operation"] = round(float(sum(max(k.count(o) for o in set(k)) for k in kin) / max(1, sum(len(k) for k in kin))), 3)
    out["by chance that would be about"] = 0.5
    out["what became of the proposals"] = {s: {"made": sum(e["stage"] == s for e in G), "kept": sum(e["stage"] == s and e["kept"] for e in G)} for s in ("propose", "promote", "revise")}
    q = lambda c, m=0.0, behind=False: {"interval": J[c], "verdict": part(J[c], m, behind)}
    if plan["run"].endswith("confirm"):
        out |= confirmed(L, P["problems 5 to 9"], half, c32, plan, training, S)
        out["cpu hours"] = round(sum(r["seconds"] for r in R if "seconds" in r) / 3600, 2)
        return out
    out["predictions"] = {"reuse without labels": whole({"stream over within": q("stream over within", .01), "stream over swap": q("stream over swap")}), "sorting by prediction is enough": whole({"stream not behind grouped": q("stream over grouped", .01, True)}),
                          "judging is worth its price": whole({"stream over pooled": q("stream over pooled"), "stream over recent": q("stream over recent")})}
    out["cpu hours"] = round(sum(r["seconds"] for r in R if "seconds" in r) / 3600, 2)
    return out


def by_training(d, training):
    """d [streams]: everything of a training averaged first, t over trainings (R000043/F90)"""
    from scipy import stats
    m = np.array([d[[i for i, t in enumerate(training) if t == k]].mean() for k in sorted(set(training))])
    h = float(stats.t.ppf(.975, len(m) - 1) * m.std(ddof=1) / len(m) ** .5)
    return [round(float(m.mean()), 4), round(float(m.mean()) - h, 4), round(float(m.mean()) + h, 4)]


def rows_for(curve, level, cuts):
    """With how many rows a falling curve reaches ``level``: linear between the cuts in the logarithm of the rows, None outside of them"""
    x = np.log2(cuts)
    if level > curve[0] or level < curve[-1]:
        return None
    i = next(i for i in range(len(cuts) - 1) if curve[i] >= level >= curve[i + 1])
    return float(2 ** (x[i] + (curve[i] - level) / max(curve[i] - curve[i + 1], 1e-12) * (x[i + 1] - x[i])))


def confirmed(L, late, half, c32, plan, training, S):
    """The verdicts of PREREG_STREAM_CONFIRM.md: a part holds only if it holds in both intervals"""
    W, N = plan["worlds"], plan["origins"]
    world = [w for w in range(W) for _ in range(S)]
    d = lambda a, b, o: (L[b] - L[a])[:, o, late, c32].mean((1, 2))
    second, first = slice(half, N), slice(0, half)

    def both(x, m=0.0):
        a, b = nested(x, world, training), by_training(x, training)
        v = [part(a, m), part(b, m)]
        return {"nested": a, "trainings": b, "verdict": "SUPPORTED" if v == ["SUPPORTED"] * 2 else "UNSUPPORTED" if v == ["UNSUPPORTED"] * 2 else "INCONCLUSIVE"}
    o = {"predictions": {"reuse without labels, fresh operations": whole({"stream over within": both(d("stream", "within", second), .01), "stream over swap": both(d("stream", "swap", second))}),
                         "a longer search helps": whole({"long over stream": both(d("long", "stream", second))}), "growth": whole({"second minus first half": both(d("stream", "within", second) - d("stream", "within", first))}),
                         "judging is worth its price": whole({"stream over recent": both(d("stream", "recent", second))})}}
    curve = lambda a, i: L[a][i][:, second][:, :, late].mean((0, 1, 2))
    r, cuts, B = np.random.default_rng(0), plan["cuts"], []
    n = {a: rows_for(curve(a, slice(None)), curve("within", slice(None))[c32], cuts) for a in ("stream", "long", "told")}
    for _ in range(2000):
        i = np.concatenate([np.arange(w * S, (w + 1) * S) for t in sorted(set(training)) for w in r.choice([w for w in range(W) if training[w * S] == t], sum(training[w * S] == t for w in range(W)))])
        v = rows_for(curve("stream", i), curve("within", i)[c32], cuts)
        B.append(np.nan if v is None else v)
    o["rows with which an arm reaches what inventing anew has with 32 (second half of the origins)"] = {**{a: None if v is None else round(v, 1) for a, v in n.items()}, "stream, worlds drawn again within trainings": [round(float(x), 1) for x in np.nanpercentile(B, [2.5, 97.5])], "draws without an answer": float(np.isnan(B).mean())}
    return o


def cells(d):
    """d [operations, trainings, histories, recipients] -> mean and 95% interval: t over the cells with the operations fixed, or over crossed histories and recipients within cells, whichever is wider"""
    from scipy import stats
    O, S, H, B = d.shape
    c, g = d.mean((2, 3)), float(d.mean())
    v1, df1 = ((c - c.mean(1, keepdims=True)) ** 2).sum() / (O * (S - 1)) / (O * S), O * (S - 1)
    v2 = 0.0
    if H > 1:
        v2 += d.mean(3).var(2, ddof=1).mean() / H / (O * S)
    v2 += d.mean(2).var(2, ddof=1).mean() / B / (O * S)
    h = max(float(stats.t.ppf(.975, df1)) * v1 ** .5, float(stats.t.ppf(.975, O * S * (B - 1))) * v2 ** .5)
    return [round(g, 4), round(g - h, 4), round(g + h, 4)]


def blocks(d):
    """The same with the operations averaged within each training first (they share its learner and its keys): t over trainings (R000043/F90)"""
    from scipy import stats
    c = d.mean((0, 2, 3))
    h = float(stats.t.ppf(.975, len(c) - 1) * c.std(ddof=1) / len(c) ** .5)
    return [round(float(c.mean()), 4), round(float(c.mean()) - h, 4), round(float(c.mean()) + h, 4)]


def bodies(plan, rows, receipt):
    """Only the body exchanged (DESIGN_BODIES.md)"""
    R = [r for x in rows.values() for r in x]
    O, S, H, B, T, G = plan["operations"], [1, 2, 3, 4], plan["histories"], plan["recipients"], plan["problems"], plan["graphs"]
    ways, L = ("8", "new", "replay", "restart"), {}
    for r in R:
        if "arm" in r and "graph" in r:
            a = L.setdefault((r["graph"], r["arm"]), np.full((len(O), len(S), H if r["history"] >= 0 else 1, B, len(T), 4), np.nan))
            i = (O.index(r["operation"]), S.index(r["seed"]), max(0, r["history"]), r["recipient"], T.index(r["problem"]))
            if not np.isnan(a[i]).all():
                raise Refused("twice")
            a[i] = [r[w] for w in ways]
    if set(L) != {(g, a) for g in G for a in plan["arms"] + plan["once"]} or any(np.isnan(v).any() for v in L.values()):
        raise Refused("holes")
    if any((L[g, "unchanged"] != L[g, "unchanged, other name"]).any() for g in G):
        raise Refused("the same body under two names did not give the same numbers")
    none = [(r["operation"], r["seed"], r["recipient"], r["problem"]) for r in R if r.get("graph") == "found" and r.get("arm") == "unchanged" and r["slots"] == 0]
    for o, x, b, t in none:                                                                  # a graph without a slot cannot tell bodies apart
        v = np.concatenate([L["found", a][O.index(o), S.index(x), :, b, T.index(t)].reshape(-1, 4) for a in plan["arms"] + plan["once"]])
        if (v != v[0]).any():
            raise Refused("a graph without a slot gave different numbers for different bodies")
    out = {"cells": len(O) * len(S)}
    for g in G:
        n = [r["slots"] for r in R if r.get("graph") == g and r.get("arm") == "unchanged"]
        q = lambda a, b, w="new": cells((L[g, b] - L[g, a])[..., ways.index(w)].mean(4))
        use = lambda a: (L[g, a][..., 2] - L[g, a][..., 1]).mean(4)
        out[g] = {"loss at 32 rows": {a: {o: round(float(L[g, a][i, ..., 1].mean()), 4) for i, o in enumerate(O)} | {"mean": round(float(L[g, a][..., 1].mean()), 4)} for a in plan["arms"] + plan["once"]},
                  "share of problems whose graph has a slot": round(float(np.mean(np.array(n) > 0)), 3),
                  "at 32 rows (new)": {f"{a} over {b}": q(a, b) for a, b in (("learned", "blind"), ("learned", "random"), ("blind", "random"), ("random, again", "random, long"), ("random, again", "random"), ("random, long", "random"), ("learned, again", "random, again"), ("learned, again", "learned"), ("learned", "unchanged"), ("random, again", "unchanged"), ("random, again", "empty"), ("true", "random, again"), ("learned", "empty"), ("random", "empty"), ("learned", "wrong operation"), ("true", "learned"), ("true", "random"))},
                  "at 8 rows, right after the exchange": {f"learned over {b}": q("learned", b, "8") for b in ("blind", "random", "unchanged")},
                  "new over replay": {a: cells(use(a)) for a in plan["arms"] + ["true", "empty"]}, "use of new rows, learned minus": {b: cells(use("learned") - use(b)) for b in ("blind", "random")}, "use of new rows, random again minus random, long": cells(use("random, again") - use("random, long")),
                  "common state over restart, new rows": {a: cells((L[g, a][..., 3] - L[g, a][..., 1]).mean(4)) for a in plan["arms"]}}
    J = out["true pairs"]["at 32 rows (new)"]
    p = lambda c, m=0.0: {"interval": J[c], "verdict": part(J[c], m)}
    out["predictions"] = {"learned proposals serve the next problem": whole({"over blind": p("learned over blind", .01), "over random": p("learned over random", .01)}), "searching again is worth its seconds": whole({"random, again over random, long": p("random, again over random, long", .01)}),
                          "the proposer is still needed then": whole({"learned, again over random, again": p("learned, again over random, again")}), "the body matters": whole({"over the wrong operation": p("learned over wrong operation")})}
    want = {"learned over blind": .01, "learned over random": .01, "random, again over random, long": .01, "learned, again over random, again": 0.0}
    sharp = {}
    for g in G:
        for c, m in want.items():
            a, b = c.split(" over ")
            d = (L[g, b] - L[g, a])[..., 1].mean(4)
            i = blocks(d)
            sharp[f"{g}: {c}"] = {"interval": i, "verdict": part(i, m), "by training": np.round(d.mean((0, 2, 3)), 4).tolist(), "by operation": dict(zip(O, np.round(d.mean((1, 2, 3)), 4).tolist()))}
    k = lambda c: whole({q: {"interval": sharp[f"found: {q}"]["interval"], "verdict": sharp[f"found: {q}"]["verdict"]} for q in c})
    out["trainings as units, operations averaged within them (added before any number was read, R000043/F90)"] = sharp
    out["advance without a supplied placement (F90)"] = {"learned proposals": k(["learned over blind", "learned over random"]), "searching again": k(["random, again over random, long"])}
    slot = {o: round(float(np.mean([r["slots"] > 0 for r in R if r.get("graph") == "found" and r.get("arm") == "unchanged" and r["operation"] == o])), 3) for o in O}
    out["found graphs with a slot, by operation"] = slot
    s = [r for r in R if r.get("search")]
    out["searches"] = {a: {k: round(float(np.mean([r[k] for r in s if r["arm"] == a])), 1) for k in ("seconds", "nats")} for a in plan["arms"]}
    out["cpu hours"] = round(sum(r["seconds"] for r in R if "run" in r and "arm" not in r and "seconds" in r) / 3600, 2)
    return out


def precision(plan, rows, receipt):
    """Loss of the next problems against the number of origins an operation has seen (DESIGN_PRECISION.md); trainings are the units"""
    R = [r for x in rows.values() for r in x]
    O, S, B, T, G, N = plan["operations"], [1, 2, 3, 4], plan["recipients"], plan["problems"], plan["graphs"], plan["origins"]
    ways, L = ("8", "new", "replay", "restart"), {}
    for r in R:
        if "arm" in r and "graph" in r:
            a = L.setdefault((r["graph"], r["arm"], r.get("origins", 0)), np.full((len(O), len(S), 1, B, len(T), 4), np.nan))
            i = (O.index(r["operation"]), S.index(r["seed"]), 0, r["recipient"], T.index(r["problem"]))
            if not np.isnan(a[i]).all():
                raise Refused("twice")
            a[i] = [r[w] for w in ways]
    if set(L) != {(g, a, n) for g in G for a in plan["arms"] for n in N} | {(g, a, 0) for g in G for a in plan["once"]} or any(np.isnan(v).any() for v in L.values()):
        raise Refused("holes")
    if any((L[g, "unchanged", 0] != L[g, "unchanged, other name", 0]).any() for g in G):
        raise Refused("the same body under two names did not give the same numbers")
    out, J = {}, {}
    for g in G:
        q = lambda a, b, w="new": blocks((L[(g, *b)] - L[(g, *a)])[..., ways.index(w)].mean(4))
        J[g] = {"loosened, 16 origins over 1": q(("loosened", N[-1]), ("loosened", N[0])), "loosened over climbed, 16 origins": q(("loosened", N[-1]), ("climbed", N[-1]))} | {f"loosened over network, {n} origins": q(("loosened", n), ("network", n)) for n in N}
        out[g] = {"loss at 32 rows": {a: {str(n): round(float(L[g, a, n][..., 1].mean()), 4) for n in N} for a in plan["arms"]} | {a: round(float(L[g, a, 0][..., 1].mean()), 4) for a in ("unchanged", "empty", "true")},
                  "by operation": {o: {a: [round(float(L[g, a, n][i, ..., 1].mean()), 4) for n in N] for a in plan["arms"]} | {a: round(float(L[g, a, 0][i, ..., 1].mean()), 4) for a in ("empty", "true")} for i, o in enumerate(O)},
                  "judged by": J[g], "others": {f"{a} over {b}, {n} origins": q((a, n), (b, n)) for a, b in (("again", "climbed"), ("loosened", "again")) for n in N[1:]} | {f"network, {N[-1]} origins over {N[0]}": q(("network", N[-1]), ("network", N[0])), f"climbed, {N[-1]} origins over {N[0]}": q(("climbed", N[-1]), ("climbed", N[0]))}
                  | {f"loosened over empty, {n} origins": q(("loosened", n), ("empty", 0)) for n in N} | {f"true over loosened, {n} origins": q(("true", 0), ("loosened", n)) for n in N}}
    p = lambda g, c, m=0.0: {"interval": J[g][c], "verdict": part(J[g][c], m)}
    V = lambda g: {"experience makes the operation better": whole({"16 over 1": p(g, "loosened, 16 origins over 1", .02)}), "searching again and leaving the space beat climbing": whole({"at 16": p(g, "loosened over climbed, 16 origins", .01)}),
                   "better than ordinary training": whole({f"at {n}": p(g, f"loosened over network, {n} origins") for n in (2, 4)})}
    out["predictions"], out["the same on found graphs"] = V("true pairs"), V("found")
    s = [r for r in R if r.get("search")]
    out["seconds of a stage"] = {a: {str(n): round(float(np.mean([r["seconds"] for r in s if r["arm"] == a and r["origins"] == n])), 1) for n in N} for a in plan["arms"]}
    out["share of found graphs with a slot"] = round(float(np.mean([r["slots"] > 0 for r in R if r.get("graph") == "found" and r.get("arm") == "unchanged"])), 3)
    out["cpu hours"] = round(sum(r["seconds"] for r in R if "run" in r and "arm" not in r and "seconds" in r) / 3600, 2)
    return out


def main(name):
    receipt = pins.preflight(suite=True)
    plan, rows, code = records(name)
    out = {"campaign": name, "status": "DEVELOPMENT" if "confirm" not in name else "CONFIRMATION", "read_with": receipt, "computed_by_code": code, "code_of_the_plan": plan.get("code"), "written": plan["written"] if "written" in plan else None,
           "result": {"axes": axes, "lives": lives, "cultures": cultures, "stream": stream, "bodies": bodies, "precision": precision}.get(plan["campaign"], fork)(plan, rows, receipt)}
    f = path(f"RESULT_{name}.json")
    open(f, "w").write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


if __name__ == "__main__":
    try:
        o = main(sys.argv[1])
    except (Refused, pins.Blocked) as e:
        print("INVALID:", e, file=sys.stderr)
        sys.exit(2)
    print(json.dumps(o["result"], indent=1)[:200000])
