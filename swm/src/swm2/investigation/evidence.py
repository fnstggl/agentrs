"""Verifier of claims. Reads the raw records of completed runs and nothing else: no headings, no file counts, no name prefixes, no stored verdicts.

For each claim ``MANIFEST`` names the exact cells (arm, seed or lineage, generation) that must exist. The answer has two independent parts:
 execution  VALID, NOT_TESTED (a required cell or result is missing) or CONTAMINATED (cells exist but cannot be compared)
 result     SUPPORTED, UNSUPPORTED (interval below or around zero with the effect excluded) or INCONCLUSIVE; None unless execution is VALID
A valid negative experiment passes execution. ``python -m swm2.investigation.evidence`` prints the status and returns 1 while a required claim is not VALID.
"""
from __future__ import annotations

import ast
import functools
import json
import math
import os
import sys

import numpy as np

from . import memory as Y

RUNS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "investigation", "runs"))
LINEAGES, GENS, SEEDS = tuple(range(6)), (1, 2, 3), (1, 2, 3, 4, 5, 6)
REC_ARMS = ("live", "live_nomem", "frozen0", "frozen0_mem", "renamed0", "ordinary", "search", "random", "none")
INV_SEEDS = (1, 2, 3, 4)
MEM_SEEDS = tuple(range(1001, 1013))
MARGIN = {"recursion": 0.005, "researcher": 0.01, "invention": 0.05, "memory": 0.3, "judge": 0.05, "delayed": 0.3, "gamble": 0.05}                                             # smallest relative gain worth calling an improvement


class Missing(Exception):
    pass


class Contaminated(Exception):
    pass


_BOUND = {}


def bound(runs):
    """{record: digests}: what finished jobs say they wrote (since R000026/F72; older markers name nothing). Read again whenever a marker is added or replaced."""
    import glob
    marks = sorted(glob.glob(os.path.join(runs, "done_*.json")))
    key = tuple((m, os.stat(m).st_mtime_ns) for m in marks)
    if _BOUND.get(runs, (None,))[0] != key:
        out = {}
        for m in marks:
            for n, d in (json.load(open(m)).get("wrote") or {}).items():
                out.setdefault(n, set()).add(d)
        _BOUND[runs] = key, out
    return _BOUND[runs][1]


SETTLED = os.path.join(os.path.dirname(RUNS), "settled.json")                                 # {record: digest} of jobs from before the rule, written once by handoff/settle.py
ACCOUNTED = True                                                                             # tests that make their own records without a runner switch this off
_SETTLED, _RESULTS = {}, {}


def settled():
    if os.path.exists(SETTLED) and _SETTLED.get("at") != (SETTLED, os.stat(SETTLED).st_mtime_ns):
        _SETTLED.update(at=(SETTLED, os.stat(SETTLED).st_mtime_ns), names=json.load(open(SETTLED)))
    return _SETTLED.get("names", {}) if os.path.exists(SETTLED) else {}


def results_in(x):
    """Digests of all lists of measured numbers in a record: what remains when names, seeds and bills are exchanged"""
    import hashlib
    if isinstance(x, dict):
        return set().union(*[results_in(v) for v in x.values()]) if x else set()
    if isinstance(x, list):
        if len(x) >= 8 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
            return {hashlib.sha256(json.dumps(x).encode()).hexdigest()} if len(set(x)) >= 6 and any(isinstance(v, float) for v in x) else set()
        return set().union(*[results_in(v) for v in x]) if x else set()
    return set()


def once(runs, name, x):
    """One unit under two names (R000028/F75: a valid record copied under several tags): two records whose names differ in numbers or domains only, with nine tenths of their results in common. Fixed
    opponents examined on common problems are up to two thirds of a record."""
    import re
    group = _RESULTS.setdefault((runs, re.sub(r"\d+|waves|rings|plaids|stripes|smooth|newmech|known|tables|mech", "#", name)), {})
    group[name] = mine = results_in(x)
    for other, r in list(group.items()):
        if other != name and mine and r and len(mine & r) >= 0.9 * min(len(mine), len(r)):
            p = os.path.join(runs, other + ".json")                                          # may have been replaced since it was read
            group[other] = results_in(json.load(open(p))) if os.path.exists(p) else set()
            if group[other] and len(mine & group[other]) >= 0.9 * min(len(mine), len(group[other])):
                raise Contaminated(f"{name} and {other}: one result under two names")


def load(runs, name):
    p = os.path.join(runs, name + ".json")
    if not os.path.exists(p):
        raise Missing(f"{name} does not exist")
    b = open(p, "rb").read()
    import hashlib
    d = hashlib.sha256(b).hexdigest()
    if name in bound(runs):
        if d not in bound(runs)[name]:
            raise Contaminated(f"{name}: not the record its finished job wrote")
    elif ACCOUNTED and not name.startswith("done_"):                                         # R000028/F72: silence of a marker is no permission
        if name not in settled():
            raise Missing(f"{name}: no finished job names this record, so it does not count")
        if settled()[name] != d:
            raise Contaminated(f"{name}: changed since it was settled")
    x = json.loads(b)
    once(runs, name, x)
    return x


def digest_of(runs, name):
    import hashlib
    return hashlib.sha256(open(os.path.join(runs, name + ".json"), "rb").read()).hexdigest()


def replayed(runs, name):
    """The stored policy or memory, examined again from its weights alone, gave the losses of exactly this record (R000016/F48)."""
    x = load(runs, f"replay_{name}")
    if x.get("record") != digest_of(runs, name):
        raise Contaminated(f"{name}: the replay belongs to another record")
    if x.get("agree") is not True:
        raise Contaminated(f"{name}: the stored learner does not give the recorded results")
    return x


def numbers(x, what, least=4):
    """Independent target results: a list of finite numbers."""
    if not isinstance(x, list) or len(x) < least:
        raise Missing(f"no independent target results: {what}")
    a = np.array(x, float)
    if not np.isfinite(a).all():
        raise Contaminated(f"non-finite results: {what}")
    return a


def interval(d):
    """Mean and 95% t interval over independent units."""
    from scipy import stats
    d = np.asarray(d, float)
    if len(d) < 2:
        raise Missing("fewer than two independent units")
    h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def verdict(d, margin):
    m, lo, hi = interval(d)
    r = "SUPPORTED" if lo > 0 and m >= margin else ("UNSUPPORTED" if hi < margin else "INCONCLUSIVE")
    return r, {"mean": round(m, 5), "low": round(lo, 5), "high": round(hi, 5), "units": len(d), "per_unit": [round(float(x), 5) for x in d]}


# ---- recursion
COPIES = 3


def value(cell, R0, what):
    """Worth of a descendant: relative loss reduction it achieves on fresh researchers of both kinds, on unseen targets. Computed from the identified recipients one by one
    (R000006/F17); the averages stored in the record earn nothing and must agree with them."""
    out = []
    for kind, sets in (("rules", ("unseen",)), ("models", ("tables", "mech"))):
        for k in (kind, kind + "_each"):
            if k not in cell:
                raise Missing(f"no independent target results: {what} {k}")
        each, who, who0 = cell[kind + "_each"], (cell.get("who") or {}).get(kind), (R0.get("who") or {}).get(kind)
        if not who or not who0:
            raise Missing(f"{what}: the {kind} recipients are not identified")
        if len(each) != COPIES or len(R0[kind]) != COPIES or len(set(who0)) != COPIES:
            raise Contaminated(f"{what}: {len(each)} {kind} recipients of {len(set(who0))}, {COPIES} different ones are registered")
        if who != who0:
            raise Contaminated(f"{what}: {kind} recipients are not those of the start, in their order")
        for q in sets:
            now, base = [numbers(x[q], what) for x in each], [numbers(x[q], "R0") for x in R0[kind]]
            if len({len(x) for x in now + base}) != 1:
                raise Contaminated(f"{what}: another set of targets")
            if np.abs(np.mean(now, 0) - numbers(cell[kind].get(q), what)).max() > 2e-5:
                raise Contaminated(f"{what}: the stored average of {kind} {q} is not the average of its recipients")
            out.append((kind, np.mean([1 - a.mean() / b.mean() for a, b in zip(now, base, strict=True)])))
    return float(np.mean([np.mean([v for k, v in out if k == kind]) for kind in ("rules", "models")]))


def developed(cell, what):
    """Fingerprints of the recipients after this editor worked on them: what it really did, whatever its log says."""
    d = cell.get("developed") or {}
    if set(d) != {"rules", "models"} or any(len(v) != COPIES for v in d.values()):
        raise Missing(f"{what}: the improved recipients are not identified")
    return d["rules"] + d["models"]


def recursion(runs, lineages=LINEAGES, gens=GENS):
    """Checks every lineage; returns {arm: [lineage][generation] worth}. Raises if anything needed is absent or not comparable."""
    V, ev, own, cfg = {a: [] for a in REC_ARMS}, set(), set(), set()
    for l in lineages:
        d = load(runs, f"recursion_{l}")
        if d.get("lineage") != l:
            raise Contaminated(f"recursion_{l} holds lineage {d.get('lineage')}")
        cfg.add(json.dumps(d["cfg"], sort_keys=True))
        code, targets = d["evaluator"].split(":")
        ev.add(code)
        own.add(targets)
        rows, before = d["gens"], d["I0"]["digest"]
        for g in gens:
            if len(rows) < g:
                raise Missing(f"lineage {l}: generation {g}")
            row = rows[g - 1]
            for a in REC_ARMS:
                if a not in row:
                    raise Missing(f"lineage {l} generation {g}: arm {a}")
                c = row[a]
                if c.get("recipient") != before:
                    raise Contaminated(f"lineage {l} generation {g} arm {a}: recipient is not the researcher the previous generation produced")
                if a != "none":
                    if c["digest"] == c["recipient"] or c["edit"].get("identity"):
                        raise Contaminated(f"lineage {l} generation {g} arm {a}: the edit changed nothing; no credit")
                    if c["edit"]["steps"] != d["cfg"]["M"]:
                        raise Contaminated(f"lineage {l} generation {g} arm {a}: budget {c['edit']['steps']} is not {d['cfg']['M']}")
            if any(row["renamed0"].get(k) != row["frozen0"].get(k) for k in ("digest", "rules", "models", "rules_each", "models_each", "who", "developed")):
                raise Contaminated(f"lineage {l} generation {g}: the same editor under another name gave another result")
            if g > 1 and row["live"]["digest"] == row["frozen0"]["digest"]:
                raise Contaminated(f"lineage {l} generation {g}: live and frozen editor produced the same descendant")
            before = row["live"]["digest"]
        for a in REC_ARMS:
            V[a].append([value(rows[g - 1][a], d["R0"], f"lineage {l} generation {g} {a}") for g in gens])
    if len(ev) != 1 or len(cfg) != 1:
        raise Contaminated(f"{len(ev)} evaluator versions, {len(cfg)} configurations in one comparison")
    if len(own) != len(lineages):
        raise Contaminated(f"{len(lineages)} lineages share {len(own)} sets of targets; they are not independent units")
    return {a: np.array(v) for a, v in V.items()}


def claim_recursive(runs, **kw):
    """The evolved editor makes better improvers than its frozen ancestor, from identical recipients. Unit: lineage, mean over generations >= 2."""
    V = recursion(runs, **kw)
    r, s = verdict((V["live"] - V["frozen0"])[:, 1:].mean(1), MARGIN["recursion"])
    s["against"] = {a: verdict((V["live"] - V[a])[:, 1:].mean(1), MARGIN["recursion"]) for a in ("live_nomem", "frozen0_mem", "ordinary", "search", "random", "none")}
    if r == "SUPPORTED" and any(s["against"][a][0] == "UNSUPPORTED" and s["against"][a][1]["mean"] < 0 for a in ("ordinary", "search", "random", "none")):
        r = "INCONCLUSIVE"                                                                   # better than its ancestor and worse than something that learned nothing
    s["worth_by_generation"] = {a: v.mean(0).round(5).tolist() for a, v in V.items()}
    return r, s


def claim_editor(runs, **kw):
    """Credit for the EDITOR alone (R000005/F15): evolved against frozen editor with the same memory, once without any and once with the live editor's memory. Unit: lineage,
    mean of both contrasts over generations >= 2. Needs recipients that really came out different in every pair (R000006/F17: a logged action may be masked) and no contrast that points the other way."""
    V, same = recursion(runs, **kw), []
    for l in kw.get("lineages", LINEAGES):
        for g, row in enumerate(load(runs, f"recursion_{l}")["gens"], 1):
            for a, b in (("live_nomem", "frozen0"), ("live", "frozen0_mem")):
                if g > 1 and developed(row[a], f"{l} {g} {a}") == developed(row[b], f"{l} {g} {b}"):
                    same.append(f"lineage {l} generation {g}: {a} and {b}")
    no, mem = (V["live_nomem"] - V["frozen0"])[:, 1:].mean(1), (V["live"] - V["frozen0_mem"])[:, 1:].mean(1)
    r, s = verdict((no + mem) / 2, MARGIN["recursion"])
    s["strata"] = {"without memory": verdict(no, MARGIN["recursion"]), "with memory": verdict(mem, MARGIN["recursion"])}
    s["without_effect"] = same                                                               # pairs whose recipients came out identical: a valid null, never credit
    if r == "SUPPORTED" and same:
        r = "UNSUPPORTED"
    if r == "SUPPORTED" and min(no.mean(), mem.mean()) <= 0:
        r = "INCONCLUSIVE"
    return r, s


def claim_lineage_gain(runs, **kw):
    """Descendants of the last generation are better improvers than unchanged first-generation recipients (says nothing about who caused it)."""
    V = recursion(runs, **kw)
    return verdict(V["live"][:, -1] - V["none"][:, 0], MARGIN["recursion"])


# ---- researcher
def _same_targets(ds, what):
    """Records of one seed must come from one evaluator and one set of targets."""
    if len({d["evaluator"] for d in ds}) != 1:
        raise Contaminated(f"{what}: judged by different evaluators or on different targets")
    return ds[0]["evaluator"].split(":")


def _independent(names, n):
    """Across seeds: one procedure, targets of their own."""
    if len({a for a, _ in names}) != 1:
        raise Contaminated("several evaluator versions")
    if len({b for _, b in names}) != n:
        raise Contaminated("seeds share targets; they are not independent units")


def _arm(runs, arm, s):
    d = load(runs, f"researcher_{arm}_{s}")
    if d.get("arm") != arm or d.get("seed") != s:
        raise Contaminated(f"researcher_{arm}_{s} holds {d.get('arm')} {d.get('seed')}")
    return d


def _at(d, k="960"):
    return numbers(d["curve"].get(k, {}).get("unseen"), f"{d['arm']} {d['seed']} after {k}").mean()


def _against(runs, a, b, seeds):
    out, names = [], []
    for s in seeds:
        x, y = _arm(runs, a, s), _arm(runs, b, s)
        names.append(_same_targets([x, y], f"seed {s}"))
        out.append(1 - _at(x) / _at(y))
    _independent(names, len(seeds))
    return out


OPPONENTS = {"adamw_0.0003", "adamw_0.001", "adamw_0.002", "adamw_0.003", "adamw_0.005", "adamw_0.01", "adamw_0.02", "universal", "tuned_per_problem"}


def claim_loop(runs, seeds=SEEDS):
    """Practice improves a researcher: on unseen targets, fresh networks and equal steps, its algorithms beat the best of all opponents, which for each seed is picked with
    knowledge of the result (in the opponents' favour)."""
    out, names = [], []
    for s in seeds:
        x, o = _arm(runs, "full", s), load(runs, f"researcher_opponents_{s}")
        if set(o["scores"]) != OPPONENTS:
            raise Missing(f"seed {s}: opponents {OPPONENTS ^ set(o['scores'])}")
        names.append(_same_targets([x, o], f"seed {s}"))
        out.append(1 - _at(x) / min(numbers(v["unseen"], k).mean() for k, v in o["scores"].items()))
    _independent(names, len(seeds))
    return verdict(out, MARGIN["researcher"])


def claim_experience(runs, seeds=SEEDS):
    """Prior research experience: the same researcher after 960 practice steps against itself before any."""
    d = [_arm(runs, "full", s) for s in seeds]
    _independent([x["evaluator"].split(":") for x in d], len(seeds))
    return verdict([1 - _at(x) / _at(x, "0") for x in d], MARGIN["researcher"])


def claim_observation(runs, seeds=SEEDS):
    """The advantage needs observation: against a researcher that practised as much without seeing anything."""
    return verdict(_against(runs, "full", "blind", seeds), MARGIN["researcher"])


def claim_trials(runs, seeds=SEEDS):
    """Separate experiments pay for themselves: against observing only the running training, with the trial steps spent on training."""
    return verdict(_against(runs, "full", "notrial", seeds), MARGIN["researcher"])


def claim_choice(runs, seeds=SEEDS):
    """Chosen trials beat random trials."""
    return verdict(_against(runs, "full", "chance", seeds), MARGIN["researcher"])


# ---- inventor
def claim_invention(other, note):
    """Proposals conditioned on the current failure do better than ``other`` at the same number of evaluations on structures never practised. Unit: training seed."""
    def f(runs, seeds=INV_SEEDS):
        d, banks = [], {}
        for s in seeds:
            v = {}
            for a in ("full", other):
                x = load(runs, f"inventor_{a}_{s}")
                if x.get("arm") != a or x.get("seed") != s:
                    raise Contaminated(f"inventor_{a}_{s} holds {x.get('arm')} {x.get('seed')}")
                t = x["trained"]
                for k in ("newpairs", "deeper"):                                             # R000006/F18: exactly the registered comparison
                    L = t[k]["log_ratio"]
                    if t[k]["budget"] != 8 or len(L) != 6 or any(len(z) != 64 for z in L):
                        raise Contaminated(f"{a} {s} {k}: budget {t[k]['budget']}, {len(L)} turns, {sorted({len(z) for z in L})} problems instead of 8, 6, 64")
                    bank = banks.setdefault(t[k]["problems"], (s, k))
                    if bank != (s, k):
                        raise Contaminated(f"{a} {s} {k}: the problems of {bank}; seeds are not independent units")
                v[a] = np.mean([numbers(t[k]["log_ratio"][-1], f"{a} {s} {k}").mean() for k in ("newpairs", "deeper")])
                v[a, "n"] = [t[k]["counts"]["evaluated"] for k in ("newpairs", "deeper")]
                v[a, "problems"] = [t[k]["problems"] for k in ("newpairs", "deeper")]
            if v["full", "problems"] != v[other, "problems"]:
                raise Contaminated(f"seed {s}: the arms were judged on different problems")
            if any(not 0.95 * n <= m <= n for n, m in zip(v["full", "n"], v[other, "n"], strict=True)):
                raise Contaminated(f"seed {s}: {v['full', 'n']} against {v[other, 'n']} evaluations; registered: at most as many, at least 95%")
            d.append(v[other] - v["full"])
        return verdict(d, MARGIN["invention"])
    f.__doc__ = note
    return f


def one_version(ds, what):
    """Records of one claim come from one version of the code: older development records under the same name do not count (defect 17)."""
    v = {d.get("made_by") for d in ds}
    if None in v:
        raise Contaminated(f"{what}: a record does not say which code made it")
    if len(v) != 1:
        raise Contaminated(f"{what}: records of {len(v)} code versions")


# ---- memory of computations (PREREG_MEMORY.md with amendment 1). Unit: a world with mechanisms of its own.
SUMS, FEWROWS, NEST = ("sum2 48", "sum3 48"), ("sum2 24", "sum3 24"), ("nest2 48",)


def worlds(runs, seeds):
    """The records of the registered worlds: one code version, the right numbers, mechanisms that differ from world to world."""
    X = [load(runs, f"remembering_{s}") for s in seeds]
    one_version(X, "memory")
    for s, x in zip(seeds, X, strict=True):
        if x.get("seed") != s:
            raise Contaminated(f"remembering_{s} holds seed {x.get('seed')}")
    if len({json.dumps(x["mechanisms"]) for x in X}) != len(X):
        raise Contaminated("two worlds with the same mechanisms are not independent units")
    return X


def cells(x, arms, tasks):
    """{arm: {task: gains}} on the problems all arms share. "direct ahead" is judged on the first 16 of 24 problems: then all arms are."""
    out, seed = {}, x["seed"]
    for a in arms:
        if a not in x["arms"]:
            raise Missing(f"remembering_{seed}: arm {a}")
    for t in tasks:
        T = [x["arms"][a][t].get("truth") for a in arms]
        if any(q is None for q in T):
            raise Contaminated(f"{seed} {t}: an arm does not say which problems it solved")
        k = min(map(len, T))
        if k < 16 or any(q[:k] != T[0][:k] for q in T):
            raise Contaminated(f"{seed} {t}: the arms solved different problems")
        for a, q in zip(arms, T, strict=True):
            out.setdefault(a, {})[t] = numbers(x["arms"][a][t]["gain"], f"{seed} {a} {t}", len(q))[:k]
    return out


def claim_memory(*others, tasks, own="learned ahead"):
    """The learner with its own memory against the BEST of ``others`` in every world (chosen in their favour), on combinations that never occurred."""
    def f(runs, seeds=MEM_SEEDS):
        d = []
        for x in worlds(runs, seeds):
            c = cells(x, (own, *others), tasks)
            m = {a: np.mean([v.mean() for v in c[a].values()]) for a in c}
            d.append(min(m[o] for o in others) - m[own])
        return verdict(d, MARGIN["memory"])
    return f


def claim_cheaper(runs, seeds=MEM_SEEDS, least=5.0):
    """Equal quality with fewer computations: not worse than the exhaustive pair search by the margin (whole interval), and candidates per problem, the experience included and
    spread over the 24 problems of the cell, at least ``least`` times fewer (lower end)."""
    d, q = [], []
    for x in worlds(runs, seeds):
        c = cells(x, ("learned ahead", "direct ahead"), NEST)
        d.append(c["learned ahead"][NEST[0]].mean() - c["direct ahead"][NEST[0]].mean())
        a, b = [x["arms"][k][NEST[0]] for k in ("learned ahead", "direct ahead")]
        own = a["candidates"] / len(a["truth"]) + x["experience"]["candidates"] / 24
        q.append(np.log(b["candidates"] / len(b["truth"]) / own))
    worse, less = interval(d), interval(q)
    r = "SUPPORTED" if worse[2] < MARGIN["memory"] and less[1] > np.log(least) else "UNSUPPORTED" if worse[1] >= MARGIN["memory"] or less[2] < np.log(least) else "INCONCLUSIVE"
    return r, {"loss of quality": [round(float(v), 4) for v in worse], "times fewer candidates": [round(float(np.exp(v)), 2) for v in less], "units": len(d)}


def claim_needed(runs, seeds=MEM_SEEDS):
    """Taking out one stored computation hurts the tasks that hold its mechanism, and more than the tasks that do not. The LEAST needed one counts in every world."""
    d = []
    for x in worlds(runs, seeds):
        g = {}
        for k, v in x["without"].items():
            if len(v["needs"]) and len(v["needs_not"]):
                g.setdefault(k.split()[0], []).append(numbers(v["needs"], f"{k} needs", len(v["needs"])).mean() - numbers(v["needs_not"], f"{k} needs not", len(v["needs_not"])).mean())
        if not g:
            raise Missing(f"world {x['seed']}: no abstraction could be taken out")
        d.append(min(float(np.mean(v)) for v in g.values()))
    return verdict(d, MARGIN["memory"])


def claim_accumulates(runs, seeds=MEM_SEEDS):
    """32 tasks of experience against 4. After 4 tasks a computation counts as found when it helped once (support 1), which favours the small memory."""
    d = []
    for x in worlds(runs, seeds):
        c = x["curve"]
        if c["4"].get("support") != 1:
            raise Contaminated("the small memory was held to the rule of the large one")
        v = {k: np.mean([numbers(c[k][t], f"{x['seed']} {k} {t}", 24).mean() for t in ("sum2 48", "nest2 48")]) for k in ("4", "32")}
        d.append(v["4"] - v["32"])
    return verdict(d, MARGIN["memory"])


# ---- improvers on ladder worlds (PREREG_LADDER.md). Unit: a world with a ladder of mechanisms of its own.
LADDER_SEEDS, OTHERS = tuple(range(1001, 1009)), ("ancestor", "first", "unrelated", "exhaustive", "conventional")


def ladders(runs, seeds):
    X = [load(runs, f"climbing_{s}") for s in seeds]
    one_version(X, "ladder")
    for s, x in zip(seeds, X, strict=True):
        if x.get("seed") != s:
            raise Contaminated(f"climbing_{s} holds seed {x.get('seed')}")
    if len({json.dumps(x["mechanisms"]) for x in X}) != len(X):
        raise Contaminated("two worlds with the same mechanisms are not independent units")
    return X


@functools.lru_cache(None)
def _recount(store, mechs):
    """How many of the mechanisms (text) are among the stored computations (text): behaves alike on probe rows no record contains. The number in the record is only compared."""
    return sum(any(Y.alike(ast.literal_eval(m), ast.literal_eval(t), 0.95) for t in store) for m in mechs)


def recount(rec, mechs, what):
    """The discoveries of a record, counted again from what was stored (after R000008/F24)."""
    n = _recount(tuple(rec["store"]), tuple(mechs))
    if len(mechs) != 4 or n != rec["found"]:
        raise Contaminated(f"{what}: {rec['found']} discoveries stated, {n} in the store")
    return n / 4


def _found(x, kind, stages, where="lineages"):
    S, W = {s["stage"]: s for s in (x[where][kind]["stages"])}, x["flat_mechanisms" if where == "flat" else "mechanisms"]
    if set(S) != {1, 2, 3, 4}:
        raise Contaminated(f"{x['seed']} {kind}: stages {sorted(S)}")
    return float(np.mean([recount(S[g], W[g - 1], f"{x['seed']} {where} {kind} {g}") for g in stages])), sum(S[g]["candidates"] for g in S)


def claim_descendants(other, stages, flat=False):
    """Share of the mechanisms of the later stages that is found: search with own discoveries minus ``other``. A world in which the other one looked at fewer candidates counts as no difference."""
    def f(runs, seeds=LADDER_SEEDS):
        d = []
        for x in ladders(runs, seeds):
            (a, ca), (b, cb) = [_found(x, k, stages, "flat" if flat else "lineages") for k in ("recursive", other)]
            d.append(a - b if flat or cb >= ca else min(0.0, a - b))
        if flat:                                                                             # equivalence: without reusable parts nothing may be gained
            _, s = verdict(d, 0.0)
            return ("SUPPORTED" if s["high"] < 0.25 else "UNSUPPORTED" if s["low"] >= 0.25 else "INCONCLUSIVE"), s
        return verdict(d, 0.25)
    return f


def claim_learners(others, tasks):
    """Learners with 48 rows that receive the tools of the last generation, against the best of the others in every world; the worst level counts."""
    def f(runs, seeds=LADDER_SEEDS):
        d = []
        for x in ladders(runs, seeds):
            v = []
            for t in tasks:
                own, m = numbers(x["exam"]["recursive"][t]["gain"], f"{x['seed']} {t}", 16), []
                for o in others:
                    if o in x["exam"] and t in x["exam"][o]:
                        g = numbers(x["exam"][o][t]["gain"], f"{x['seed']} {o} {t}", 8)
                        m.append(g.mean() - own[:len(g)].mean())                             # the same first problems
                    elif o != "exhaustive" or not t.startswith("new"):
                        raise Missing(f"{x['seed']}: {o} on {t}")
                v.append(min(m))
            d.append(float(min(v)))
        return verdict(d, MARGIN["memory"])
    return f


def claim_producers(runs, seeds=LADDER_SEEDS):
    """Improvers compared as improvers: the same stage of experience, an empty store. Generation g against generation g - 1 on level g + 1; the smallest step counts in every world."""
    d = []
    for x in ladders(runs, seeds):
        if os.path.exists(os.path.join(runs, f"climbing_matched_{x['seed']}.json")):         # the count of the examination had overwritten that of the improver: replayed (climbing.matched)
            y = load(runs, f"climbing_matched_{x['seed']}")
            if y["seed"] != x["seed"] or set(y["producers"]) != set(x["producers"]) or any(not c["went on"] and any(c[k] != x["producers"][a][k] for k in ("store", "found", "gain"))
                                                                                           or c["went on"] and not c["found"] >= x["producers"][a]["found"] for a, c in y["producers"].items()):
                raise Contaminated(f"{x['seed']}: the replay belongs to another record")
            x["producers"] = y["producers"]
        n = lambda g, h: recount(x["producers"][f"I{g} on level {h}"], x["mechanisms"][h - 1], f"{x['seed']} I{g} level {h}")
        if any(x["producers"][f"I{g} on level {g + 1}"]["candidates"] > x["producers"][f"I{g - 1} on level {g + 1}"]["candidates"] for g in (1, 2, 3)):
            raise Contaminated(f"{x['seed']}: an improver looked at more candidates than the one before it")
        d.append(min(n(g, g + 1) - n(g - 1, g + 1) for g in (1, 2, 3)))
    return verdict(d, 0.25)


# ---- rejecting knowledge that does not apply (PREREG_DOUBT.md). Unit: a ladder world; mean over fresh tasks of levels 2 to 4.
DOUBT = ("level 2", "level 3", "level 4")


def claim_doubt(worse, better, margin=0.1, equal=False):
    """Mean log loss of arm ``worse`` minus that of ``better``; several names: the worst of ``worse`` counts (smallest difference in every world). ``equal``: the whole interval must
    lie below the margin (nothing is lost by using ``worse``)."""
    def f(runs, seeds=LADDER_SEEDS):
        X, d = [load(runs, f"doubting_{s}") for s in seeds], []
        one_version(X, "doubt")
        if len({json.dumps(x["tools"]["right"]) for x in X}) != len(X):
            raise Contaminated("two worlds with the same memory are not independent units")
        for s, x in zip(seeds, X, strict=True):
            if x.get("seed") != s or x["tools"]["right"] == x["tools"]["wrong"]:
                raise Contaminated(f"doubting_{s} holds seed {x.get('seed')} or offers the same memory twice")
            m = lambda a: float(np.mean([numbers(x["arms"][a][c]["gain"], f"{s} {a} {c}", 16).mean() for c in DOUBT]))
            d.append(min(m(a) - m(b) for a in worse for b in better))
        if equal:
            _, r = verdict(d, 0.0)
            return ("SUPPORTED" if r["high"] < margin else "UNSUPPORTED" if r["low"] >= margin else "INCONCLUSIVE"), r
        return verdict(d, margin)
    return f


def claim_trust(runs, seeds=LADDER_SEEDS):
    """Learned trust against the better of tuned thresholds (same rehearsals) and the scrambled search, mean over right and wrong memory."""
    X, d = [load(runs, f"doubting_{s}") for s in seeds], []
    one_version(X, "doubt")
    for s, x in zip(seeds, X, strict=True):
        m = lambda rule: float(np.mean([numbers(x["arms"][f"{a} {rule}"][c]["gain"], f"{s} {a} {rule} {c}", 16).mean() for a in ("right", "wrong") for c in DOUBT]))
        d.append(min(m("tuned broad"), m("null 0")) - m("trust broad"))
    return verdict(d, 0.1)


# ---- improvers that edit their own procedure (PREREG_PROCEDURE.md). Unit: a lineage with practice and examination worlds of its own.
HOME, AWAY, SIZES = ("worlds", "few"), ("flat", "physics", "tables"), {"worlds": 48, "few": 48, "flat": 24, "physics": 24, "tables": 48}


def lineage_of(x, kind, s):
    """The chain of procedures of one lineage, rebuilt from what every generation tried, scored and chose. -> (procedures, candidates looked at up to every generation)"""
    L, I0 = x["lineages"][kind], x["lineages"]["recursive"][0]["procedure"]
    if len(L) != 4 or L[0]["procedure"] != (x["earlier"][-1][-1]["procedure"] if kind == "heir" else I0):
        raise Contaminated(f"{s} {kind}: not three generations from the right ancestor")
    apart = lambda p, q: sum(p[k] != q[k] for k in I0)
    for g in (1, 2, 3):                                                                      # is the arm what its name says? One to three edits of I0 (frozen) or of the survivor (all others)
        now = L[g - 1]["procedure"]
        if any(not 1 <= apart({**now, **q}, I0 if kind == "frozen" else now) <= 3 for q in L[g]["tried"][1:]):
            raise Contaminated(f"{s} {kind} {g}: copies are not edits of the right procedure")
    for g in (1, 2, 3):
        now, k = L[g], L[g]["chosen"]
        if {**L[g - 1]["procedure"], **now["tried"][k]} != now["procedure"] or len(now["tried"]) != len(now["scores"]) or now["tried"][0]:
            raise Contaminated(f"{s} {kind} {g}: the survivor is not the copy that was chosen")
        if kind != "drift" and now["scores"][k] > min(now["scores"]) + 1e-4:
            raise Contaminated(f"{s} {kind} {g}: not the best copy survived")
    return [q["procedure"] for q in L], np.cumsum([q["candidates"] for q in L]).tolist()


def claim_edits(worse, better, cells, margin=0.1, harmless=False):
    """Mean log loss of learners with procedure ``worse`` minus that of learners with ``better`` ("kind generation" or I0), mean over cells. ``harmless``: ``better`` minus ``worse``,
    largest cell of every lineage, whole interval below the margin."""
    def f(runs, seeds=LADDER_SEEDS):
        X, d, keys, raw, share = [load(runs, f"procedures_{s}") for s in seeds], [], [], [], []
        one_version(X, "edits")
        for s, x in zip(seeds, X, strict=True):
            if x.get("seed") != s:
                raise Contaminated(f"procedures_{s} holds seed {x.get('seed')}")
            cost = {}
            for a in {worse, better} - {"I0"}:
                (kind, g), b = a.split(), x["exam"][a]
                P, spent = lineage_of(x, kind, s)
                cost[a] = spent[int(g)]                                                      # up to the generation that is examined; earlier lives are reported, not matched
                if b["procedure"] != P[int(g)]:
                    raise Contaminated(f"{s}: another procedure was examined as {a}")
                if kind in ("carried", "misled", "heir") and len(x["earlier"]) != 4:
                    raise Contaminated(f"{s}: not four earlier lives")
            keys += [json.dumps([x["lineages"]["recursive"][1]["scores"], x["exam"]["I0"]["worlds"]["gain"]]), json.dumps([q[1:] for q in x["earlier"]])]
            m = lambda a, c: float(numbers(x["exam"][a][c]["gain"], f"{s} {a} {c}", SIZES[c]).mean())
            v = [m(worse, c) - m(better, c) for c in cells]
            d.append(-min(v) if harmless else float(np.mean(v)))
            raw.append(d[-1])
            if worse != "I0" and not harmless:
                share.append(round(cost[worse] / cost[better], 3))
                if share[-1] < 0.8:                                                          # the rival had less computation: its loss says nothing
                    d[-1] = min(0.0, d[-1])
        if len(set(keys)) != len(keys):
            raise Contaminated("one lineage under two seed numbers")
        if harmless:
            _, r = verdict(d, 0.0)
            return ("SUPPORTED" if r["high"] < margin else "UNSUPPORTED" if r["low"] >= margin else "INCONCLUSIVE"), r
        v, r = verdict(d, margin)
        if share:
            q, z = verdict(raw, margin)
            r.update(raw={"mean": z["mean"], "low": z["low"], "high": z["high"]}, computation_of_rival=share)
            if v == "UNSUPPORTED" and q != "UNSUPPORTED":                                    # amendment 1: a missing match can stop a claim, it cannot refute it
                v, r["why"] = "INCONCLUSIVE", "not matched in computation"
        return v, r
    return f


# ---- the same question with 24 fresh lineages (PREREG_EDITS.md). Unit: a lineage; mean of new worlds at 48 and 24 rows.
OWN_SEEDS = tuple(range(2001, 2025))


def claim_own(pairs, margin=0.1):
    """``pairs``: (worse, better) procedures by "kind generation" or I0. All of them must hold (every step of a chain); the weakest one is reported."""
    def f(runs, seeds=OWN_SEEDS):
        X = [load(runs, f"outcomes_{s}") for s in seeds]
        one_version(X, "own outcomes")
        res, spent = [], {}
        for s, x in zip(seeds, X, strict=True):
            if x["seed"] != s or x["copies"] != 6:
                raise Contaminated(f"outcomes_{s}: seed {x['seed']}, {x['copies']} copies")
            chain = {k: lineage_of(x, k, s) for k in x["lineages"]}
            spent[s] = {k: c[1][3] for k, c in chain.items()}
            for a, e in x["exam"].items():
                if a != "I0" and e["procedure"] != chain[a.split()[0]][0][int(a.split()[1])]:
                    raise Contaminated(f"{s}: another procedure was examined as {a}")
            if any(b < a for k in ("frozen", "drift") for a, b in zip(chain["recursive"][1], chain[k][1], strict=True)):
                raise Contaminated(f"{s}: a rival had less computation")
            if x["lineages"]["learned"][1]["tried"] == x["lineages"]["learned"][2]["tried"]:
                raise Contaminated(f"{s}: the same copies in two generations")
        if len({json.dumps([x["lineages"]["recursive"][1]["scores"], x["exam"]["I0"]["worlds"]["gain"]]) for x in X}) != len(X):
            raise Contaminated("one lineage under two seed numbers")
        m = lambda x, a: float(np.mean([numbers(x["exam"][a][c]["gain"], f"{x['seed']} {a} {c}", SIZES[c]).mean() for c in HOME]))
        for worse, better in pairs:
            d, (a, b) = [m(x, worse) - m(x, better) for x in X], (worse.split()[0], better.split()[0])
            raw = verdict(d, margin)
            if a in ("recursive", "fooled") and a != b:                                      # not matched by construction: a rival with less than 80% of the computation cannot lose
                d = [v if spent[x["seed"]][a] >= 0.8 * spent[x["seed"]][b] else min(v, 0.0) for v, x in zip(d, X, strict=True)]
            v, r = verdict(d, margin)
            if v == "UNSUPPORTED" and raw[0] != "UNSUPPORTED":
                v, r["why"] = "INCONCLUSIVE", "not matched in computation"
            res.append((v, r | {"raw": raw[1]["mean"]}, f"{worse} - {better}"))
        order = ("UNSUPPORTED", "INCONCLUSIVE", "SUPPORTED")
        v, r, name = min(res, key=lambda q: (order.index(q[0]), q[1]["mean"]))
        return v, r | {**({"weakest": name, "all": {n: [q["mean"], q["low"], q["high"]] for _, q, n in res}} if len(res) > 1 else {})}
    return f


def edits_seen(x, s):
    """All random edits of the lineages that know nothing of earlier lives: [(parent, copy, what it brought, generation)]."""
    T = {}
    for k in ("recursive", "frozen", "drift"):
        lineage_of(x, k, s)
        for g, (a, b) in enumerate(zip(x["lineages"][k], x["lineages"][k][1:])):
            for q, v in zip(b["tried"][1:], b["scores"][1:]):
                q = {**(a["procedure"]), **q}
                T[(g, repr(sorted(a["procedure"].items())), repr(sorted(q.items())))] = (a["procedure"], q, v - b["scores"][0], g)
    return list(T.values())


def nearest(x, s):
    """The simplest use of earlier lives: an edit is good if it brings a procedure closer to the nearest one an earlier life ended with. No outcome of any edit is needed. -> rank correlation"""
    from scipy.stats import spearmanr

    from . import procedure as P
    E = edits_seen(x, s)
    A, B = (np.stack([P.where(e[k]) for e in E]) for k in (0, 1))
    Z = np.stack([P.where(L[-1]["procedure"]) for L in x["earlier"]])
    far = lambda Q: np.linalg.norm(Q[:, None] - Z[None], axis=2).min(1)
    c = spearmanr(far(B) - far(A), [e[2] for e in E])[0]
    return float(c) if np.isfinite(c) else 0.0


@functools.lru_cache(64)
def _foresight(text, s, twins=20):
    """Can outcomes of the earlier lives tell which RANDOM edits (made by lineages that do not know them) help in a world never met? -> (rank correlation with what these edits brought,
    the same with outcomes exchanged among the copies of a generation, mean of ``twins`` exchanges, number of edits)"""
    from scipy.stats import spearmanr

    from . import procedure as P
    from . import sources as S
    x = json.loads(text)
    T, H = edits_seen(x, s), P.history(x["earlier"])
    y, Q = np.array([v[2] for v in T]), tuple(np.stack([P.where(v[i]) for v in T]) for i in (0, 1))
    if len(y) < 20 or len(H) != 12:
        raise Contaminated(f"{s}: {len(y)} edits and {len(H)} earlier generations")
    r, out = S.rng("foresight", s), []
    for t in range(twins + 1):
        rows = [(a, b, block[j][2]) for block in H for (a, b, _), j in zip(block, r.permutation(len(block)) if t else range(len(block)), strict=True)]
        e = P.Experience(rows)
        R, (_, l, v, _, w) = e.fit()
        c = spearmanr(e.cov(Q, R, l, v) @ w, y)[0]
        out.append(0.0 if not np.isfinite(c) else float(c))                                  # says the same about every edit: knows nothing
    return out[0], float(np.mean(out[1:])), len(y)


def claim_foresight(runs, seeds=LADDER_SEEDS, margin=0.1, rival=False):
    """``rival``: against ``nearest`` instead of against exchanged outcomes."""
    X, d = [load(runs, f"procedures_{s}") for s in seeds], []
    one_version(X, "edits")
    if len({json.dumps(x["earlier"]) for x in X}) != len(X):
        raise Contaminated("one set of earlier lives under two seed numbers")
    for s, x in zip(seeds, X, strict=True):
        if x.get("seed") != s:
            raise Contaminated(f"procedures_{s} holds seed {x.get('seed')}")
        a, b, _ = _foresight(json.dumps({k: x[k] for k in ("lineages", "earlier")}), s)
        d.append(min(a, a - (max(0.0, nearest(x, s)) if rival else b)))                      # better than false outcomes (or the rival) AND better than nothing
    return verdict(d, margin)


def claim_beyond(runs, seeds=LADDER_SEEDS):
    """Outcomes of single edits tell more than the places where earlier lives ended."""
    return claim_foresight(runs, seeds, rival=True)


# ---- delayed value of an experiment (PREREG_CREDIT.md). Unit: training seed; every seed has 600 problems of its own.
CREDIT_SEEDS, RULE = (1, 2, 3, 4, 5, 6), "7"


def _twins(runs, arm, s):
    x = load(runs, f"twins_{arm}_{s}")
    if x.get("arm") != arm or x.get("seed") != s or x["train"]["rounds"] != 250:
        raise Contaminated(f"twins {arm} {s}: another arm, seed or length")
    return {"print": json.dumps(x["trained"]["learned"]["per_problem"])} | {k: float(numbers(x["trained"][k]["per_problem"], f"twins {arm} {s} {k}", 600).mean()) for k in ("learned", "explorer", "myopic_exact", "fixed_peek")}


def claim_credit(kind):
    def f(runs, seeds=CREDIT_SEEDS):
        arms = {"plan": ("full",), "careful": ("noclue",), "horizon": ("full", "myopic"), "roles": ("noclue", "old"), "outcomes": ("full", "shuffled")}[kind]
        name = lambda a: "noclue" if a == "old" else a + RULE
        one_version([load(runs, f"twins_{name(a)}_{s}") for a in arms for s in seeds], "credit")
        d = []
        for s in seeds:
            x = {a: _twins(runs, name(a), s) for a in arms}
            if kind == "plan":                                                               # better than the best plan that looks one step ahead, exact knowledge of immediate values included
                d.append(min(x["full"]["myopic_exact"], x["full"]["fixed_peek"]) - x["full"]["learned"])
            elif kind in ("horizon", "outcomes"):
                d.append(x["myopic" if kind == "horizon" else "shuffled"]["learned"] - x["full"]["learned"])
            elif kind == "roles":                                                            # one head for both jobs: the rule this one replaced
                d.append(x["old"]["learned"] - x["noclue"]["learned"])
            else:                                                                            # loss above the best safe plan when the sign is missing
                d.append(x["noclue"]["learned"] - x["noclue"]["fixed_peek"])
        if any(len({_twins(runs, name(a), s)["print"] for s in seeds}) != len(seeds) for a in arms):
            raise Contaminated("one run under two seed numbers")
        if kind == "careful":                                                                # equivalence: the whole interval must stay below the margin
            _, s = verdict(d, 0.0)
            return ("SUPPORTED" if s["high"] < MARGIN["gamble"] else "UNSUPPORTED" if s["low"] >= MARGIN["gamble"] else "INCONCLUSIVE"), s
        return verdict(d, MARGIN["delayed"])
    return f


# ---- the same problem after the diagnosis of V36: a policy that multiplies action and situation (PREREG_BOUND.md)
BOUND_SEEDS = tuple(range(11, 19))
BOUND_ARMS = {"plan": ("bound7",), "sums": ("bound7", "full7"), "size": ("bound7", "summed7"), "horizon": ("bound7", "myopicbound7"), "outcomes": ("bound7", "shuffledbound7"), "careful": ("nocluebound7",)}


def claim_bound(kind):
    def f(runs, seeds=BOUND_SEEDS):
        arms = BOUND_ARMS[kind]
        raw = {(a, s): load(runs, f"twins_{a}_{s}") for a in arms for s in seeds}
        one_version(list(raw.values()), "bound")
        x = {(a, s): _twins(runs, a, s) for a in arms for s in seeds}
        if len({v["print"] for v in x.values()}) != len(x) or len({r["weights"] for r in raw.values()}) != len(raw):
            raise Contaminated("one run under two names")
        size = {a: {raw[a, s]["params"] for s in seeds} for a in arms}
        if any(len(v) != 1 for v in size.values()) or (kind == "size" and size["bound7"] != size["summed7"]) or (kind == "sums" and size["bound7"] == size["full7"]):
            raise Contaminated("networks of another size than registered")
        me = [x[arms[0], s] for s in seeds]
        if kind == "careful":
            _, n = verdict([v["learned"] - v["fixed_peek"] for v in me], 0.0)
            return ("SUPPORTED" if n["high"] < MARGIN["gamble"] else "UNSUPPORTED" if n["low"] >= MARGIN["gamble"] else "INCONCLUSIVE"), n
        return verdict([(min(v["myopic_exact"], v["fixed_peek"]) if kind == "plan" else x[arms[1], s]["learned"]) - v["learned"] for v, s in zip(me, seeds, strict=True)], MARGIN["delayed"])
    return f


# ---- operations made by the learner itself (PREREG_FORMS.md). Unit: a world with hidden functions, tasks and exam problems of its own.
FORMS_SEEDS, FORMS_LEVELS, FORMS_EACH = (1001, 1002, 1003, 1004, 1005, 1006), ("level 1", "level 2", "level 3"), 24
RIVALS = ("keep", "foreign", "surface", "conventional", "network", "flat")
FORMS_ALL = (*RIVALS, "build", "fresh", "parts", "true")


def forms(runs, seeds, flat=False):
    ds = [load(runs, f"forming_pool_{'flat_' if flat else ''}{s}") for s in seeds]
    one_version(ds, "forms")
    for d, s in zip(ds, seeds, strict=True):
        if d["seed"] != s or d["flat"] != flat or d["count"] != 36 or d["tasks"] != 140:
            raise Contaminated(f"forms {s}: record of world {d['seed']}, flat {d['flat']}, {d['tasks']} tasks")
        # results or memories of one learner under two names (R000013/F38). Honest twins exist among frozen learners that learned nothing, so only arms that must differ are compared.
        # Where nothing is reused, a learner that may build finds nothing to build with and lives the life of ``keep`` step by step: there, and only if both lives held as many computations every evening, the two may answer alike (PREREG_FORMS, change 12)
        idle = flat and [x["programs"] for x in d["lives"]["build"]] == [x["programs"] for x in d["lives"]["keep"]]
        arms = [json.dumps(e, sort_keys=True) for a, e in d["exam"].items() if a in FORMS_ALL and np.any(list(e.values())) and not (idle and a == "keep")]
        # the last evening IS the finished learner (``forming.py`` stores the same snapshot twice), so there equality is required; until 2026-12-30 06:35 this honest identity was refused in every real record (PREREG_FORMS, change 11)
        kept = dict(d["memories"])
        evenings = sorted((a for a in kept if a.startswith("day ")), key=lambda a: int(a[4:]))
        if evenings and kept.pop(evenings[-1]) != kept["build"]:
            raise Contaminated(f"forms {s}: the learner examined is not the one of its last evening")
        if len(set(arms)) != len(arms) or len(set(kept.values())) != len(kept):
            raise Contaminated(f"forms {s}: one learner under two names")
        if set(replayed(runs, f"forming_pool_{'flat_' if flat else ''}{s}")["arms"]) != set(d["memories"]):
            raise Contaminated(f"forms {s}: not every memory was examined again")
    if len({json.dumps(d["exam"]["true"], sort_keys=True) for d in ds}) != len(seeds):
        raise Contaminated("one world under two numbers")
    return ds


def _gain(x, arm, cells, rows="48"):
    """Mean log loss of an arm over cells, from the single problems."""
    if arm not in x["exam"]:
        raise Missing(f"{x['seed']}: {arm}")
    return float(np.mean([numbers(x["exam"][arm][f"{c} {rows}"], f"{x['seed']} {arm} {c}", FORMS_EACH).mean() for c in cells]))


def _evening(x, d):
    """The learner frozen after day ``d``; a life that ended earlier leaves its last learner, so a learner that stops is judged, not excused."""
    days = sorted(int(a.split()[1]) for a in x["exam"] if a.startswith("day "))
    if not days or days != list(range(len(days))) or len(days) != len(x["lives"]["build"]):
        raise Missing(f"{x['seed']}: evenings {days}")
    return f"day {min(d, days[-1])}"


def _learns(x, who, level):
    """Loss after learning new functions from 8 and from 16 tasks, averaged."""
    return float(np.mean([numbers(x["further"][f"{who}, level {level}, {n} tasks"]["gain"], f"{x['seed']} further {who} {level}", FORMS_EACH).mean() for n in (8, 16)]))


def claim_forms(kind):
    def equal(d, able, note):
        """Not worse by the margin; means something only if the same measure can differ (V21)."""
        _, s = verdict(d, 0.0)
        sure = verdict(able, MARGIN["memory"])
        return ("UNSUPPORTED" if s["low"] >= MARGIN["memory"] else "SUPPORTED" if s["high"] < MARGIN["memory"] and sure[0] == "SUPPORTED" else "INCONCLUSIVE"), s | {note: sure[1]["mean"]}

    def f(runs, seeds=FORMS_SEEDS):
        X = forms(runs, seeds)
        lead = lambda x: _gain(x, "keep", FORMS_LEVELS[1:]) - _gain(x, "build", FORMS_LEVELS[1:])
        if kind == "no reuse":                                                               # negative control: worlds in which nothing found earlier can help
            return equal([lead(x) for x in forms(runs, seeds, flat=True)], [lead(x) for x in X], "with reuse")
        if kind == "harmless":                                                               # new functions of plain inputs: nothing earlier helps, it must not hurt
            return equal([_learns(x, "last", 1) - _learns(x, "nothing", 1) for x in X], [-_learns(x, "nothing", 1) for x in X], "gain without experience")
        if kind == "restraint":                                                              # tasks nobody can solve with what there is: doing nothing scores 0
            _, s = verdict([_gain(x, "build", FORMS_LEVELS[1:]) for x in forms(runs, seeds, flat=True)], 0.0)
            return ("SUPPORTED" if s["high"] < 0.1 else "UNSUPPORTED" if s["low"] >= 0.1 else "INCONCLUSIVE"), s
        if kind == "again":                                                                  # learning on from what is there, against living through everything again
            z = [(x["further"]["last, level 3, 16 tasks"], x["further"]["again, level 3, 16 tasks"], x["further"]["nothing, level 3, 16 tasks"]) for x in X]
            v = [[numbers(q["gain"], f"{x['seed']} further", FORMS_EACH).mean() for q in t] for x, t in zip(X, z, strict=True)]
            r, s = equal([a - b for a, b, _ in v], [c - b for _, b, c in v], "gain of living again")
            ratio = verdict([math.log(b["cpu_s"] / a["cpu_s"]) for a, b, _ in z], math.log(5))[1]
            return ("SUPPORTED" if r == "SUPPORTED" and ratio["low"] > math.log(5) else "UNSUPPORTED" if r == "UNSUPPORTED" or ratio["high"] < math.log(5) else "INCONCLUSIVE"), s | {"times cheaper": round(math.exp(ratio["mean"]), 1)}
        d = []
        for x in X:
            if kind in ("levels", "combinations"):                                           # against the best rival of this world, on the cell where the lead is smallest
                cells = FORMS_LEVELS[1:] if kind == "levels" else ("new 2", "new 3")
                d.append(min(_gain(x, r, [c]) - _gain(x, "build", [c]) for c in cells for r in RIVALS))
            elif kind == "days":                                                             # every evening on the level that day opens, same problems for both learners; the smallest step counts
                g = ["surface", *[_evening(x, k) for k in range(3)]]
                d.append(min(min(_gain(x, a, [c]), 0.0) - _gain(x, b, [c]) for a, b, c in zip(g, g[1:], FORMS_LEVELS)))      # harm done the evening before is no progress today
            elif kind == "learning":                                                         # frozen learners learn NEW functions from the same few tasks; both steps must be there
                d.append(min(_learns(x, "nothing", 2) - _learns(x, "day 0", 2), _learns(x, "day 0", 3) - _learns(x, "day 1", 3)))
            elif kind == "later":
                d.append(_learns(x, "day 1", 3) - _learns(x, "last", 3))
            elif kind == "features":                                                         # the same stored computations with a free surface on top instead of own operations
                c = ("level 2", "level 3", "new 2", "new 3")
                d.append(_gain(x, "parts", c) - _gain(x, "build", c))
            elif kind == "revision":
                c = (*FORMS_LEVELS, "new 2", "new 3")
                d.append(_gain(x, "fresh", c) - _gain(x, "build", c))
        return verdict(d, 0.1 if kind in ("revision", "later") else MARGIN["memory"])
    return f


def claim_silence(runs, seeds=FORMS_SEEDS):
    """Nothing is made of nothing: tasks without a function (8 per world), with exchanged answers (16) and with a function that never comes back (8) are not explained by operations that count
    as found. Three rates, each with its one-sided 95% bound."""
    from scipy import stats
    X = forms(runs, seeds)
    k = [sum(x["lives"]["build"][-1]["explained_by_kind"][q] for x in X) for q in ("-1", "-2", "0")]
    n = [q * len(X) for q in (8, 16, 8)]
    high = [float(stats.beta.ppf(0.95, a + 1, b - a)) if a < b else 1.0 for a, b in zip(k, n, strict=True)]
    return ("SUPPORTED" if high[0] < 0.15 and high[1] < 0.08 and high[2] < 0.15 else "UNSUPPORTED"), {"explained": k, "tasks": n, "high": [round(h, 4) for h in high], "units": len(seeds)}


# ---- learned expectations about unknown functions (PREREG_EXPECT.md). Unit: a seed with four domains of its own (wavelengths, directions), averaged.
GUESS_SEEDS, GUESS_DOMAINS, GUESS_ROWS, GUESS_EACH = tuple(range(1001, 1013)), ("waves", "rings", "plaids", "stripes"), ("24", "48", "96"), 48
GUESS_ARMS = {False: ("given", "alone", "chosen", "learned 8", "learned 32", "learned 128", "both", "other", "broad", "exchanged", "true"), True: ("generation 1", "generation 2", "longer", "half", "stranger", "told")}


def guesses(runs, s, name, thin):
    """Log loss of every arm in one domain, averaged over new tasks and numbers of rows"""
    x = load(runs, f"priors_{'thin_' if thin else ''}{name}_{s}")
    if (x["seed"], x["domain"], x["each"], x["amount"], x["rows"]) != (s, name, GUESS_EACH, *((512, 16) if thin else (128, 48))):
        raise Contaminated(f"expectations {name} {s}: a record of another experiment")
    if any(a not in x["exam"] for a in GUESS_ARMS[thin]):
        raise Missing(f"expectations {name} {s}: arms are missing")
    own = [x["guesses"][a] for a in GUESS_ARMS[thin] if a != "told"]                         # generations 2 and 3 may honestly agree, a perfect reader with ``told``; the others may not
    if len(set(own)) != len(own):
        raise Contaminated(f"expectations {name} {s}: one learner under two names")
    return x, {a: float(np.mean([numbers(e[n], f"expectations {name} {s} {a} {n}", GUESS_EACH).mean() for n in GUESS_ROWS])) for a, e in x["exam"].items()}


def _expectations(runs, seeds, domains, thin):
    X = [[guesses(runs, s, d, thin) for d in domains] for s in seeds]
    one_version([x for q in X for x, _ in q], "expectations")
    first = [json.dumps(x["exam"]["generation 1" if thin else "given"], sort_keys=True) for q in X for x, _ in q]
    if len(set(first)) != len(first):
        raise Contaminated("one domain under two names")
    return [{a: float(np.mean([v[a] for _, v in q])) for a in q[0][1]} for q in X]


def claim_guess(worse, better, margin, domains=GUESS_DOMAINS, thin=False, equal=None):
    """``equal``: the better arm must not be worse than ``worse`` by the margin, and the arm named here must show that harm of that size can be seen"""
    def f(runs, seeds=GUESS_SEEDS):
        X = _expectations(runs, seeds, domains, thin)
        if equal:
            _, s = verdict([max(x[a] for a in worse) - x[better] for x in X], 0.0)
            able = verdict([x[equal] - x[better] for x in X], margin)
            return ("UNSUPPORTED" if s["low"] >= margin else "SUPPORTED" if s["high"] < margin and able[0] == "SUPPORTED" else "INCONCLUSIVE"), s | {"harm of a wrong one": able[1]["mean"]}
        return verdict([min(x[a] for a in worse) - x[better] for x in X], margin)
    return f


def claim_guess_steps(arms, margin):
    """The smallest step of the chain must be a gain"""
    return lambda runs, seeds=GUESS_SEEDS: verdict([min(x[a] - x[b] for a, b in zip(arms, arms[1:])) for x in _expectations(runs, seeds, GUESS_DOMAINS, False)], margin)


# ---- learned expectations put to work: discoveries the ancestor cannot make (PREREG_GROW.md). Unit: a seed with four domains, averaged.
GROW_SEEDS, GROW_ARMS, GROW_EACH = tuple(range(1001, 1007)), ("given", "second", "chosen", "other", "exchanged"), 24
GROW_EXAM = tuple(f"level {g} {n}" for g in (1, 2, 3) for n in (32, 64))


def grown(runs, s, name):
    """-> {arm: (share of the 12 hidden functions found, mean log loss on new tasks of all levels)}"""
    x = load(runs, f"growing_{name}_{s}")
    if (x["seed"], x["domain"], x["rows"], x["youth"], x["days"]) != (s, name, 32, 256, 5):
        raise Contaminated(f"growing {name} {s}: a record of another experiment")
    if any(a not in x["arms"] for a in GROW_ARMS):
        raise Missing(f"growing {name} {s}: arms are missing")
    A = x["arms"]
    if len({A[a]["guess"] for a in GROW_ARMS}) != len(GROW_ARMS) or A["given"]["guess"] != "given":
        raise Contaminated(f"growing {name} {s}: one learner under two names")
    out = {}
    for a in GROW_ARMS:
        f = A[a]["evenings"][-1]["found"]
        if [len(q) for q in f] != [4, 4, 4]:
            raise Contaminated(f"growing {name} {s} {a}: twelve hidden functions expected")
        out[a] = float(np.mean([v > 0.9 for q in f for v in q])), float(np.mean([numbers(A[a]["exam"][c], f"growing {name} {s} {a} {c}", GROW_EACH).mean() for c in GROW_EXAM]))
    return x, out


def claim_grow(kind, rival, margin):
    """``kind`` found: share of the hidden functions (more is better); solve: loss on new tasks (less is better)"""
    def f(runs, seeds=GROW_SEEDS):
        X = [[grown(runs, s, d) for d in GUESS_DOMAINS] for s in seeds]
        one_version([x for q in X for x, _ in q], "growing")
        first = [json.dumps(x["exam_true"], sort_keys=True) for q in X for x, _ in q]
        if len(set(first)) != len(first):
            raise Contaminated("one domain under two names")
        i = 0 if kind == "found" else 1
        return verdict([float(np.mean([(v["second"][i] - v[rival][i]) * (1 if i == 0 else -1) for _, v in q])) for q in X], margin)
    return f


# ---- investigations of real network training (PREREG_TRIALS.md). Units: 12 youths with their own targets, and the targets of the examination averaged over youths; a claim needs both.
TRY_SEEDS, TRY_AWAY, TRY_MARKS = tuple(range(1001, 1013)), {"table": 40, "digits": 24, "sequence": 24}, ("0", "1", "2", "4", "8", "16")
TRY_ARMS = {"own": 2304, "own small": 768, "random": 2304, "frozen": 2304, "exchanged": 2304, "own, adapting": 2304, "elimination": 2304, "everything": 36864}
TRY_NONE = ("no experience: random", "no experience: usual list", "no experience: Gaussian process")


def tried(runs, seeds):
    """-> {arm: [youths, targets]} mean regret after 1, 2, 4 and 8 experiments on targets of unfamiliar kinds; and the kind of every target"""
    X, out = [load(runs, f"tryouts_{s}") for s in seeds], {a: [] for a in (*TRY_ARMS, *TRY_NONE)}
    one_version(X, "tryouts")
    if len({json.dumps([x["exam"], x["exam_seed"]], sort_keys=True) for x in X}) != 1 or X[0]["exam_seed"] != 2000 or any(X[0]["exam"].get(k, {}).get("targets") != n for k, n in TRY_AWAY.items()):
        raise Contaminated("tryouts: another examination than registered, or not the same for all")
    if len({x["youth"] for x in X}) != len(X) or [x["seed"] for x in X] != list(seeds):
        raise Contaminated("tryouts: one youth under two names")
    for x in X:
        if any(x["trainings"].get(a, 0) > n or x["trainings"].get(a, 0) < 0.9 * n for a, n in TRY_ARMS.items()):
            raise Contaminated("tryouts: experience of another size than registered")
        if len({json.dumps(p) for p in x["plans"].values()}) != len(x["plans"]) or not set(TRY_ARMS) - {"own, adapting"} <= set(x["plans"]):
            raise Contaminated("tryouts: a plan is missing or stands under two names")
        for a in out:
            if a not in x["arms"]:
                raise Missing(f"tryouts: no arm {a}")
            out[a].append(np.concatenate([np.mean([numbers(x["arms"][a][k][m], f"tryouts {a} {k} {m}", n) for m in ("1", "2", "4", "8")], 0) for k, n in TRY_AWAY.items()]))
            if len(out[a][-1]) != sum(TRY_AWAY.values()) or (out[a][-1] < 0).any():
                raise Contaminated(f"tryouts {a}: another set of targets, or better than the best rule")
    return {a: np.array(v) for a, v in out.items()}, np.concatenate([[k] * n for k, n in TRY_AWAY.items()])


def claim_tryouts(rivals, arm, margin, equal=False):
    """Every kind of network counts the same. The rival is the best of ``rivals`` on average. ``equal``: ``arm`` is not worse than the rival by ``margin`` or more"""
    def f(runs, seeds=TRY_SEEDS):
        V, kind = tried(runs, seeds)
        w = np.array([len(kind) / (len(TRY_AWAY) * (kind == k).sum()) for k in kind])          # weights with mean one: kinds with fewer targets are not outvoted
        rival = min(rivals, key=lambda a: float((V[a] * w).mean()))
        d = (V[rival] - V[arm]) * w
        res = [verdict(v, margin) for v in (d.mean(1), d.mean(0))]
        n = {"mean": res[0][1]["mean"], "rival": rival, "over_youths": {k: v for k, v in res[0][1].items() if k != "mean"}, "over_targets": {k: res[1][1][k] for k in ("mean", "low", "high", "units")},
             "by_kind": {k: round(float((V[rival] - V[arm])[:, kind == k].mean()), 4) for k in TRY_AWAY}}
        if equal:
            low, high = [q["low"] for _, q in res], [q["high"] for _, q in res]
            return ("SUPPORTED" if min(low) > -margin else "UNSUPPORTED" if min(high) <= -margin else "INCONCLUSIVE"), n
        r = {a for a, _ in res}
        return ("SUPPORTED" if r == {"SUPPORTED"} else "UNSUPPORTED" if "UNSUPPORTED" in r else "INCONCLUSIVE"), n
    return f


# ---- generations of experimenters on real training (PREREG_HEIRS.md). Units: 12 youths, and the 88 targets of the examination; a claim needs both.
HEIR_SEEDS, HEIR_ARMS, HEIR_SET = tuple(range(1101, 1113)), ("random choice", "frozen ancestor", "descendant", "equal ancestor", "random experience", "told"), {"orders": 40, "exam_seed": 2000, "parts": 4, "tries": 16}


def heirs(runs, seeds=HEIR_SEEDS):
    """-> {chooser: [youths, generations 1 to 3, targets]}, kind of every target"""
    X = [load(runs, f"heirs_{s}") for s in seeds]
    one_version(X, "heirs")
    for x, s in zip(X, seeds, strict=True):
        if x["seed"] != s or any(x[k] != v for k, v in HEIR_SET.items()) or {k: v["targets"] for k, v in x["exam"].items()} != TRY_AWAY:
            raise Contaminated(f"heirs {s}: not the registered experiment")
    if len({json.dumps(x["exam"], sort_keys=True) for x in X}) != 1 or len({x["youth"] for x in X}) != len(X):
        raise Contaminated("heirs: another examination, or one youth under two names")
    out = {}
    for w in HEIR_ARMS:
        if any(w not in x["regret"] or set(x["regret"][w]) != {"1", "2", "3"} for x in X):
            raise Missing(f"heirs: no complete line of {w}")
        out[w] = np.array([[np.concatenate([numbers(x["regret"][w][g][k], f"heirs {w} {g} {k}", n) for k, n in TRY_AWAY.items()]) for g in "123"] for x in X])
        if out[w].shape[2] != sum(TRY_AWAY.values()) or (out[w] < 0).any():
            raise Contaminated(f"heirs {w}: another set of targets, or better than the best rule")
    if len({v.tobytes() for v in out.values()}) != len(out):
        raise Contaminated("heirs: one chooser under two names")
    return out, np.concatenate([[k] * n for k, n in TRY_AWAY.items()])


def claim_heirs(steps, margin):
    """``steps``: [((worse, generation), (better, generation)), ...]; every one of them has to hold over youths and over targets, every kind of network counts the same."""
    def f(runs):
        D, kind = heirs(runs)
        w = np.array([len(kind) / (len(TRY_AWAY) * (kind == k).sum()) for k in kind])
        res = []
        for (a, i), (b, j) in steps:
            d = (D[a][:, i - 1] - D[b][:, j - 1]) * w
            res.append([verdict(v, margin) for v in (d.mean(1), d.mean(0))])
        r, low = [q for x in res for q, _ in x], min(res, key=lambda x: x[0][1]["mean"])
        n = {"mean": low[0][1]["mean"], "over_youths": {k: v for k, v in low[0][1].items() if k != "mean"}, "over_targets": {k: low[1][1][k] for k in ("mean", "low", "high", "units")},
             "choosers": {a: np.round((v * w).mean((0, 2)), 4).tolist() for a, v in D.items()}}
        return ("SUPPORTED" if set(r) == {"SUPPORTED"} else "UNSUPPORTED" if "UNSUPPORTED" in r else "INCONCLUSIVE"), n
    return f


# ---- a third level of learning: new kinds of domains after a life in others (PREREG_FAMILIES.md). Unit: a seed (a life of its own and one new domain of every kind).
FAM_SEEDS, FAM_EACH, FAM_FEW = tuple(range(1001, 1009)), 48, ("1", "2", "4", "8")
FAM_ARMS = {**dict.fromkeys(("scratch", "average", "mixture", "one of each kind", "false lives", "usual kernels"), ("0", "1", "2", "4", "8", "16", "64")), "chosen kernel": FAM_FEW, "alone": ("any",), "true": ("any",)}


def families(runs, seeds=FAM_SEEDS):
    """-> {arm: {tasks seen: [seeds, kinds]}} mean log loss on new tasks of 24, 48 and 96 rows"""
    X = [[load(runs, f"families_{k}_{s}") for k in GUESS_DOMAINS] for s in seeds]
    one_version([x for q in X for x in q], "families")
    lives = []
    for q, s in zip(X, seeds, strict=True):
        for x, k in zip(q, GUESS_DOMAINS, strict=True):
            old = [n.split()[0] for n in x["names"]]
            if (x["seed"], x["kind"], x["each"], x["lives"], x["seen"]) != (s, k, FAM_EACH, 12, [0, 1, 2, 4, 8, 16, 64]):
                raise Contaminated(f"families {k} {s}: not the registered experiment")
            if k in old or sorted(set(old)) != sorted({*GUESS_DOMAINS, "smooth"} - {k}) or len(old) != 48:
                raise Contaminated(f"families {k} {s}: the new kind was among the old domains, or a kind is missing")
            if len(set(x["life"].values())) != 3:
                raise Contaminated(f"families {k} {s}: one life under two names")
            lives.append(x["life"]["true"])
    if len(set(lives)) != len(lives):
        raise Contaminated("families: one life under two seeds or kinds")
    out = {a: {t: np.array([[np.mean([numbers(x["exam"][a][t][n], f"families {x['kind']} {x['seed']} {a} {t} {n}", FAM_EACH).mean() for n in ("24", "48", "96")]) for x in q] for q in X]) for t in T} for a, T in FAM_ARMS.items()}
    if len({np.concatenate(list(v.values())).tobytes() for v in out.values()}) != len(out):
        raise Contaminated("families: one arm under two names")
    return out


def claim_families(worse, better, margin, at=(FAM_FEW, FAM_FEW), within=False):
    """``worse`` may be several rivals: the one that is best on this very examination counts. ``within``: ``worse`` must not lead by as much as the margin."""
    def f(runs):
        D = families(runs)
        m = lambda a, T: np.mean([D[a][t if t in D[a] else "any"] for t in T], 0)            # [seeds, kinds]
        a = min(worse, key=lambda a: m(a, at[0]).mean())
        d = m(a, at[0]) - m(better, at[1])
        r, n = verdict((-d if within else d).mean(1), margin)
        n |= {"rival": a, "kinds": dict(zip(GUESS_DOMAINS, np.round(d.mean(0), 4).tolist(), strict=True))}
        return (("UNSUPPORTED" if n["low"] >= margin else "SUPPORTED" if n["high"] < margin else "INCONCLUSIVE") if within else r), n
    return f


# ---- networks written by a network (PREREG_SPEC.md). Units: training seeds of the writer, and sources of problems (a real table, a family of mechanisms); a claim needs both.
SPEC_SEEDS, SPEC_BLIND, SPEC_SALTS, SPEC_KINDS, SPEC_EACH = (1, 2, 3, 4), (1, 2), (1001, 1002, 1003), ("tables", "mech", "newmech"), 128
SPEC_STEPS, SPEC_USE = 3000, {"8": "own_4", "32": "own_8"}                                    # updates of the written networks, chosen on salt 0
SPEC_CONV = ("logistic", "forest", "boosting", "neighbours", "process", "network")


def in_order(runs, first, then):
    """Did ``then`` start only after ``first`` had ended? While a network trains, unfinished states lie under its final name (R000027/F72), so a finished record of the training alone does not say
    that its examination read the finished network. From the runner's list of starts and the lengths of the finished jobs."""
    import calendar
    import time
    p = os.path.join(runs, "attempts.jsonl")
    A = [json.loads(q) for q in open(p)] if os.path.exists(p) else []
    at = lambda j: [calendar.timegm(time.strptime(a["at"], "%Y-%m-%dT%H:%M:%SZ")) for a in A if a["job"] == j]
    if not at(first) or not at(then):
        raise Contaminated(f"{then}: no start of it or of {first} is on record")
    if at(then)[-1] + 1 < at(first)[-1] + load(runs, "done_" + first)["seconds"]:
        raise Contaminated(f"{then} started before {first} had ended")


def written(runs, n, kind):
    """-> {"own": [seeds, problems], "blind": [seeds, problems] with its best number of updates in hindsight, every conventional learner: [problems]}, sources, processor time per problem"""
    com = load(runs, "spec_common")
    pairs = {k: v for k, v in com.items() if " " in k}
    if len(pairs) < 66 or any(v["problems"] for v in pairs.values()) or any(com["within"].values()):
        raise Contaminated("written: problems in common between examinations, or not counted")
    if (kind, n) not in {(k, m) for k in SPEC_KINDS for m in SPEC_USE}:
        raise Missing(f"written: {kind} {n} is not registered")
    out, src, cpu, seen = {}, [], {"own": [], "crowd": []}, []
    for who, seeds in (("flat", SPEC_SEEDS), ("blindflat", SPEC_BLIND)):
        L = []
        for s in seeds:
            t = load(runs, f"train_main.{who}.{s}")
            if t["seed"] != s or t["steps"] != SPEC_STEPS or t["planned"] != SPEC_STEPS or t.get("init") or t["wrong"] or t["cfg"]["core"] != "flat" or t["cfg"]["blind"] != (who == "blindflat"):
                raise Contaminated(f"written: main.{who}.{s} was not trained as registered (R000024/F71)")
            for q in SPEC_SALTS:
                in_order(runs, f"main.{who}.{s}", f"spec.main.{who}.{s}.{q}")
            R = [load(runs, f"spec_main.{who}.{s}_{q}") for q in SPEC_SALTS]
            seen += [(x, x[kind]["content"], q) for x, q in zip(R, SPEC_SALTS, strict=True)]
            K = [SPEC_USE[n]] if who == "flat" else ["own_0", "own_4", "own_8", "own_16"]
            V = {k: np.concatenate([numbers(x[kind][n][k], f"written {who} {s} {k}", SPEC_EACH) for x in R]) for k in K}
            L.append(V[min(V, key=lambda k: V[k].mean())])
            if who == "flat":
                src, cpu["own"] = [u.split("|")[0] for x in R for u in x[kind]["unit"]], cpu["own"] + [x[kind][n]["own_4_cpu_s"] / SPEC_EACH for x in R]
        out["own" if who == "flat" else "blind"] = np.array(L)
        if len({v.tobytes() for v in L}) != len(L):
            raise Contaminated("written: one network under two names")
    c = load(runs, f"crowd_{'mech' if 'mech' in kind else 'tables'}_{n}")
    X, Y = [load(runs, f"cmp_{kind}_{n}_{q}") for q in SPEC_SALTS], [load(runs, f"cmp_crowd_{kind}_{n}_{q}") for q in SPEC_SALTS]
    from .classic import choice
    if {y["chosen"] for y in Y} != {choice(c["members"])}:
        raise Contaminated("written: the examined mixture is not the one chosen on practice problems (R000023/F69)")
    for x, content, q in [*seen, *[(x, x["content"], q) for x, q in zip([*X, *Y], [*SPEC_SALTS] * 2, strict=True)]]:
        if content != com["content"][f"{kind}.{q}"]:
            raise Contaminated("written: the learners did not get the same problems")
    one_version([x for x, _, _ in seen] + X + Y, "written")
    out |= {k: np.concatenate([numbers(x[k], f"{k} {kind} {n}", SPEC_EACH) for x in X]) for k in SPEC_CONV} | {"crowd": np.concatenate([numbers(y["crowd"], "crowd", SPEC_EACH) for y in Y])}
    if any(v.shape[-1] != SPEC_EACH * len(SPEC_SALTS) for v in out.values()):
        raise Contaminated("written: another number of problems than registered")
    bills = [*cpu["own"], *[y["cpu"] / SPEC_EACH for y in Y]]
    if not all(isinstance(v, float) and math.isfinite(v) and v > 0 for v in bills):
        raise Contaminated("written: a bill is missing or not a time")
    return out, np.array(src), {"own": float(np.mean(cpu["own"])), "crowd": float(np.mean([y["cpu"] / SPEC_EACH for y in Y]))}


def claim_written(how, n="8", kinds=SPEC_KINDS, margin=0.01):
    """``how`` better / equal (not worse by ``margin``): against the strongest of seven conventional opponents in hindsight, per kind; blind: against the writer that never sees the evidence."""
    def f(runs):
        by_seed, by_source, names, part = [], [], {}, {}
        for k in kinds:
            D, src, _ = written(runs, n, k)
            names[k] = "blind" if how == "blind" else min((*SPEC_CONV, "crowd"), key=lambda a: float(D[a].mean()))
            rival = D["blind"].mean(0) if how == "blind" else D[names[k]]
            d = rival[None] - D["own"]
            by_seed.append(d.mean(1))
            by_source += [(k, d.mean(0)[src == u].mean()) for u in np.unique(src)]
            part[k] = round(float(d.mean()), 4)
        w = {k: 1 / sum(q == k for q, _ in by_source) for k in kinds}                         # every kind counts the same
        m = np.array([v * w[k] for k, v in by_source]) * len(by_source) / len(kinds)
        res = [verdict(v, margin) for v in (np.mean(by_seed, 0), m)]
        out = {"mean": res[0][1]["mean"], "rival": names, "over_seeds": {k: v for k, v in res[0][1].items() if k != "mean"}, "over_sources": {k: res[1][1][k] for k in ("mean", "low", "high", "units")}, "by_kind": part}
        if how == "equal":
            low, high = [q["low"] for _, q in res], [q["high"] for _, q in res]
            return ("SUPPORTED" if min(low) > -margin else "UNSUPPORTED" if min(high) <= -margin else "INCONCLUSIVE"), out
        r = {a for a, _ in res}
        return ("SUPPORTED" if r == {"SUPPORTED"} else "UNSUPPORTED" if "UNSUPPORTED" in r else "INCONCLUSIVE"), out
    return f


def claim_written_cost(times, n="8", kinds=SPEC_KINDS):
    """Processor time for one new problem: the tuned mixture over writing and four updates; every examination is one measurement."""
    def f(runs):
        r = [np.log(c["crowd"] / c["own"]) for c in (written(runs, n, k)[2] for k in kinds)]
        _, out = verdict(r, np.log(times))
        lo, hi = float(np.exp(out["low"])), float(np.exp(out["high"]))
        return ("SUPPORTED" if lo > times else "UNSUPPORTED" if hi < times else "INCONCLUSIVE"), {"mean": round(float(np.exp(out["mean"])), 1), "low": round(lo, 1), "high": round(hi, 1), "units": len(r)}
    return f


# ---- real purchases of information (PREREG_BUY.md). Units: training seeds, and sources of problems (a real table, a family of mechanisms) averaged over seeds; a claim needs both.
# Problems from one table are not independent of each other (R000012/F37).
BUY_SEEDS, BUY_PARTS, BUY_EACH = (1, 2, 3, 4, 5, 6), ("known", "tables", "mech", "newmech"), 192


def _bought(runs, arm, s):
    """Record of one trained policy -> per plan the losses of the 768 fresh problems."""
    x = load(runs, f"buy_{arm}_confirm_{s}")
    if x["arm"] != arm or x["seed"] != s or x["exam_salt"] != 1:
        raise Contaminated(f"buy {arm} {s}: another run or development problems")
    out = {}
    for who in ("learned", "best_plan", "buy3_blind", "looker"):
        out[who] = np.concatenate([numbers(x["eval"][p][who]["per_problem"], f"buy {arm} {s} {p} {who}", BUY_EACH) for p in BUY_PARTS])
        if len(out[who]) != BUY_EACH * len(BUY_PARTS):
            raise Contaminated(f"buy {arm} {s}: {len(out[who])} problems")
    replayed(runs, f"buy_{arm}_confirm_{s}")
    return x, out


def claim_buy(kind):
    def f(runs, seeds=BUY_SEEDS):
        arms = ("full", kind) if kind in ("myopic", "shuffled") else ("full",)
        R = {(a, s): _bought(runs, a, s) for a in arms for s in seeds}
        one_version([x for x, _ in R.values()], "buy")
        if any(len({json.dumps(x[k], sort_keys=True) for x, _ in R.values()}) != 1 for k in ("inputs", "sources")) or len({x["inputs"][p] for x, _ in R.values() for p in ("train", *BUY_PARTS)}) != 1 + len(BUY_PARTS):
            raise Contaminated("runs read different or repeated tables of measured outcomes")
        src = np.concatenate([[f"{p} {t}" for t in R["full", seeds[0]][0]["sources"][p]] for p in BUY_PARTS])
        if len(src) != BUY_EACH * len(BUY_PARTS):
            raise Contaminated("a problem without a source")
        if len({x["rounds"] for x, _ in R.values()}) != 1 or len({tuple(x["plan"]) for x, _ in R.values()}) != 1:
            raise Contaminated("runs of different length or with different practice")
        if any(len(x["plans"]) < 60 or min(x["plans"], key=x["plans"].get) != str(tuple(x["plan"])) for x, _ in R.values()):      # the strongest opponent must have won its search (R000014/F42)
            raise Contaminated("the best fixed plan is not the winner of the recorded search")
        if len({x["weights"] for x, _ in R.values()}) != len(R) or len({p["learned"].tobytes() for _, p in R.values()}) != len(R):
            raise Contaminated("one policy, or the results of one, under two names")
        if any(x["train"]["rounds"] != x["rounds"] or not x["train"]["branches"] for x, _ in R.values()):
            raise Contaminated("a policy that was not trained as stated")
        own = np.stack([R["full", s][1]["learned"] for s in seeds])
        if kind in arms:
            d = np.stack([R[kind, s][1]["learned"] for s in seeds]) - own
        elif kind == "blind":                                                                # the better of the two plans without trials
            two = [np.stack([R["full", s][1][w] for s in seeds]) for w in ("buy3_blind", "looker")]
            d = min(two, key=lambda v: v.mean()) - own
        else:
            d = np.stack([R["full", s][1]["best_plan"] for s in seeds]) - own
        equal, margin = kind == "equal", 0.005 if kind == "better" else 0.01
        res = [verdict(v, margin) for v in (d.mean(1), [d[:, src == t].mean() for t in sorted(set(src))])]
        n = {"mean": res[0][1]["mean"], "over_seeds": {k: v for k, v in res[0][1].items() if k != "mean"}, "over_sources": {k: res[1][1][k] for k in ("mean", "low", "high", "units")}}
        if equal:                                                                            # not worse by 0.01 or more
            low, high = [s["low"] for _, s in res], [s["high"] for _, s in res]
            return ("SUPPORTED" if min(low) > -margin else "UNSUPPORTED" if min(high) <= -margin else "INCONCLUSIVE"), n
        r = {a for a, _ in res}
        return ("SUPPORTED" if r == {"SUPPORTED"} else "UNSUPPORTED" if "UNSUPPORTED" in r else "INCONCLUSIVE"), n
    return f


# ---- transfer between domains (PREREG_TRANSFER.md). Unit: training seed with practice worlds and held-out tables of its own.
MOVE_SEEDS = (1, 2, 3, 4, 5, 6)


def claim_transfer(worse, better, margin=0.02, equal=False, bare=None):
    """Mean log loss on held-out real tables (32, 64 and 128 rows) of arm ``worse`` minus ``better``; several names in ``worse``: the best of them counts. ``equal``: ``worse`` loses less
    than the margin (whole interval below it). ``bare``: the arm without what is compared; where ``better`` does not beat it, equality says nothing (amendment 1)."""
    def f(runs, seeds=MOVE_SEEDS):
        X, d, e = [load(runs, f"crossing_run_{s}") for s in seeds], [], []
        one_version(X, "transfer")
        for s, x in zip(seeds, X, strict=True):
            if x.get("seed") != s or x.get("key") != 2000 + s:
                raise Contaminated(f"crossing_run_{s}: seed {x.get('seed')}, examination {x.get('key')}")
            m = lambda a: float(np.mean([numbers(x["exam"][a][str(n)]["gain"], f"{s} {a} {n}", 192).mean() for n in (32, 64, 128)]))
            d.append(min(m(a) for a in worse) - m(better))
            e.append(m(bare) - m(better) if bare else 0.0)
        if len({json.dumps(x["exam"]["none 0"]) for x in X}) != len(X):
            raise Contaminated("one run under two seed numbers")
        if equal:
            _, r = verdict(d, 0.0)
            v = "SUPPORTED" if r["high"] < margin else "UNSUPPORTED" if r["low"] >= margin else "INCONCLUSIVE"
            if bare:
                q, z = verdict(e, margin)
                r["yardstick"] = {"mean": z["mean"], "low": z["low"], "high": z["high"]}
                if v == "SUPPORTED" and q != "SUPPORTED":
                    v, r["why"] = "INCONCLUSIVE", "no sensitivity: the yardstick itself brings nothing"
            return v, r
        return verdict(d, margin)
    return f


# ---- judging new computations from few rows (PREREG_BUILDER.md). Unit: training seed with an examination of its own.
JUDGE_SEEDS, FEW = (1, 2, 3, 4, 5, 6), tuple(f"{k} {n}" for k in ("newpairs", "deeper") for n in (16, 32, 64))


def claim_judge(other):
    """A learned judge of candidate computations against ``other``; "conventional": the tuned greedy search over the same computations of one and two operations (PREREG_BUILDER.md, amendment 1)."""
    def f(runs, seeds=JUDGE_SEEDS):
        d, keys = [], set()
        one_version([load(runs, f"building_second_{a}_{s}") for s in seeds for a in {"all", other} - {"conventional"}] + ([load(runs, f"building_strong_{1000 + s}") for s in seeds] if other == "conventional" else []), "judge")
        for s in seeds:
            x = load(runs, f"building_second_all_{s}")
            keys.add(x["key"])
            own = np.mean([numbers(x["exam"][c]["gain"], f"judge {s} {c}", 48).mean() for c in FEW])
            if other == "conventional":
                y = load(runs, f"building_strong_{x['key']}")
                arms = [y["arms"]["two-step loo"]["exam"]]
            else:
                y = load(runs, f"building_second_{other}_{s}")
                if y.get("arm") != other or y["steps"] != x["steps"]:
                    raise Contaminated(f"building_second_{other}_{s} holds {y.get('arm')} with {y['steps']} steps")
                arms = [y["exam"]]
            if y["key"] != x["key"] or x["key"] != 1000 + s or x.get("arm") != "all" or x.get("seed") != s:
                raise Contaminated(f"seed {s}: other problems or another arm")
            d.append(min(np.mean([numbers(e[c]["gain"], f"{other} {s} {c}", 48).mean() for c in FEW]) for e in arms) - own)
        if len(keys) != len(seeds):
            raise Contaminated("seeds share an examination; they are not independent units")
        return verdict(d, MARGIN["judge"])
    return f


MANIFEST = {"research loop: constructed algorithms beat the best fixed rule on unseen targets": claim_loop, "research loop: prior experience transfers to unseen targets": claim_experience, "research loop: observation is needed": claim_observation, "research loop: separate trials pay for themselves": claim_trials,
            "research loop: chosen trials beat random trials": claim_choice, "recursion: descendants improve over generations": claim_lineage_gain, "recursion: evolved editor with its memory beats frozen ancestor without": claim_recursive, "recursion: evolved editor beats frozen ancestor at equal memory": claim_editor,
            "invention: beats random programs at equal evaluations": claim_invention("random", "against chance"), "invention: beats greedy screening at equal validations": claim_invention("screen", "against the strongest conventional search"), "invention: failure information is needed": claim_invention("nofailure", "against architectural bias only"),
            "invention: seeing where the program fails helps": claim_invention("targetonly", "against seeing the task only"), "invention: needs its own failure": claim_invention("shuffled", "against failures of other problems"),
            "improvers: descendants discover what the frozen ancestor cannot": claim_descendants("ancestor", (2, 3, 4)), "improvers: improvement goes on after the first generation": claim_descendants("first", (3, 4)),
            "improvers: need their own ladder's discoveries": claim_descendants("unrelated", (2, 3, 4)), "improvers: nothing to gain without reusable parts": claim_descendants("ancestor", (2, 3, 4), flat=True),
            "improvers: every generation makes better tools from the same experience": claim_producers, "improvers: learners with the last tools beat all others on level 4": claim_learners(OTHERS, ("level 4",)),
            "improvers: tools serve combinations of level 4 never practised": claim_learners(OTHERS, ("new 4",)),
            "beliefs: a memory from another world harms the usual rule": claim_doubt(["wrong fixed 0"], ["none fixed 0"]), "beliefs: scrambled search rejects that memory without experience": claim_doubt(["wrong null 0"], ["none null 0"], equal=True),
            "beliefs: scrambled search still uses the right memory": claim_doubt(["none null 0"], ["right null 0"], 0.3), "beliefs: learned trust is lost after a move": claim_doubt(["wrong trust moved"], ["wrong trust broad", "wrong null 0"]),
            "beliefs: thresholds tuned on experience elsewhere reject it as well": claim_doubt(("wrong tuned broad",), ("none null 0",), equal=True),
            "beliefs: learned trust beats thresholds tuned on the same rehearsals": claim_trust,
            "transfer: practice in other domains helps before short practice on tables": claim_transfer(["none 150"], "others 150"), "transfer: it is worth as much as equally long practice on tables": claim_transfer(["others 1500"], "tables 1500", equal=True, bare="none 1500"),
            "transfer: mixed practice is worth as much as practice on tables alone": claim_transfer(["mixed"], "none 1500", equal=True), "transfer: the lessons must be true": claim_transfer(["misled 150"], "others 150"),
            "transfer: the trained judge beats the best rule without practice": claim_transfer(["conventional", "scrambled"], "tables 1500"),
            "self-editing: the descendant beats its frozen ancestor on new worlds": claim_edits("I0", "recursive 3", HOME), "self-editing: accumulating edits beats as many edits of the ancestor": claim_edits("frozen 3", "recursive 3", HOME),
            "self-editing: choosing by results matters": claim_edits("drift 3", "recursive 3", HOME), "self-editing: learning from the outcomes of its own edits beats blind edits": claim_edits("recursive 3", "learned 3", HOME),
            "self-editing: outcomes of earlier lives predict which edits help in a new world": claim_foresight,
            "self-editing: they tell more than the places where earlier lives ended": claim_beyond,
            "self-editing: outcomes of edits in earlier lives help from the first generation": claim_edits("recursive 1", "carried 1", HOME), "self-editing: these outcomes must be true": claim_edits("misled 1", "carried 1", HOME),
            "self-editing: knowing the outcomes beats inheriting the last procedure": claim_edits("heir 1", "carried 1", HOME),
            "own edits: learning from their outcomes beats blind edits": claim_own([("recursive 3", "learned 3")]), "own edits: the outcomes must be true": claim_own([("fooled 3", "learned 3")]),
            "own edits: choosing by results matters": claim_own([("drift 3", "recursive 3")]), "own edits: accumulating beats as many edits of the ancestor": claim_own([("frozen 3", "recursive 3")]),
            "own edits: every generation improves on the one before": claim_own([("I0", "learned 1"), ("learned 1", "learned 2"), ("learned 2", "learned 3")], 0.05),
            "self-editing: the experienced descendant also learns unfamiliar targets better": claim_edits("I0", "carried 3", AWAY), "self-editing: it does no harm on any unfamiliar target": claim_edits("I0", "carried 3", AWAY, harmless=True),
            "delayed value: learned plan beats the best one-step plan": claim_credit("plan"), "delayed value: does not gamble when the sign is missing": claim_credit("careful"),
            "delayed value, repaired: learned plan beats the best one-step plan": claim_bound("plan"), "delayed value, repaired: products of action and situation are what it took": claim_bound("sums"),
            "delayed value, repaired: as many weights with sums do not do it": claim_bound("size"), "delayed value, repaired: needs complete returns": claim_bound("horizon"),
            "delayed value, repaired: needs true outcomes": claim_bound("outcomes"), "delayed value, repaired: does not gamble when the sign is missing": claim_bound("careful"),
            "delayed value: needs complete returns": claim_credit("horizon"), "delayed value: one head for exploring and deciding gambles": claim_credit("roles"), "delayed value: needs true outcomes": claim_credit("outcomes"),
            "own operations: later levels need them": claim_forms("levels"), "own operations: serve combinations never practised": claim_forms("combinations"),
            "own operations: solves more every day": claim_forms("days"), "own operations: each day opens functions the learner of the day before cannot learn": claim_forms("learning"),
            "own operations: later experience still improves how new functions are learned": claim_forms("later"),
            "own operations: learns on as well as by living through everything again, five times cheaper": claim_forms("again"),
            "own operations: the operations matter, not only the stored quantities": claim_forms("features"), "own operations: leaves tasks alone that it cannot solve": claim_forms("restraint"),
            "own operations: no harm where nothing earlier helps": claim_forms("harmless"), "own operations: nothing to gain without reusable functions": claim_forms("no reuse"),
            "own operations: revising old ones by later evidence helps": claim_forms("revision"), "own operations: nothing is made of nothing": claim_silence,
            "expectations: experience with functions that never return makes a better learner": claim_guess(["given"], "learned 128", 0.3),
            "expectations: more experience, better learner": claim_guess_steps(("given", "learned 8", "learned 32", "learned 128"), 0.05),
            "expectations: it is knowledge of this domain": claim_guess(["other"], "learned 128", 0.3), "expectations: the answers must be true": claim_guess(["exchanged"], "learned 128", 0.3),
            "expectations: beats the best of 31 usual kernels": claim_guess(["chosen"], "learned 128", 0.1), "expectations: learning improves on the best usual kernel": claim_guess(["chosen"], "both", 0.1),
            "expectations: beats the best usual kernel picked for each task": claim_guess(["alone"], "learned 128", 0.1),
            "expectations: experience in four other domains helps in a new one": claim_guess(["given"], "broad", 0.1),
            "expectations: no harm where the given ones were right": claim_guess(["learned 128"], "given", 0.1, domains=("smooth",), equal="other"),
            "expectations: a better learner learns more from the same experience": claim_guess(["generation 1", "longer"], "generation 2", 0.05, thin=True),
            "expectations: and once more": claim_guess(["generation 2"], "generation 3", 0.05, thin=True),
            "expectations: a second reading is worth more than twice the experience": claim_guess(["generation 1"], "half", 0.0, thin=True),
            "discovery: experience without any returning function lets it find what its ancestor cannot": claim_grow("found", "given", 0.15),
            "discovery: and solve new tasks its ancestor cannot": claim_grow("solve", "given", 0.3),
            "discovery: experience in another domain does not": claim_grow("found", "other", 0.15), "discovery: experience with false answers does not": claim_grow("found", "exchanged", 0.15),
            "discovery: it finds more than with the best usual kernel": claim_grow("found", "chosen", 0.05),
            "research generations: the third descendant's experiments teach more than random ones": claim_heirs([(("random choice", 3), ("descendant", 3))], 0.02),
            "research generations: more than its frozen ancestor's": claim_heirs([(("frozen ancestor", 3), ("descendant", 3))], 0.01),
            "research generations: more than an ancestor's with as many trainings": claim_heirs([(("equal ancestor", 3), ("descendant", 3))], 0.01),
            "research generations: experience it chose itself makes a better chooser than as much random experience": claim_heirs([(("random experience", 3), ("descendant", 3))], 0.01),
            "research generations: every generation is better than the one before": claim_heirs([(("random choice", 1), ("descendant", 1)), (("descendant", 1), ("descendant", 2)), (("descendant", 2), ("descendant", 3))], 0.01),
            "research generations: there is still something to gain": claim_heirs([(("descendant", 3), ("told", 3))], 0.01),
            "new domains: experience with other kinds of domains makes a new kind cheaper to learn": claim_families(["scratch"], "mixture", 0.2),
            "new domains: two tasks are worth more than sixteen without that experience": claim_families(["scratch"], "mixture", 0.05, (("16",), ("2",))),
            "new domains: finding the mixture beats expecting the average": claim_families(["average"], "mixture", 0.05),
            "new domains: the old answers must be true": claim_families(["false lives"], "mixture", 0.1),
            "new domains: more old domains, better learner of new ones": claim_families(["one of each kind"], "mixture", 0.05),
            "new domains: no harm after 64 tasks": claim_families(["scratch"], "mixture", 0.05, (("64",), ("64",)), within=True),
            "new domains: as good as a person's 99 kernels": claim_families(["usual kernels", "chosen kernel", "alone"], "mixture", 0.05, within=True),
            "written networks: at 8 rows as good as the strongest conventional learner": claim_written("equal"), "written networks: at 8 rows better than the strongest conventional learner": claim_written("better"),
            "written networks: at 32 rows as good as the strongest conventional learner": claim_written("equal", "32"), "written networks: reading the evidence matters": claim_written("blind"),
            "written networks: a new problem costs 20 times less computation": claim_written_cost(20),
            "real training: experience with made-up problems makes investigations of unfamiliar networks cheaper": claim_tryouts(TRY_NONE, "own", 0.05),
            "real training: choosing its own experiments teaches it more than random ones": claim_tryouts(["random"], "own", 0.05),
            "real training: the outcomes must be true": claim_tryouts(["exchanged"], "own", 0.1),
            "real training: it still improves after 48 targets": claim_tryouts(["own small"], "own", 0.02),
            "real training: what it learns improves how it investigates": claim_tryouts(["frozen"], "own", 0.02),
            "real training: as good as a person's plan for the same number of trainings": claim_tryouts(["elimination"], "own", 0.05, equal=True),
            "real training: adapting to the outcomes on the target beats its fixed list": claim_tryouts(["own"], "own, adapting", 0.02),
            "expectations: the reader must know the domain": claim_guess(["stranger"], "generation 2", 0.05, thin=True),
            "buying information: later returns teach it to try first": claim_buy("myopic"), "buying information: the outcomes must be true": claim_buy("shuffled"),
            "buying information: beats the two registered plans without trials": claim_buy("blind"), "buying information: as good as the best fixed plan with trials": claim_buy("equal"),
            "buying information: better than the best fixed plan with trials": claim_buy("better"),
            "judging computations: learned judge beats tuned greedy search": claim_judge("conventional"), "judging computations: needs true outcomes": claim_judge("wrong"), "judging computations: needs the rows": claim_judge("summary"),
            "memory: nested, better than every search without memory": claim_memory("none", "direct", "direct ahead", tasks=NEST), "memory: nested, as good as the exhaustive pair search with fewer computations": claim_cheaper,
            "memory: sums of mechanisms from few rows": claim_memory("none", "direct", tasks=FEWROWS), "memory: sums of mechanisms from more rows": claim_memory("none", "direct", tasks=SUMS),
            "memory: beats memories without the mechanisms": claim_memory("random", "random ahead", "unrelated", "unrelated ahead", tasks=SUMS + NEST),
            "memory: sums need selection and combination": claim_memory("nearest", "together", tasks=FEWROWS + SUMS, own="learned"),
            "memory: each stored computation is needed": claim_needed, "memory: experience accumulates": claim_accumulates}


def status(runs=RUNS):
    out = {}
    for name, f in MANIFEST.items():
        try:
            r, s = f(runs)
            out[name] = {"execution": "VALID", "result": r, "numbers": s}
        except Missing as e:
            out[name] = {"execution": "NOT_TESTED", "result": None, "why": str(e)}
        except KeyError as e:
            out[name] = {"execution": "NOT_TESTED", "result": None, "why": f"field {e} is missing"}
        except (Contaminated, TypeError, ValueError) as e:
            out[name] = {"execution": "CONTAMINATED", "result": None, "why": f"{type(e).__name__}: {e}"}
    return out


if __name__ == "__main__":
    S = status()
    print(json.dumps(S, indent=1))
    sys.exit(0 if all(v["execution"] == "VALID" for v in S.values()) else 1)
