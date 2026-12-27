"""Verifier of claims. Reads the raw records of completed runs and nothing else: no headings, no file counts, no name prefixes, no stored verdicts.

For each claim ``MANIFEST`` names the exact cells (arm, seed or lineage, generation) that must exist. The answer has two independent parts:
 execution  VALID, NOT_TESTED (a required cell or result is missing) or CONTAMINATED (cells exist but cannot be compared)
 result     SUPPORTED, UNSUPPORTED (interval below or around zero with the effect excluded) or INCONCLUSIVE; None unless execution is VALID
A valid negative experiment passes execution. ``python -m swm2.investigation.evidence`` prints the status and returns 1 while a required claim is not VALID.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

RUNS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "investigation", "runs"))
LINEAGES, GENS, SEEDS = tuple(range(6)), (1, 2, 3), (1, 2, 3, 4, 5, 6)
REC_ARMS = ("live", "live_nomem", "frozen0", "frozen0_mem", "renamed0", "ordinary", "search", "random", "none")
INV_SEEDS = (1, 2, 3, 4)
MEM_SEEDS = tuple(range(1001, 1013))
MARGIN = {"recursion": 0.005, "researcher": 0.01, "invention": 0.05, "memory": 0.3, "judge": 0.05}                                             # smallest relative gain worth calling an improvement


class Missing(Exception):
    pass


class Contaminated(Exception):
    pass


def load(runs, name):
    p = os.path.join(runs, name + ".json")
    if not os.path.exists(p):
        raise Missing(f"{name} does not exist")
    return json.load(open(p))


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
            out.append((kind, np.mean([1 - a.mean() / b.mean() for a, b in zip(now, base)])))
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
            if any(not 0.95 * n <= m <= n for n, m in zip(v["full", "n"], v[other, "n"])):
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


# ---- memory of computations (PREREG_MEMORY.md). Unit: a world with mechanisms of its own.
NEW = ("sum2 48", "nest2 48", "sum3 48")


def cells(runs, seed, arms, tasks=NEW):
    """{arm: {task: gains}} after checking that all arms were judged on the same problems."""
    x, out, first = load(runs, f"remembering_{seed}"), {}, None
    if x.get("seed") != seed:
        raise Contaminated(f"remembering_{seed} holds seed {x.get('seed')}")
    for a in arms:
        if a not in x["arms"]:
            raise Missing(f"remembering_{seed}: arm {a}")
        out[a] = {t: numbers(x["arms"][a][t]["gain"], f"{seed} {a} {t}", 24) for t in tasks}
        for t in tasks:
            k = x["arms"][a][t].get("truth")
            if k is not None and k != x["arms"][arms[0]][t]["truth"] or len(out[a][t]) != len(out[arms[0]][t]):
                raise Contaminated(f"{seed} {a} {t}: other problems than {arms[0]}")
    return x, out


def claim_memory(*others, tasks=NEW, own="learned ahead"):
    """The learner with its own memory against the BEST of ``others`` in every world (chosen in their favour), on combinations that never occurred."""
    def f(runs, seeds=MEM_SEEDS):
        d = []
        one_version([load(runs, f"remembering_{s}") for s in seeds], "memory")
        for s in seeds:
            _, c = cells(runs, s, (own, *others), tasks)
            m = {a: np.mean([v.mean() for v in c[a].values()]) for a in c}
            d.append(min(m[o] for o in others) - m[own])
        return verdict(d, MARGIN["memory"])
    return f


def claim_needed(runs, seeds=MEM_SEEDS):
    """Taking out one stored computation hurts the tasks that hold its mechanism, and more than the tasks that do not."""
    d = []
    one_version([load(runs, f"remembering_{s}") for s in seeds], "memory")
    for s in seeds:
        w = load(runs, f"remembering_{s}")["without"]
        a, b = [x for v in w.values() for x in v["needs"]], [x for v in w.values() for x in v["needs_not"]]
        if not a or not b:
            raise Missing(f"world {s}: no abstraction could be taken out")
        d.append(numbers(a, f"{s} needs", 4).mean() - numbers(b, f"{s} needs not", 4).mean())
    return verdict(d, MARGIN["memory"])


def claim_accumulates(runs, seeds=MEM_SEEDS):
    """More useful experience makes unseen combinations cheaper to solve: 32 tasks of experience against 4."""
    d = []
    one_version([load(runs, f"remembering_{s}") for s in seeds], "memory")
    for s in seeds:
        c = load(runs, f"remembering_{s}")["curve"]
        v = {k: np.mean([numbers(c[k][t], f"{s} {k} {t}", 24).mean() for t in ("sum2 48", "nest2 48")]) for k in ("4", "32")}
        d.append(v["4"] - v["32"])
    return verdict(d, MARGIN["memory"])


# ---- judging new computations from few rows (PREREG_BUILDER.md). Unit: training seed with an examination of its own.
JUDGE_SEEDS, FEW = (1, 2, 3, 4, 5, 6), tuple(f"{k} {n}" for k in ("newpairs", "deeper") for n in (16, 32, 64))


def claim_judge(other):
    """A learned judge of candidate computations against ``other``; "conventional": the best tuned greedy search of every seed, chosen in its favour."""
    def f(runs, seeds=JUDGE_SEEDS):
        d, keys = [], set()
        one_version([load(runs, f"building_{a}_{s}") for s in seeds for a in {"all", other} - {"conventional"}] + ([load(runs, f"building_conventional_{1000 + s}") for s in seeds] if other == "conventional" else []), "judge")
        for s in seeds:
            x = load(runs, f"building_all_{s}")
            keys.add(x["key"])
            own = np.mean([numbers(x["exam"][c]["gain"], f"judge {s} {c}", 48).mean() for c in FEW])
            if other == "conventional":
                y = load(runs, f"building_conventional_{x['key']}")
                arms = [y["arms"][a]["exam"] for a in ("loo", "fit", "loo default")]
            else:
                y = load(runs, f"building_{other}_{s}")
                if y.get("arm") != other or y["steps"] != x["steps"]:
                    raise Contaminated(f"building_{other}_{s} holds {y.get('arm')} with {y['steps']} steps")
                arms = [y["exam"]]
            if y["key"] != x["key"] or x.get("arm") != "all" or x.get("seed") != s:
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
            "judging computations: learned judge beats tuned greedy search": claim_judge("conventional"), "judging computations: needs true outcomes": claim_judge("wrong"), "judging computations: needs the rows": claim_judge("summary"),
            "memory: own discoveries beat every search without memory": claim_memory("none", "direct"), "memory: sums of mechanisms from few rows": claim_memory("none", "direct", tasks=("sum2 24", "sum3 24")),
            "memory: sums of mechanisms from more rows": claim_memory("none", "direct", tasks=("sum2 48", "sum3 48")), "memory: beats memories without the mechanisms": claim_memory("random ahead", "unrelated ahead"),
            "memory: needs selection and combination": claim_memory("nearest", "together"), "memory: beats a shared network": claim_memory("network"),
            "memory: one applied to the output of another": claim_memory("none", "direct", "random ahead", "unrelated ahead", tasks=("nest2 48",)),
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
