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
MARGIN = {"recursion": 0.005, "researcher": 0.01, "invention": 0.05}                                             # smallest relative gain worth calling an improvement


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
def value(cell, R0, what):
    """Worth of a descendant: relative loss reduction it achieves on fresh researchers of both kinds, on unseen targets."""
    base = {"rules": np.mean([numbers(r["unseen"], "R0") for r in R0["rules"]], 0), "models": np.mean([(numbers(r["tables"], "R0") + numbers(r["mech"], "R0")) / 2 for r in R0["models"]], 0)}
    for k in ("rules", "models"):
        if k not in cell:
            raise Missing(f"no independent target results: {what} {k}")
    now = {"rules": numbers(cell["rules"].get("unseen"), what), "models": (numbers(cell["models"].get("tables"), what) + numbers(cell["models"].get("mech"), what)) / 2}
    if any(len(now[k]) != len(base[k]) for k in now):
        raise Contaminated(f"{what}: another set of targets")
    return float(np.mean([1 - now[k].mean() / base[k].mean() for k in now]))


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
            if any(row["renamed0"][k] != row["frozen0"][k] for k in ("digest", "rules", "models")):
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
    mean of both contrasts over generations >= 2. Needs different editing actions in every pair and no contrast that points the other way."""
    V = recursion(runs, **kw)
    for l in kw.get("lineages", LINEAGES):
        for g, row in enumerate(load(runs, f"recursion_{l}")["gens"], 1):
            for a, b in (("live_nomem", "frozen0"), ("live", "frozen0_mem")):
                if g > 1 and row[a]["edit"]["rules"] == row[b]["edit"]["rules"]:
                    raise Contaminated(f"lineage {l} generation {g}: {a} and {b} acted alike; nothing to credit")
    no, mem = (V["live_nomem"] - V["frozen0"])[:, 1:].mean(1), (V["live"] - V["frozen0_mem"])[:, 1:].mean(1)
    r, s = verdict((no + mem) / 2, MARGIN["recursion"])
    s["strata"] = {"without memory": verdict(no, MARGIN["recursion"]), "with memory": verdict(mem, MARGIN["recursion"])}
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
        d = []
        for s in seeds:
            v = {}
            for a in ("full", other):
                x = load(runs, f"inventor_{a}_{s}")
                if x.get("arm") != a or x.get("seed") != s:
                    raise Contaminated(f"inventor_{a}_{s} holds {x.get('arm')} {x.get('seed')}")
                t = x["trained"]
                v[a] = np.mean([numbers(t[k]["log_ratio"][-1], f"{a} {s} {k}").mean() for k in ("newpairs", "deeper")])
                v[a, "n"] = sum(t[k]["counts"]["evaluated"] for k in ("newpairs", "deeper"))
                v[a, "problems"] = [(t[k]["problems"], t[k]["budget"], len(t[k]["log_ratio"])) for k in ("newpairs", "deeper")]
            if v["full", "problems"] != v[other, "problems"]:
                raise Contaminated(f"seed {s}: the arms were judged on different problems, budgets or numbers of turns")
            if not 0.95 * v["full", "n"] <= v[other, "n"] or v["full", "n"] < 0.95 * v[other, "n"]:
                raise Contaminated(f"seed {s}: {v['full', 'n']} against {v[other, 'n']} evaluations")
            d.append(v[other] - v["full"])
        return verdict(d, MARGIN["invention"])
    f.__doc__ = note
    return f


MANIFEST = {"research loop: constructed algorithms beat the best fixed rule on unseen targets": claim_loop, "research loop: prior experience transfers to unseen targets": claim_experience, "research loop: observation is needed": claim_observation, "research loop: separate trials pay for themselves": claim_trials,
            "research loop: chosen trials beat random trials": claim_choice, "recursion: descendants improve over generations": claim_lineage_gain, "recursion: evolved editor with its memory beats frozen ancestor without": claim_recursive, "recursion: evolved editor beats frozen ancestor at equal memory": claim_editor,
            "invention: beats random programs at equal evaluations": claim_invention("random", "against chance"), "invention: beats greedy screening at equal validations": claim_invention("screen", "against the strongest conventional search"), "invention: failure information is needed": claim_invention("nofailure", "against architectural bias only"),
            "invention: seeing where the program fails helps": claim_invention("targetonly", "against seeing the task only"), "invention: needs its own failure": claim_invention("shuffled", "against failures of other problems")}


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
