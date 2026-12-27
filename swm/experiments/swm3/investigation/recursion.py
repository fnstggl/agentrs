"""The frozen-ancestor experiment (EXECUTION_PRIORITIES 3, R000003/F9) on the nested mechanism of nested.py.

Generation g of a lineage: identical copies of I(g-1) are edited on the same practice stream with the same number of gradient steps by
  live          I(g-1) with the state it kept from its earlier edits (its memory)
  live_nomem    I(g-1), memory erased                 frozen0       I0, no memory
  frozen0_mem   I0 with the live editor's memory      renamed0      byte-identical copy of I0 under another name; must equal frozen0
  ordinary      the best fixed AdamW rule known from development lineages (strong historical change, ordinary extra training)
  search        three fixed rates tried on an eighth of the budget each, best one continued
  random        three random rules from the same space, selected the same way
  none          no edit
Every descendant is frozen and improves identical copies of fresh researchers R0 of two kinds (rules: constructs learning algorithms; models: writes specialists'
weights) on practice problems nobody used before. All editors are removed; the researchers are scored by IndependentEvaluator on common unseen targets.
I(g) := live. Unit of inference: the lineage."""
import json
import os
import sys
import time

import numpy as np
import torch

from swm2.investigation import investigator as I
from swm2.investigation import meta as M
from swm2.investigation import nested as N
from swm2.investigation import rule as R
from swm2.investigation import sources as S
from swm2.investigation import supervision as SV

MAKER = dict(core="gated", d=64, blocks=2, depth=2, low=1, slots=8, K=2, hidden=24, dec=128)
RATES = (3e-4, 1e-3, 3e-3, 1e-2)
ARMS = ("live", "live_nomem", "frozen0", "frozen0_mem", "renamed0", "ordinary", "search", "random", "none")
CFG = dict(first=240, M=96, R_steps=64, deep=0.12, copies=3)


def adamw(lr):
    return R.inverse(lr=lr, wd=1e-4)


def seeds(lineage, best, steps):
    """Everything a lineage starts from, by ordinary training with fixed rules: I0, sub-recipients to practise on, and the R0 researchers for the final comparison."""
    torch.manual_seed(5000 + lineage)
    pool = [N.Researcher(16)]
    for k in (24, 48):
        pool.append(N.modify(N.Fixed(adamw(best["rules"])), pool[-1], ("pool", lineage, k), k)[0])
    I0, _, rec = N.modify(N.Fixed(adamw(best["rules"])), N.Researcher(48), ("I0", lineage), steps, deep=CFG["deep"], pool=pool)
    R0 = {"rules": [N.modify(N.Fixed(adamw(best["rules"])), N.Researcher(24), ("R0", lineage, c), 24)[0] for c in range(CFG["copies"])],
          "models": [N.modify(N.Fixed(adamw(best["models"])), I.Investigator(**MAKER), ("R0", lineage, c), 100)[0] for c in range(CFG["copies"])]}
    return pool, I0, rec, R0


def as_improver(ed, R0, lineage, ev, J=1):
    """What an editor is worth: it improves copies of every R0; editors removed, the results are measured on unseen targets."""
    out, c = {"who": {k: [N.digest(r) for r in v] for k, v in R0.items()}, "developed": {}, "applied": {}}, 0.0
    for kind, rs in R0.items():
        res, out["developed"][kind], out["applied"][kind] = [], [], []
        for i, r in enumerate(rs):
            new, _, rec = N.modify(ed, r, ("develop", lineage, kind, i), CFG["R_steps"], J)
            c += rec["cpu_s"]
            res.append(ev.measure_researcher(new))
            a, b = N.pack(r), N.pack(new)
            out["developed"][kind].append(N.digest(new))                                     # what really happened to it (R000006/F17), next to what the editor logged
            out["applied"][kind].append({"moved": round(float((b - a).norm() / a.norm()), 5), "loss": rec["loss"]})
        out[kind] = {k: np.round(np.mean([x[k] for x in res], 0), 5).tolist() for k in res[0]}
        out[kind + "_each"] = res                                                            # every recipient by itself
    out["targets"] = ev.measure(ed)                                                          # and its skill one level below, on networks directly
    out["cpu_s"] = round(c, 1)
    return out


def worth(a):
    return {f"{k}.{q}": round(float(np.mean(v)), 4) for k in ("rules", "models", "targets") for q, v in a[k].items()}


DEVELOPMENT, GRID = (100, 101, 102), (1e-4,) + RATES + (2e-2,)


def tune_part(lin):
    """Fixed rules for both kinds of researcher and for networks on one development lineage (practice-type evaluation, never the unseen targets)."""
    res, ev = {}, N.IndependentEvaluator(lin)
    for kind, mk, steps in (("rules", lambda: N.Researcher(48), CFG["M"]), ("models", lambda: I.Investigator(**MAKER), CFG["R_steps"] + 100)):
        torch.manual_seed(lin)
        r = mk()
        for lr in GRID:
            new, _, rec = N.modify(N.Fixed(adamw(lr)), r, ("tune", lin), steps)
            res[f"{kind}.{lr}"] = float(np.mean(ev.measure(new)["near"] if kind == "rules" else ev.measure_researcher(new)["mech"]))
    for lr in GRID:
        res[f"targets.{lr}"] = float(np.mean(ev.measure(N.Fixed(adamw(lr)))["near"]))
    M.save(f"recursion_tune_{lin}", {"evaluator": ev.digest, "loss": res})
    print(lin, {k: round(v, 4) for k, v in res.items()}, flush=True)


def tune():
    """Strong fixed rules: best mean over all development lineages, which must have been judged by one evaluator."""
    d = [json.load(open(os.path.join(M.RUNS, f"recursion_tune_{lin}.json"))) for lin in DEVELOPMENT]
    if len({x["evaluator"].split(":")[0] for x in d}) != 1:
        raise RuntimeError("parts were judged by different evaluators")
    mean = {k: float(np.mean([x["loss"][k] for x in d])) for k in d[0]["loss"]}
    best = {k: min(GRID, key=lambda lr: mean[f"{k}.{lr}"]) for k in ("rules", "models", "targets")}
    M.save("recursion_tune", {"best": best, "mean": mean, "evaluator": d[0]["evaluator"].split(":")[0]})
    print(best, {k: round(v, 4) for k, v in mean.items()}, flush=True)


def apprenticeship(lin, lr, marks=(0, 50, 100, 200)):
    """Development: how much practice at improving researchers makes a competent editor? Stage A: ordinary practice on networks. Stage B: only improving researchers,
    young and mature ones. Judged as in the experiment, plus on a mature recipient of other origin. Fixed rules on the same recipients for comparison."""
    best, ev, t0 = json.load(open(os.path.join(M.RUNS, "recursion_tune.json")))["best"], N.IndependentEvaluator(lin), time.time()
    fix, grow = N.Fixed(adamw(best["rules"])), lambda who, key, k, **kw: N.modify(fix, who, key, k, **kw)[0]
    torch.manual_seed(5000 + lin)
    pool = [N.Researcher(16)]
    pool += [grow(pool[-1], ("pool", lin, 24), 24)]
    pool += [grow(N.Researcher(24), ("pool", lin, 96), 96)]
    A, foreign = grow(N.Researcher(48), ("I0", lin), 240), grow(N.Researcher(48), ("foreign", lin), 240)
    pool += [N.clone(A)]
    R0 = {"rules": [grow(N.Researcher(24), ("R0", lin, c), 24) for c in range(3)], "models": [N.modify(N.Fixed(adamw(best["models"])), I.Investigator(**MAKER), ("R0", lin, c), 100)[0] for c in range(2)]}

    def worthy(ed):
        w = worth(as_improver(ed, R0, lin, ev))
        new = N.modify(ed, foreign, ("mature", lin), 96)[0]
        w["mature"] = {k: round(float(np.mean(v)), 4) for k, v in ev.measure(new).items()}
        return w
    out = {"lr": lr, "foreign": {k: round(float(np.mean(v)), 4) for k, v in ev.measure(foreign).items()}, "fixed": {str(x): worthy(N.Fixed(adamw(x))) for x in RATES[:3]} if lr == 1e-3 else {}, "editor": {}}
    print(lin, lr, "foreign", out["foreign"], "fixed", out["fixed"], round(time.time() - t0), "s", flush=True)
    who, done = A, 0
    for k in marks:
        if k > done:
            who = N.modify(N.Fixed(adamw(lr)), who, ("apprentice", lin, done), k - done, deep=1.0, pool=pool)[0]
            done = k
        out["editor"][k] = worthy(who)
        print(lin, lr, k, out["editor"][k], round(time.time() - t0), "s", flush=True)
        M.save(f"recursion_apprentice_{lin}_{lr}", out)
        torch.save({"state": who.state_dict(), "cfg": who.cfg}, f"{M.ART}/apprentice_{lin}_{lr}_{k}.pt")


def edit(how, cur, mem, I0, lineage, g, best, pool):
    kw, st, m = dict(deep=CFG["deep"], pool=pool), ("gen", lineage, g), CFG["M"]
    if how == "live":
        return N.modify(N.clone(cur), cur, st, m, memory=mem, **kw)
    if how == "live_nomem":
        return N.modify(N.clone(cur), cur, st, m, **kw)
    if how in ("frozen0", "renamed0"):
        return N.modify(N.clone(I0), cur, st, m, **kw)
    if how == "frozen0_mem":
        return N.modify(N.clone(I0), cur, st, m, memory=mem, **kw)
    if how == "ordinary":
        return N.modify(N.Fixed(adamw(best["rules"])), cur, st, m, **kw)
    if how == "search":
        return N.select([adamw(best["rules"] * f) for f in (0.33, 1, 3)], cur, st, m, **kw)
    if how == "random":
        r = S.rng("random rules", lineage, g)
        return N.select([torch.tensor(r.uniform(-1, 1, R.D), dtype=torch.float32) for _ in range(3)], cur, st, m, **kw)
    return N.clone(cur), None, {"identity": True, "steps": 0, "cpu_s": 0.0}


def run(lineage, generations=3):
    best = json.load(open(os.path.join(M.RUNS, "recursion_tune.json")))["best"]
    ev, t0 = N.IndependentEvaluator(lineage), time.time()
    pool, I0, rec, R0 = seeds(lineage, best, CFG["first"])
    out = {"lineage": lineage, "cfg": CFG, "best_fixed": best, "evaluator": ev.digest, "I0": {"digest": N.digest(I0), "record": rec}, "gens": [],
           "R0": {**{k: [ev.measure_researcher(r) for r in v] for k, v in R0.items()}, "who": {k: [N.digest(r) for r in v] for k, v in R0.items()}},
           "fixed_as_improver": {str(lr): as_improver(N.Fixed(adamw(lr)), R0, lineage, ev) for lr in RATES}, "I0_as_improver": as_improver(I0, R0, lineage, ev)}
    print(lineage, "start", round(time.time() - t0), "s; I0", worth(out["I0_as_improver"]), "fixed", {k: worth(v) for k, v in out["fixed_as_improver"].items()}, flush=True)
    cur, mem = I0, None
    for g in range(1, generations + 1):
        SV.breathe()
        row, nxt = {}, None
        for how in ARMS:
            new, h, info = edit(how, cur, mem, I0, lineage, g, best, pool)
            row[how] = dict(as_improver(N.clone(new), R0, lineage, ev), digest=N.digest(new), recipient=N.digest(cur), identity=N.digest(new) == N.digest(cur), edit=info)
            if how == "live":
                nxt = (new, h)
        if any(row["frozen0"][k] != row["renamed0"][k] for k in ("digest", "rules", "models", "targets", "developed")):
            raise RuntimeError("a new name changed the result")
        if g == 1 and row["live"]["digest"] != row["frozen0"]["digest"]:
            raise RuntimeError("in generation 1 the live editor is I0")
        out["gens"].append(row)
        M.save(f"recursion_{lineage}", dict(out, complete=g == generations, wall_s=round(time.time() - t0)))
        torch.save({"state": nxt[0].state_dict(), "cfg": nxt[0].cfg}, f"{M.ART}/recursion_{lineage}_{g}.pt")
        print(lineage, "gen", g, round(time.time() - t0), "s", {k: {a: b for a, b in worth(v).items() if a in ("rules.unseen", "models.tables", "targets.unseen")} for k, v in row.items()}, flush=True)
        cur, mem = nxt
