"""Development for the frozen-ancestor experiment: what makes a competent first editor? (FAILURE_LEDGER V12)

ceiling   how much a fixed editing rule can gain over tuned AdamW: searched on some development lineages, checked on another. Its winner is the strong fixed editor of the
          final comparison. If nothing beats AdamW here, an editor has nothing to learn and the recursion test cannot succeed for that reason alone.
practice  editors learn on a mixture of networks and researchers. Factors: ``span`` (steps of a practised edit: 16 as before, 64 as judged), ``deep`` (share of editing).
          Several step sizes side by side on identical problems.
Every editor is judged on young recipients (64 steps), mature recipients of other origin (96 steps) and on networks directly, always on unseen targets."""
import json
import os
import time

import numpy as np
import torch

from swm2.investigation import flock as F
from swm2.investigation import meta as M
from swm2.investigation import nested as N
from swm2.investigation import rule as R
from swm2.investigation import sources as S

adamw = lambda lr: R.inverse(lr=lr, wd=1e-4)
m = lambda x: round(float(np.mean(x)), 4)


def fresh(k, width, seed):
    out = []
    for i in range(k):
        torch.manual_seed(seed * 100 + i)
        out.append(N.Researcher(width))
    return out


def train(whos, lr, stream, steps, **kw):
    return F.modify(F.Rules([adamw(lr)]), whos, stream, steps, **kw)[0]


def people(lin):
    """Recipients to practise on (groups of one width), recipients for judging, and an editor that has only trained networks. Same recipe for every lineage."""
    pool = [fresh(4, 16, 10 * lin + 1), train(fresh(4, 16, 10 * lin + 2), 1e-3, ("pool a", lin), 24), train(fresh(4, 24, 10 * lin + 3), 1e-3, ("pool b", lin), 96)]
    young, mature = train(fresh(3, 24, 10 * lin + 4), 1e-3, ("young", lin), 24), train(fresh(2, 48, 10 * lin + 5), 1e-3, ("mature", lin), 240)
    A = train(fresh(1, 48, 10 * lin + 6), 1e-3, ("A", lin), 240)[0]
    pool.append(train(fresh(2, 48, 10 * lin + 7), 1e-3, ("pool c", lin), 240) + [A])
    return pool, young, mature, A


def worth(ed, C, ev, young, mature, lin, near=False, own=None):
    """Losses of the recipients after being edited by each of C editors: [{young, mature}] and their own skill."""
    k = "near" if near else "unseen"
    out = [{} for _ in range(C)]
    for nm, rs, M_ in (("young", young, 64), ("mature", mature, 96)):
        new = F.modify(ed, rs * C, ("school judge", nm, lin), M_)[0]
        x = F.measure(ev, new, sets=(k,))
        for c in range(C):
            out[c][nm] = [m(y[k]) for y in x[c * len(rs):(c + 1) * len(rs)]]
    if own is not None:
        for c, x in enumerate(F.measure(ev, own, sets=(k,))):
            out[c]["own"] = m(x[k])
    return out


def ceiling(lins=(100, 101), check=102, tries=72, batch=12):
    t0, r, res = time.time(), S.rng("editing rules"), []
    P = {l: people(l) for l in (*lins, check)}
    E = {l: N.IndependentEvaluator(l, count=10) for l in P}
    grid = [adamw(x) for x in (3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2)]
    before = {l: {nm: [m(y["unseen"]) for y in F.measure(E[l], P[l][i], sets=("unseen",))] for nm, i in (("young", 1), ("mature", 2))} for l in P}

    def score(Z, l, near):
        return worth(F.Rules(Z), len(Z), E[l], P[l][1], P[l][2], l, near)
    done = 0
    while done < tries:
        if done == 0:
            Z = list(grid) + [torch.tensor(r.uniform(-1, 1, R.D), dtype=torch.float32) for _ in range(batch - len(grid))]
        else:
            top = sorted(res, key=lambda x: x[0])[:4]
            Z = [torch.tensor(np.clip(np.array(top[i % 4][1]) + r.normal(0, 0.3 if i % 2 else 0.12, R.D), -1.25, 1.25), dtype=torch.float32) for i in range(batch)]
        sc = [score(Z, l, True) for l in lins]                                               # chosen on practice-type targets only
        for i, z in enumerate(Z):
            res.append((float(np.mean([np.mean(s[i]["young"]) + np.mean(s[i]["mature"]) for s in sc])) / 2, np.asarray(z, float).tolist(), [s[i] for s in sc]))
        done += len(Z)
        print(done, "best", round(min(x[0] for x in res), 4), "best adamw", round(min(x[0] for x in res[:len(grid)]), 4), round(time.time() - t0), "s", flush=True)
    best = min(res, key=lambda x: x[0])[1]
    ba = min(range(len(grid)), key=lambda i: res[i][0])
    final = {str(l): dict(zip(["searched", "adamw", "random"], score([torch.tensor(best, dtype=torch.float32), grid[ba], torch.tensor(r.uniform(-1, 1, R.D), dtype=torch.float32)], l, False))) for l in P}
    M.save("school_ceiling", {"best": best, "best_adamw": (3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2)[ba], "before": before, "unseen": final, "scores": [x[0] for x in res], "grid_scores": [[x[0], x[2]] for x in res[:len(grid)]], "wall_s": round(time.time() - t0)})
    print("before", before, "after", final, flush=True)


def practice(lin=100, span=16, deep=0.5, steps=240, lrs=(3e-4, 1e-3, 3e-3), mark=60, start="A", b=8, group=2):
    t0, (pool, young, mature, A) = time.time(), people(lin)
    ev = N.IndependentEvaluator(lin, count=10)
    who = [N.clone(A) for _ in lrs] if start == "A" else [N.clone(fresh(1, 48, 10 * lin + 8)[0]) for _ in lrs]
    out = {"lin": lin, "span": span, "deep": deep, "lrs": lrs, "start": start, "marks": {}, "losses": []}
    for k in range(0, steps + 1, mark):
        if k:
            who, _, rec = F.modify(F.Rules([adamw(x) for x in lrs]), who, ("school", lin, span, k), mark, deep=deep, pool=pool, span=span, b=b, m=group)
            out["losses"].append(rec["loss"])
        w = worth(F.Many.of(who), len(who), ev, young, mature, lin, own=who)
        out["marks"][k] = w
        print(f"span {span} deep {deep} {start}", k, {x: {q: m(v) for q, v in y.items()} for x, y in zip(lrs, w)}, round(time.time() - t0), "s", flush=True)
        M.save(f"school_{start}_{span}_{deep}_{lin}", out)
        torch.save({"state": [x.state_dict() for x in who], "cfg": who[0].cfg}, f"{M.ART}/school_{start}_{span}_{deep}_{lin}_{k}.pt")
