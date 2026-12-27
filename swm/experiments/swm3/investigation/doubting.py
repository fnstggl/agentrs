"""Rejecting knowledge that does not apply (swm2.investigation.doubt). One seed = one ladder world with the memory a lineage made there itself (record ``climbing_SEED``).

Memories offered: ``right`` (own world), ``wrong`` (made in another world by the same procedure), ``mixed`` (ten of each), ``none``.
Rules: fixed (0.2, used so far), tuned (one threshold per class, chosen on the rehearsals), null (scrambled search), trust (learned from the rehearsals).
Rehearsals: tasks of the present world with 128 rows of which the learner works on 48 and keeps 80 back; the same ones for ``tuned`` and ``trust``. 0, 2, 4, 8, 16 of them: how much
experience does it take to give up a wrong prior? Examination: fresh tasks from 48 rows, all rules on the same ones."""
import ast
import json
import time

import numpy as np

from swm2.investigation import doubt as Q
from swm2.investigation import ladder as L
from swm2.investigation import meta as M
from swm2.investigation import sources as S


def tools_of(seed, runs=None):
    d = json.load(open(f"{runs or M.RUNS}/climbing_{seed}.json"))["lineages"]["recursive"]["after"][-1]
    return [ast.literal_eval(t) for t in d]


def rehearsals(seed, W, count, n=48, group=4):
    """Past tasks of this world: mechanisms of all levels, some tasks with something else. The rows behind the 48th are the ones the learner kept back (80 of 128)."""
    out = []
    for g in range(0, count, group):
        w = L.world(("rehearse", seed, g), min(group, count - g), n, [t for l in W for t in l], share=0.8)
        w.Z, w.y = w.Z[..., :n + 80], w.y[:, :n + 80]                                        # not more independent rows than a task of 128 rows has
        w.fit()
        out.append(w)
    return out


def run(seed=0, other=1, each=16, counts=(2, 4, 8, 16), rows=(48,), K=19):
    t0, W = time.time(), L.ladder(seed)
    right, wrong = tools_of(seed), tools_of(other)
    mem = {"right": right, "wrong": wrong, "mixed": [t for q in zip(right[:10], wrong[:10]) for t in q], "none": []}
    cells = {f"level {g + 1}": W[g] for g in (0, 1, 2, 3)}
    out = {"seed": seed, "other": other, "arms": {}, "rules": {}, "tools": {k: len(v) for k, v in mem.items()}}
    for name, tools in mem.items():
        c0 = time.process_time()
        rec, rules = [], {"fixed 0": Q.fixed(), "null 0": Q.null()}
        done = 0
        for c in counts:
            rec += Q.rehearse(tools, rehearsals((seed, c), W, c - done), key=("r", seed, c), K=K)
            done = c
            a, b = Q.tune(rec)
            w = Q.learn(rec)
            rules[f"tuned {c}"], rules[f"trust {c}"] = Q.fixed(a, b), Q.trust(w)
            out["rules"][f"{name} {c}"] = {"tuned": [a, b], "trust": {k: np.round(v, 3).tolist() for k, v in w.items()}, "turns": len(rec)}
        spent = time.process_time() - c0
        for rule, f in rules.items():
            if name != "none" and rule.split()[0] in ("tuned", "trust") and int(rule.split()[1]) not in counts:
                continue
            res = {}
            for n in rows:
                for cell, mechs in cells.items():
                    G, used = [], 0
                    for g in range(0, each, 8):
                        w = L.world(("exam doubt", seed, cell, n, g), 8, n, mechs)
                        G += Q.grow(w, tools, f, K=K, key=("exam", seed, cell, n, g)).tolist()
                        used += sum(k < len(tools) for u in w.used for k in u)
                    res[f"{cell} {n}"] = {"gain": np.round(G, 4).tolist(), "used": used}
            out["arms"][f"{name} {rule}"] = res
        out["rules"][name] = {"rehearsal_cpu_s": round(spent, 1)}
        print(seed, name, {r: [round(float(np.mean(v["gain"])), 2) for v in out["arms"][f"{name} {r}"].values()] for r in rules}, round(time.time() - t0), "s", flush=True)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"doubting_{seed}", out)
