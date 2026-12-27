"""Rejecting knowledge that does not apply (swm2.investigation.doubt). One seed = one ladder world with the memory a lineage made there itself (record ``climbing_SEED``).

Memories offered: ``right`` (own world), ``wrong`` (made in another world by the same procedure), ``none``.
Rules: fixed (0.2, used so far), tuned (one threshold per class, chosen on the rehearsals), null (scrambled search), trust (learned from the rehearsals).
Rehearsals: tasks of the present world with 128 rows of which the learner works on 48 and keeps 80 back; the same ones for ``tuned`` and ``trust``. 0, 4, 16 of them: how much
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


def run(seed=0, other=1, each=16, counts=(4, 16), n=48, K=19):
    """``moved``: the rule was tuned or learned (16 rehearsals) in the other world, where the opposite holds: the wrong memory was right there, and the right one was wrong. Then the
    learner moves here and gets no rehearsal. A rule that only remembers how far to trust fails in one of the two directions. ``broad``: as many rehearsals there, half of them with
    the memory that is right there and half with the wrong one: a learner that has met both (same rule for both memories)."""
    t0, W, V = time.time(), L.ladder(seed), L.ladder(other)
    mem = {"right": tools_of(seed), "wrong": tools_of(other), "none": []}
    cells = {f"level {g + 1}": W[g] for g in (1, 2, 3)}
    out = {"seed": seed, "other": other, "arms": {}, "rules": {}, "tools": {k: [str(t) for t in v] for k, v in mem.items()}}
    far = {k: [Q.rehearse(mem[k], rehearsals((other, "home", h), V, counts[-1] // 2), key=("h", seed, h), K=K) for h in (0, 1)] for k in ("right", "wrong")}
    both = far["right"][0] + far["wrong"][0]
    out["rules"]["broad"] = {"tuned": Q.tune(both), "trust": {k: np.round(v, 3).tolist() for k, v in Q.learn(both).items()}, "turns": len(both)}
    print(seed, "rehearsals elsewhere", round(time.time() - t0), "s", flush=True)
    for name, tools in mem.items():
        rules, c0 = {"fixed 0": Q.fixed(), "null 0": Q.null()}, time.process_time()
        if tools:
            rec, done = [], 0
            for c in counts:
                rec += Q.rehearse(tools, rehearsals((seed, c), W, c - done), key=("r", seed, c), K=K)
                done, a, w = c, Q.tune(rec), Q.learn(rec)
                rules[f"tuned {c}"], rules[f"trust {c}"] = Q.fixed(*a), Q.trust(w)
                out["rules"][f"{name} {c}"] = {"tuned": a, "trust": {k: np.round(v, 3).tolist() for k, v in w.items()}, "turns": len(rec)}
            old = far[name][0] + far[name][1]
            a, w = Q.tune(old), Q.learn(old)
            rules["tuned moved"], rules["trust moved"] = Q.fixed(*a), Q.trust(w)
            rules["tuned broad"], rules["trust broad"] = Q.fixed(*Q.tune(both)), Q.trust(Q.learn(both))
            out["rules"][f"{name} moved"] = {"tuned": a, "trust": {k: np.round(v, 3).tolist() for k, v in w.items()}, "turns": len(old)}
        out["rules"][name] = {"rehearsal_cpu_s": round(time.process_time() - c0, 1)}
        for rule, f in rules.items():
            res = {}
            for cell, mechs in cells.items():
                G, used, cand = [], 0, 0
                for g in range(0, each, 8):
                    w = L.world(("exam doubt", seed, cell, n, g), 8, n, mechs)
                    G += Q.grow(w, tools, f, K=K, key=("exam", seed, cell, n, g)).tolist()
                    used, cand = used + sum(k < len(tools) for u in w.used for k in u), cand + w.cost["candidates"]
                res[cell] = {"gain": np.round(G, 4).tolist(), "used": used, "candidates": cand}
            out["arms"][f"{name} {rule}"] = res
        print(seed, name, {r: [round(float(np.mean(v["gain"])), 2) for v in out["arms"][f"{name} {r}"].values()] for r in rules}, round(time.time() - t0), "s", flush=True)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"doubting_{seed}", out)
