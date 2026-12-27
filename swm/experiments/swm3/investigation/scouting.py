"""Learned delayed value: can a scout find the intermediate computation that only pays off through a second one? Fresh mechanisms in every problem, none seen in practice."""
import time

import numpy as np
import torch

from swm2.investigation import builder as U
from swm2.investigation import memory as Y
from swm2.investigation import meta as M
from swm2.investigation import scout as K
from swm2.investigation import sources as S

ROWS, TOP = (24, 48, 96), (1, 4, 8, 16, 32)


def ranks(scouts, key, n, count=48, kind="nest2", extra=2, noise=0.2):
    """For every problem: was the inner computation of the best pair (found by the full search) among the first k of a scout, and what independent gain follows from its best 8?"""
    out = {s: {"rank": [], "gain8": [], "cost": []} for s in scouts}
    full, size = [], []
    for q in range(count):
        m = Y.mechanisms(int(S.rng("scout exam", key, n, q).integers(1 << 40)) + (1 << 42), 2 + extra)
        w = Y.tasks(("scout exam", key, n, q), 1, n, m, kind, library=m, noise=noise)
        I, _ = w.inner(0)
        c0 = w.cost["candidates"]
        g, what = w.outer(0, I)
        c1 = w.cost["candidates"]

        def gain(ix):                                                                        # independent gain of the pair that the learner's own error prefers among ix
            c = ix[int(np.argmax(g[ix]))]
            if not g[c] > 0.2:
                return 0.0
            k, slot, rest = what[c]
            a = [w.Z[0, v] for v in rest]
            a.insert(slot, I[c])
            return float(w.outcomes(np.array([[0, 0, 0, 0]]), U.apply(m[k], a, n)[None])["gain"][0])
        full.append(gain(np.arange(len(I))))
        size.append(len(I))
        for s, f in scouts.items():
            b0 = w.cost["candidates"]
            z = f(w, 0, I)
            o = np.argsort(-z, kind="stable")
            out[s]["cost"].append(w.cost["candidates"] - b0 + (c1 - c0) * 8 / len(I))
            out[s]["rank"].append(int(np.flatnonzero(o == int(np.argmax(g)))[0]))
            out[s]["gain8"].append(gain(o[:8]))
    return {"full": {"gain": full, "cost": float(c1 - c0), "inner": size}, **out}


def short(r):
    full = np.array(r["full"]["gain"])
    ok = full > 0.5                                                                          # problems that the full search solves at all
    return {"solved by full search": round(float(ok.mean()), 2), "full gain": round(float(full.mean()), 2), **{s: {**{f"top{k}": round(float((np.array(v["rank"])[ok] < k).mean()), 2) for k in TOP}, "gain8": round(float(np.mean(v["gain8"])), 2), "cost": round(float(np.mean(v["cost"])))} for s, v in r.items() if s != "full"}}


CONVENTIONAL = {"chance": K.chance(), "present": K.present, "dependence": K.dependence, "screen": K.screen}


def conventional(key=0, count=48):
    t0, out = time.time(), {n: ranks(CONVENTIONAL, key, n, count) for n in ROWS}
    M.save(f"scouting_conventional_{key}", {"key": key, "exam": out, "wall_s": round(time.time() - t0)})
    for n, r in out.items():
        print(n, short(r), flush=True)


def train(arm="full", seed=0, steps=600, key=0, count=48, d=32, lr=1e-3, tag=""):
    t0 = time.time()
    torch.manual_seed(seed)
    net = K.Scout(d)
    h = K.learn(net, steps, seed, wrong=arm == "wrong", lr=lr, log=50)
    out = {n: ranks({arm: K.learned(net), **({} if tag else CONVENTIONAL)}, key, n, count) for n in ROWS}
    M.save(f"scouting_{arm}{tag}_{seed}", {"arm": arm, "seed": seed, "key": key, "steps": steps, "cfg": net.cfg, "lr": lr, "learning": h, "exam": out, "wall_s": round(time.time() - t0)})
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/scouting_{arm}{tag}_{seed}.pt")
    for n, r in out.items():
        print("scout", arm, seed, n, short(r), flush=True)
