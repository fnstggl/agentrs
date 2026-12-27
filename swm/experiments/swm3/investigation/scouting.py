"""Learned delayed value: can a scout find the intermediate computation that only pays off through a second one? Fresh mechanisms in every problem, none seen in practice."""
import time

import numpy as np
import torch

from swm2.investigation import builder as U
from swm2.investigation import memory as Y
from swm2.investigation import meta as M
from swm2.investigation import pool as P
from swm2.investigation import scout as K
from swm2.investigation import sources as S

ROWS, TOP = (24, 48, 96), (1, 4, 8, 16, 32)


def ranks(scouts, key, n, count=48, kind="nest2", extra=2, noise=0.2):
    """For every problem: was the inner computation of the best pair (found by the full search) among the first k of a scout, and what independent gain follows from its best 8?"""
    out = {s: {"rank": [], "gain8": [], "cost": []} for s in scouts}
    full, size = [], []
    for q in range(count):
        m = P.pick(1, ("scout exam", key, n, q), 2 + extra)                                   # the examination half of the stock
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
    M.save(f"scouting_ordinary_{key}", {"key": key, "exam": out, "wall_s": round(time.time() - t0)})
    for n, r in out.items():
        print(n, short(r), flush=True)


def make(name, part, count=1000):
    """One part of the bank of practice problems (several workers can make different parts)."""
    L, info = K.bank(name, count, start=part * count)
    torch.save({"lessons": L, "info": info}, f"{M.ART}/scout_bank_{name}_{part}.pt")
    print("bank", name, part, info, flush=True)


def lessons(name="b", parts=(0, 1, 2, 3)):
    return [l for p in parts for l in torch.load(f"{M.ART}/scout_bank_{name}_{p}.pt", weights_only=False)["lessons"]]


def train(arm="full", seed=0, steps=2000, key=0, count=48, d=32, lr=3e-3, tag="", kind="product", parts=(0, 1, 2, 3)):
    t0 = time.time()
    torch.manual_seed(seed)
    net, L = K.Scout(d, 2 * d, kind), lessons(parts=parts)
    h = K.learn(net, steps, L, seed, wrong=arm == "wrong", lr=lr, log=100)
    out = {n: ranks({"learned": K.learned(net), **({} if tag else CONVENTIONAL)}, key, n, count) for n in ROWS}
    M.save(f"scouting_{arm}{tag}_{seed}", {"arm": arm, "seed": seed, "key": key, "steps": steps, "cfg": net.cfg, "lr": lr, "lessons": len(L), "learning": h, "exam": out, "wall_s": round(time.time() - t0)})
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/scouting_{arm}{tag}_{seed}.pt")
    for n, r in out.items():
        print("scout", arm, seed, n, short(r), flush=True)


def growth(seed=0, sizes=(4, 16, 48), n=48, count=24, nets=None, keeps=(8, 32), noise=0.2):
    """A memory that grows over a life: ``size`` stored mechanisms, a task that needs two of them, one inside the other. Trying every pair costs size squared, and the best of ever more
    wrong pairs looks ever better. For every scout: independent gain of the pair that the learner's own error prefers among the scout's first ``keep`` inner computations, and its price.
    ``nets``: {name: checkpoint} of trained scouts."""
    scouts, out, t0 = dict(CONVENTIONAL), {}, time.time()
    for name, p in (nets or {}).items():
        z = torch.load(p, weights_only=False)
        net = K.Scout(**z["cfg"])
        net.load_state_dict(z["state"])
        scouts[name] = learned(net.eval())
    for size in sizes:
        R = {s: {str(k): [] for k in keeps} | {"cost": [], "rank": []} for s in scouts} | {"full": {"gain": [], "cost": [], "inner": [], "cpu_s": []}}
        for q in range(count):
            m = P.pick(1, ("scout growth", seed, size, q), size)
            w = Y.tasks(("scout growth", seed, size, q), 1, n, m, "nest2", library=m, noise=noise)
            t = time.process_time()
            I, _ = w.inner(0)
            c0 = w.cost["candidates"]
            g, what = w.outer(0, I)
            R["full"]["cpu_s"].append(round(time.process_time() - t, 2))
            each = (w.cost["candidates"] - c0) / len(I)

            def gain(ix):
                c = ix[int(np.argmax(g[ix]))]
                if not g[c] > 0.2:
                    return 0.0
                k, slot, rest = what[c]
                a = [w.Z[0, v] for v in rest]
                a.insert(slot, I[c])
                return float(w.outcomes(np.array([[0, 0, 0, 0]]), U.apply(m[k], a, n)[None])["gain"][0])
            R["full"]["gain"].append(gain(np.arange(len(I)))), R["full"]["cost"].append(each * len(I)), R["full"]["inner"].append(len(I))
            for s, f in scouts.items():
                b = w.cost["candidates"]
                z = f(w, 0, I)
                o = np.argsort(-z, kind="stable")
                own = w.cost["candidates"] - b
                R[s]["rank"].append(int(np.flatnonzero(o == int(np.argmax(g)))[0]))
                for k in keeps:
                    R[s][str(k)].append(gain(o[:k]))
                R[s]["cost"].append(own + each * keeps[0])
        out[size] = R
        print("growth", seed, size, "full", round(float(np.mean(R["full"]["gain"])), 2), f'{np.mean(R["full"]["cost"]):.3g}', "candidates", round(float(np.mean(R["full"]["cpu_s"])), 1), "s",
              {s: [round(float(np.mean(R[s][str(k)])), 2) for k in keeps] + [f'{np.mean(R[s]["cost"]):.2g}'] for s in scouts}, round(time.time() - t0), "s", flush=True)
    M.save(f"scouting_growth_{seed}", {"seed": seed, "n": n, "sizes": list(sizes), "keeps": list(keeps), "exam": out, "wall_s": round(time.time() - t0)})
