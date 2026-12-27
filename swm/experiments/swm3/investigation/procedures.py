"""Improvers I0 to I3 that edit their own procedure (swm2.investigation.procedure). One seed = one lineage with practice and examination worlds of its own.

Examined with rows nobody used: ``worlds`` (two new ladder worlds: experience with the procedure, then new tasks of levels 1 to 3 at 48 rows), ``few`` (the same worlds, 24 rows),
and targets no lineage ever practised on: ``flat`` (worlds without reusable parts), ``physics`` (laws, no memory), ``tables`` (columns of held-out real tables, no memory).
``swap``: memory made by one procedure, used by another: is it the discovering or the using that improved?"""
import time

import numpy as np

import crossing as X
from swm2.investigation import doubt as Q
from swm2.investigation import episodes as E
from swm2.investigation import ladder as L
from swm2.investigation import meta as M
from swm2.investigation import procedure as P


def tasks(seed, k, flat=False, n=48, each=8):
    W = L.ladder(seed, levels=3, flat=flat)
    return [(("exam", seed, flat, n, g), L.world(("exam p", seed, flat, n, g), each, n, W[g])) for g in range(3)]


def run_tasks(p, tools, T):
    G, c = [], 0
    for key, w in T:
        G += P.solve(p, tools, w, key).tolist()
        c += w.cost["candidates"]
    return G, c


def examine(p, seed, bank, worlds=(0, 1)):
    out = {}
    for k in worlds:
        s = 60000 + 10 * seed + k
        store, c = P.discover(p, L.ladder(s, levels=3), (s,))
        tools = store.library(p["tools"], p["support"])
        for name, n in (("worlds", 48), ("few", 24)):
            G, d = run_tasks(p, tools, tasks(s, k, n=n))
            q = out.setdefault(name, {"gain": [], "candidates": 0})
            q["gain"] += G
            q["candidates"] += c + d
    s = 60005 + 10 * seed
    store, c = P.discover(p, L.ladder(s, levels=3, flat=True), (s, "flat"))
    G, d = run_tasks(p, store.library(p["tools"], p["support"]), tasks(s, 0, flat=True))
    out["flat"] = {"gain": G, "candidates": c + d}
    out["physics"] = dict(zip(("gain", "candidates"), run_tasks(p, [], [(("ph", seed), X.physics_world(("procedure", seed), 24, 48))])))
    out["tables"] = dict(zip(("gain", "candidates"), run_tasks(p, [], [(("tb", seed), X.table_world(bank, ("procedure", seed), 48, 48))])))
    return {k: {"gain": np.round(np.clip(v["gain"], -4, 2), 4).tolist(), "candidates": v["candidates"]} for k, v in out.items()}


def swap(a, b, seed):
    """{(maker, user): mean log loss on one more world}"""
    s, out = 60008 + 10 * seed, {}
    W = L.ladder(s, levels=3)
    for i, p in enumerate((a, b)):
        store, _ = P.discover(p, W, (s,))
        for j, q in enumerate((a, b)):
            G, _ = run_tasks(q, store.library(q["tools"], q["support"]), tasks(s, 0))
            out[f"made by {'ancestor' if i == 0 else 'descendant'}, used by {'ancestor' if j == 0 else 'descendant'}"] = np.round(np.clip(G, -4, 2), 4).tolist()
    return out


LOOK = {"recursive": (1, 2, 3), "frozen": (3,), "drift": (3,), "learned": (1, 3), "carried": (1, 3), "misled": (1,), "heir": (1, 3)}      # generations that are examined


def run(seed=0, gens=3, copies=6, earlier=4):
    """``earlier``: lives of the same improver in other worlds before this one; each of them already knows the ones before it. Every seed has earlier lives of its own."""
    t0, bank, memo = time.time(), E.Bank("held" if seed > 1000 else "train"), {}
    out, done, past = {"seed": seed, "copies": copies, "earlier": [], "lineages": {}, "exam": {}}, {}, []

    def live(p, world):
        k = (repr(p), world)
        memo[k] = memo[k] if k in memo else P.live(p, world)                                 # the same procedure in the same world is not computed twice; its cost is counted every time
        return memo[k]
    for k in range(earlier):
        L = P.generations("carried", 20000 + 10 * seed + k, gens, copies, live, P.history(past))
        past.append(L)
        out["earlier"].append(L)
        print(seed, "earlier life", k, {a: b for a, b in L[-1]["procedure"].items() if b != P.START[a]}, round(time.time() - t0), "s", flush=True)
    H = P.history(past)
    for kind in LOOK:
        out["lineages"][kind] = P.generations(kind, seed, gens, copies, live, H, past[-1][-1]["procedure"] if kind == "heir" else None)
        print(seed, kind, [s.get("scores", [None])[s.get("chosen", 0)] for s in out["lineages"][kind]], {a: b for a, b in out["lineages"][kind][-1]["procedure"].items() if b != P.START[a]}, round(time.time() - t0), "s", flush=True)
    look = {"I0": P.START, **{f"{kind} {g}": out["lineages"][kind][g]["procedure"] for kind, G in LOOK.items() for g in G}}
    for a, p in look.items():
        k = repr(p)
        done[k] = done[k] if k in done else examine(p, seed, bank)
        out["exam"][a] = {"procedure": p, **done[k]}
        print(seed, a, {c: round(float(np.mean(v["gain"])), 3) for c, v in done[k].items()}, round(time.time() - t0), "s", flush=True)
    out["swap"] = swap(P.START, look["carried 3"], seed)
    print(seed, "swap", {k: round(float(np.mean(v)), 3) for k, v in out["swap"].items()}, flush=True)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"procedures_{seed}", out)
