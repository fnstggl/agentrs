"""Improvers I0 to I3 on ladder worlds (swm2.investigation.ladder): the output of every generation is the tool of the next one. Arms and controls are described there.

A record holds, per lineage: what every stage found, candidates looked at, tools after every stage; and the examination of learners that receive the tools: fresh tasks of every
level from 48 rows, and ``new``: mechanisms composed of the same parts in pairs that no task of the experience ever held. ``producers``: every generation gets the SAME stage of
experience and an empty store; the learner is given only what this improver made of it (matched comparison of improvers as improvers)."""
import time

import numpy as np

from swm2.investigation import ladder as L
from swm2.investigation import memory as Y
from swm2.investigation import meta as M
from swm2.investigation import sources as S

SIZE, HAND, EXTRA = 12, 20, 2                                                                                    # tools at hand at any time


def matched(seed, count=32, each=16):
    """The comparison of improvers once more, with the right count of what they looked at. In the records of ``run`` made before 2026-12-27 16:30 UTC the count of the examination had
    overwritten the count of the improver (same field name). Every improver is replayed: discoveries, their number, the learners' results and the count of the examination must be those of the
    record. One that stopped after 12 repeats with less computation than a later one goes on with the next fresh tools until it has as much, as registered."""
    import ast
    import json
    import os
    x, W, t0 = json.load(open(os.path.join(M.RUNS, f"climbing_{seed}.json"))), L.ladder(seed), time.time()
    if [[str(t) for t in l] for l in W] != x["mechanisms"]:
        raise RuntimeError("another ladder than in the record")
    tools, out = [[ast.literal_eval(t) for t in a] for a in x["lineages"]["recursive"]["after"]], {"seed": seed, "producers": {}}
    for h in range(1, len(W)):
        most = 0
        for g in (3, 2, 1, 0):
            name, key, t = f"I{g} on level {h + 1}", (seed, h, "again"), time.process_time()
            use, store = tools[g - 1] if g else L.chance((seed, "p", h), SIZE + EXTRA), Y.Memory()
            state = lambda: {"store": [str(t) for t in store.library(99)], "found": L.found(store, W[h], 99), **L.examine(store.library(HAND), (seed, "made", h), W[h], each)}
            c = search_on(use, store, key, W[h], count, most)
            now = state()
            if now != x["producers"][name]:
                raise RuntimeError(f"{name}: the replay differs from the record in {[k for k in now if now[k] != x['producers'][name].get(k)]}")
            k = 12
            while c < most:
                store.log["tasks"] = 0
                c, k = c + L.improve([*use, *L.chance((*key, "again", k), SIZE + EXTRA)], store, key, W[h], count), k + 1
            e = state() if k > 12 else now
            out["producers"][name] = {**e, "examination": e["candidates"], "candidates": c, "went on": k - 12, "cpu_s": round(time.process_time() - t, 1)}
            most = max(most, c)
            print(seed, name, "looked at", c, "of at least", most, "went on", k - 12, round(time.time() - t0), "s", flush=True)
    M.save(f"climbing_matched_{seed}", out)


def search_on(tools, store, key, mechs, count, match, most=12):
    """One stage; whoever has looked at fewer than ``match`` candidates goes through the same tasks again with fresh random tools added, until it has. (Without that a search that finds
    nothing stops early and has had less computation than a successful one.)"""
    start = store.log["tasks"]
    c, k = L.improve(tools, store, key, mechs, count), 0
    while c < match and k < most:
        store.log["tasks"] = start                                                           # the same tasks keep their numbers: seeing one twice is not support from two
        c, k = c + L.improve([*tools, *L.chance((*key, "again", k), SIZE + EXTRA)], store, key, mechs, count), k + 1
    return c


def lineage(kind, key, W, count, given=None, match=None):
    """``given``: tools per stage that come from elsewhere (unrelated). ``match``: candidates per stage that must at least be looked at. -> (record, tools after every stage)"""
    store, after, rec = Y.Memory(), [], []
    for g, mechs in enumerate(W):
        tools = {"recursive": after[-1] if after else [], "first": after[0] if after else [], "ancestor": L.chance((*key, g), SIZE + EXTRA) if g else [], "unrelated": (given or [None] * 9)[g] or []}[kind]
        t = time.process_time()
        c = search_on(tools, store, (*key, g), mechs, count, match[g] if match else 0)
        after.append(store.library(SIZE))
        rec.append({"stage": g + 1, "tools": len(tools), "found": L.found(store, mechs, 99), "at hand": L.found(store, mechs, SIZE), "candidates": c, "cpu_s": round(time.process_time() - t, 1), "store": [str(t) for t in store.library(99)]})
    after.append(store.library(HAND))                                                        # what a learner is given in the end: more than an improver searches with
    return {"stages": rec, "after": [[str(t) for t in a] for a in after]}, after


def unseen(seed, W):
    """New mechanisms from known parts: pairs of level g parts that the ladder did not use. {level: trees}"""
    r, out = S.rng("ladder new", seed), {}
    known = [t for l in W for t in l]
    for g in (1, 2):
        got = []
        for _ in range(4000):
            i, j = r.permutation(len(W[g]))[:2]
            t = L.U.put(W[g][i], [W[g][j], 1] if r.random() < 0.5 else [1, W[g][j]])
            v = Y.behaviour(t)[0]
            if np.isfinite(v).all() and v.std() > 0.5 and np.abs(v - v.mean()).max() < 6 * v.std() and L.explained(v, [*W[g], *got]) < 0.6 and not any(Y.alike(t, q, 0.8) for q in [*known, *got]):
                got.append(t)
                if len(got) == 3:
                    break
        out[f"new {g + 2}"] = got
    return out


def run(seed=0, count=32, each=16, flat=True, producers=True):
    t0 = time.time()
    W, other = L.ladder(seed), L.ladder(seed + 5000)
    if W is None or other is None:
        raise RuntimeError(f"seed {seed} gives no complete ladder")
    new, out, tools = unseen(seed, W), {"seed": seed, "mechanisms": [[str(t) for t in l] for l in W], "lineages": {}, "exam": {}}, {}
    for kind in ("recursive", "ancestor", "first"):
        out["lineages"][kind], tools[kind] = lineage(kind, (seed,), W, count, match=[s["candidates"] for s in out["lineages"]["recursive"]["stages"]] if kind != "recursive" else None)
        print(seed, kind, [(s["found"], s["at hand"], s["candidates"]) for s in out["lineages"][kind]["stages"]], round(time.time() - t0), "s", flush=True)
    _, theirs = lineage("recursive", (seed + 5000,), other, count)
    out["lineages"]["unrelated"], tools["unrelated"] = lineage("unrelated", (seed,), W, count, given=[[]] + theirs[:3], match=[s["candidates"] for s in out["lineages"]["recursive"]["stages"]])
    print(seed, "unrelated", [(s["found"], s["at hand"], s["candidates"]) for s in out["lineages"]["unrelated"]["stages"]], round(time.time() - t0), "s", flush=True)
    cells = {**{f"level {g + 1}": W[g] for g in range(len(W))}, **{k: v for k, v in new.items() if v}}
    final = {**{k: v[-1] for k, v in tools.items()}, "nothing": [], "I1": tools["recursive"][0], "I2": tools["recursive"][1], "I3": tools["recursive"][2], **({"true": [t for l in W for t in l][:16]} if seed < 1000 else {})}      # privileged ceiling: development worlds only
    for k, t in final.items():
        out["exam"][k] = {c: L.examine(t, (seed, c), m, each) for c, m in cells.items()}
        print(seed, "exam", k, {c: round(float(np.mean(v["gain"])), 2) for c, v in out["exam"][k].items()}, round(time.time() - t0), "s", flush=True)
    for k, f in (("conventional", L.examine_conventional), ("exhaustive", L.examine_exhaustive)):      # without any memory, on the same tasks
        out["exam"][k] = {c: f((seed, c), m, each if k == "conventional" else 8) for c, m in cells.items() if k == "conventional" or c in ("level 2", "level 3", "level 4")}
        print(seed, "exam", k, {c: round(float(np.mean(v["gain"])), 2) for c, v in out["exam"][k].items()}, round(time.time() - t0), "s", flush=True)
    if producers:
        out["producers"] = {}
        for h in range(1, len(W)):
            most = 0
            for g in (3, 2, 1, 0):                                                           # the latest first: every earlier improver gets at least as much computation as all later ones
                use, store = tools["recursive"][g - 1] if g else L.chance((seed, "p", h), SIZE + EXTRA), Y.Memory()
                c = search_on(use, store, (seed, h, "again"), W[h], count, most)
                most = max(most, c)
                made = store.library(HAND)
                out["producers"][f"I{g} on level {h + 1}"] = {"store": [str(t) for t in store.library(99)], "found": L.found(store, W[h], 99), **L.examine(made, (seed, "made", h), W[h], each), "candidates": c}
            print(seed, "producers", h + 1, {g: (out["producers"][f"I{g} on level {h + 1}"]["found"], round(float(np.mean(out["producers"][f"I{g} on level {h + 1}"]["gain"])), 2)) for g in range(4)}, round(time.time() - t0), "s", flush=True)
    if flat:
        F, out["flat"] = L.ladder(seed, flat=True), {}
        out["flat_mechanisms"] = [[str(t) for t in l] for l in F or []]
        for kind in ("recursive", "ancestor") if F else ():
            r, t = lineage(kind, (seed, "flat"), F, count, match=[s["candidates"] for s in out["flat"]["recursive"]["stages"]] if kind == "ancestor" else None)
            out["flat"][kind] = {**r, "exam": {f"level {g + 1}": L.examine(t[-1], (seed, "flat", g), F[g], each) for g in range(len(F))}}
            print(seed, "flat", kind, [(s["found"], s["candidates"]) for s in r["stages"]], {c: round(float(np.mean(v["gain"])), 2) for c, v in out["flat"][kind]["exam"].items()}, round(time.time() - t0), "s", flush=True)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"climbing_{seed}", out)
