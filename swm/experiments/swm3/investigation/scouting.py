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
from swm2.investigation import supervision as SV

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


def judge(w, I, pairs, own, lib, least=0.2):
    """What the pair that the learner's own error prefers is worth on independent rows."""
    c = int(np.argmax(own)) if len(own) else -1
    if c < 0 or not own[c] > least:
        return 0.0
    k, slot = K.heads(lib)[pairs[2][c]]
    a = [w.Z[0, v] for v in K.PLACES[pairs[1][c]][:U.size(lib[k])[0] - 1]]
    a.insert(slot, I[pairs[0][c]])
    return round(float(w.outcomes(np.array([[0, 0, 0, 0]]), U.apply(lib[k], a, w.n)[None])["gain"][0]), 4)


def alternate(w, I, many, seed=0, clock=np.inf, start=None):
    """Conventional search over pairs at a given number of candidates or CPU seconds: from a random pair change one half at a time to the best choice, start again when nothing improves.
    ``start``: inner computations to begin with instead of random ones; the search ends when they are used up."""
    ok, r, got, spent, t0 = K.allowed(w.library), S.rng("alternate", seed, len(I)), [], 0, time.process_time()
    on = lambda: spent < many and time.process_time() - t0 < clock
    P_, Q_ = np.nonzero(ok)
    todo = None if start is None else list(dict.fromkeys(int(c) for c in start))
    while (on() or not got) and (todo is None or todo):
        c, last = int(r.integers(len(I))) if todo is None else todo.pop(0), -np.inf
        while on() or not got:
            a = (np.full(len(P_), c), P_, Q_)                                                # best use of this inner computation
            v = K.exact(w, 0, I, a)
            j = int(np.argmax(v))
            p, q = P_[j], Q_[j]
            b = (np.arange(len(I)), np.full(len(I), p), np.full(len(I), q))                  # best inner computation for this use
            u = K.exact(w, 0, I, b)
            c, spent = int(np.argmax(u)), spent + len(P_) + len(I)
            got.append((c, p, q, float(u[c])))
            if u[c] <= last + 1e-9:
                break
            last = u[c]
    z = np.array(got)
    return tuple(z[:, k].astype(int) for k in range(3)), z[:, 3]                             # at least one round, whatever the clock says


def named(w, I, ix, what, lib):
    """Pairs in the form of ``World.outer`` -> (inner numbers, places, heads)"""
    H, ok, out = K.heads(lib), K.allowed(lib), []
    for c, (k, slot, rest) in zip(ix, what):
        q = H.index((k, slot))
        out.append((int(c), next(z for z, x in enumerate(K.PLACES) if ok[z, q] and x[:len(rest)] == tuple(int(v) for v in rest)), q))
    return tuple(np.array(v) for v in zip(*out))


def guided(net, w, I, many=512, repair=3):
    """The filters name pairs, the exact error of the learner orders them, and the best few inner computations start a short alternating search."""
    pr = K.propose(net, w, 0, I, many)
    v = K.exact(w, 0, I, pr)
    if not repair:
        return pr, v
    start = list(dict.fromkeys(pr[0][np.argsort(-v)].tolist()))[:repair]
    p2, v2 = alternate(w, I, np.inf, start=start)
    return tuple(np.r_[x, y] for x, y in zip(pr, p2)), np.r_[v, v2]


def alone(seed=0, sizes=(16, 48, 96), n=48, count=24, steps=5000, rank=384, full=(24, 24, 8), kind="nest2", noise=0.2, least=0.2):
    """One lasting memory that grows (mechanisms of the examination half of the stock), many tasks per size. The learner makes its memory searchable by practising on it alone; no task is
    needed for that. Every arm proposes pairs, the learner's own exact error chooses among them, independent rows judge the choice.
      filters    network trained from new weights on this memory, its best three proposals repaired by a short alternating search;   ``filters bare``: without the repair
      grown      the network of the smaller memory with new heads and a third of the practice
      other      filters of a memory with other computations (same number and shapes of heads), same repair: what is known must be about this memory
      full       all pairs (the first ``full`` tasks of a size)
    Conventional rivals, each for the CPU time that ``filters`` needed on the same task:
      alternate          from random inner computations
      screen             every outer computation on the inner ones in the order of their best single operation
      screen alternate   alternating search from the inner computations in that order"""
    out, t0, old = {}, time.time(), None
    stock = P.pick(1, ("alone", seed), 10 ** 6)                                              # the whole examination half in the order of this seed
    for size, nf in zip(sizes, full):
        lib, foreign, nets, meta = stock[:size], [], {}, {}
        for t in lib:                                                                        # the same number of arguments, another computation
            foreign.append(next(q for q in stock[max(sizes):] if U.size(q)[0] == U.size(t)[0] and q not in foreign))
        for a in ("filters", "grown", "other"):
            if a == "grown" and old is None:
                continue
            SV.breathe()
            torch.manual_seed(seed + 1000 * (a == "other"))
            net, t = K.Filters(len(K.heads(lib)), rank=rank), time.process_time()
            if a == "grown":
                with torch.no_grad():
                    net.one.load_state_dict(old.one.state_dict())
                    net.W[:len(old.W)] = old.W
            h = K.distil(net, foreign if a == "other" else lib, steps // 3 if a == "grown" else steps, seed)
            meta[a], nets[a] = {"practice_cpu_s": round(time.process_time() - t, 1), "learning": h}, net.eval()
            torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/filters_{a}_{size}_{seed}.pt")
        old = nets.get("grown", nets["filters"])
        names = [*nets, "filters bare", "alternate", "screen", "screen alternate", "full"]
        R = {a: {"gain": [], "own": [], "cost": [], "cpu_s": []} for a in names}

        def note(a, w, I, f):
            c0, t = w.cost["candidates"], time.process_time()
            pairs, own = f()
            R[a]["cpu_s"].append(round(time.process_time() - t, 4)), R[a]["cost"].append(int(w.cost["candidates"] - c0))
            R[a]["own"].append(round(float(own.max()), 4)), R[a]["gain"].append(judge(w, I, pairs, own, lib, least))

        def blocks(w, I, clock):
            t, g, what, k = time.process_time(), np.zeros(0), [], 0
            ix = np.argsort(-K.screen(w, 0, I), kind="stable")
            while k < len(ix) and (k == 0 or time.process_time() - t < clock):
                u, x = w.outer(0, I[ix[k:k + 32]])
                g, what, k = np.r_[g, u], what + x, k + 32
            return named(w, I, ix, what, lib), g

        def climbs(w, I, clock):
            t = time.process_time()
            ix = np.argsort(-K.screen(w, 0, I), kind="stable")
            return alternate(w, I, np.inf, clock=max(1e-6, clock - (time.process_time() - t)), start=ix)
        for q in range(count):
            w = Y.tasks(("alone", seed, size, q), 1, n, lib, kind, library=lib, noise=noise)
            I, _ = w.inner(0)
            for a, net in nets.items():
                note(a, w, I, lambda: guided(net, w, I))
            clock = R["filters"]["cpu_s"][-1]
            note("filters bare", w, I, lambda: guided(nets["filters"], w, I, repair=0))
            note("alternate", w, I, lambda: alternate(w, I, np.inf, seed, clock))
            note("screen", w, I, lambda: blocks(w, I, clock))
            note("screen alternate", w, I, lambda: climbs(w, I, clock))
            if q < nf:
                def everything():
                    g, what = w.outer(0, I)
                    j = int(np.argmax(g))
                    return named(w, I, [j], [what[j]], lib), g[[j]]
                note("full", w, I, everything)
        out[size] = {"arms": R, "meta": meta, "library": [str(t) for t in lib]}
        print("alone", seed, size, {a: (round(float(np.mean(v["gain"])), 2), f'{np.mean(v["cost"]):.2g}', round(float(np.mean(v["cpu_s"])), 2)) for a, v in R.items()},
              "| first", nf, {a: round(float(np.mean(R[a]["gain"][:nf])), 2) for a in nets}, {a: m["practice_cpu_s"] for a, m in meta.items()}, round(time.time() - t0), "s", flush=True)
    M.save(f"scouting_alone_{seed}", {"seed": seed, "n": n, "sizes": list(sizes), "full": list(full), "steps": steps, "rank": rank, "exam": out, "wall_s": round(time.time() - t0)})


def growth(seed=0, sizes=(4, 16, 48), n=48, count=24, nets=None, keeps=(8, 32), noise=0.2):
    """A memory that grows over a life: ``size`` stored mechanisms, a task that needs two of them, one inside the other. Trying every pair costs size squared, and the best of ever more
    wrong pairs looks ever better. For every scout: independent gain of the pair that the learner's own error prefers among the scout's first ``keep`` inner computations, and its price.
    ``nets``: {name: checkpoint} of trained scouts."""
    scouts, out, t0 = dict(CONVENTIONAL), {}, time.time()
    for name, p in (nets or {}).items():
        z = torch.load(p, weights_only=False)
        net = K.Scout(**z["cfg"])
        net.load_state_dict(z["state"])
        scouts[name] = K.learned(net.eval())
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
