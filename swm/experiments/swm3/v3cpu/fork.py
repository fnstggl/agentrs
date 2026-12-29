"""Packet V8 (results/swm3/v3cpu/DESIGN_FORK.md)
  fork.py practice OUT DIR SALT KEY EACH          an open packet with all keys from the lives in DIR (founder.py), operations POPULATION_<SALT>.json
  fork.py own PUBLIC REPLIES OUT.npz              my ordinary arms, from what is open
  fork.py judge PUBLIC PRIVATE FILE.npz ...       losses of all arms in the files, contrasts of mine"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import bank as BK, fork as FK, pins, recognise as RC, revise as RV, ripen as RI, roles as RO, sharpen as SH, swap, unitbelief as UB   # noqa: E402

GRID = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


def histories(d):
    """Lives of founder.py -> words[history][state][name], how often each was used"""
    words, use = [], []
    for s in range(len(glob.glob(os.path.join(d, "life.*.json")))):
        z, L = np.load(os.path.join(d, f"words.{s}.npz")), json.load(open(os.path.join(d, f"life.{s}.json")))
        words.append({a: {q.split("|")[1]: z[q] for q in z.files if q.startswith(a + "|")} for a in FK.STATE.values()})
        use.append({a: {m: len(v) for m, v in L["kin"][a].items()} for a in FK.STATE.values()})
    return words, use


def practice(out, d, salt, key, each):
    import founder as FO
    words, use = histories(d)
    F = [FO.operations(salt, s) for s in range(len(words))]
    pub, host, prv = FK.pack(key, int(each), E.HELD_FAM, F, words, use)
    pub["bank"] = pub["bank"].astype(np.float16).astype(np.float32)
    np.savez_compressed(out, **BK.compact(pub, 0), **host, **{f"key_{q}": v for q, v in prv.items()})


def _values(tables, X, cols):
    """[places x 2 orders, rows]: every word of a bank on a pair of columns, both ways round, in units of its own"""
    out = []
    for t in tables:
        m, s = BK.units(t)
        for a, b in (cols, cols[::-1]):
            out.append(np.clip((swap.read(t, X[:, a], X[:, b]) - m) / s, -4, 4))
    return np.stack(out).astype(np.float32)


def _donor(tables, D, y, k, bindings, rows=384):
    """The donor's rows read with a bank: binding, words and orders by left-out evidence. The node both bindings share is read once -> loss, binding, (word, word)"""
    best, t = None, torch.as_tensor(y[:rows].astype(int))
    for b, B in enumerate(bindings):
        V = [torch.as_tensor(_values(tables, D[:rows], p)) for p in B]
        one = [RI.losses(v[..., None], t, k) for v in V]
        top = [o.argsort()[:6].tolist() for o in one]
        P = [(i, j) for i in top[0] for j in range(len(V[1]))] + [(i, j) for j in top[1] for i in range(len(V[0])) if i not in top[0]]
        l = RI.losses(torch.stack([torch.stack([V[0][i], V[1][j]], -1) for i, j in P]), t, k)
        i = int(l.argmin())
        if best is None or float(l[i]) < best[0]:
            best = (float(l[i]), b, P[i])
    return best


def arms(pub, host, g, draws=128, told=None):
    """Every ordinary arm for both recipients of group g -> [{name: probabilities [256, k]}] x 2, facts. The donor is read once a bank, his law is one solve. Rows 1 to 8 and questions inside the border follow the donor's
    binding, what is beyond it one of the two. ``told``: the judge's operations and binding as one more source, for a ceiling"""
    k, d = int(pub["k"][g]), int(pub["d"][g])
    y, yd, B = host["replies"][g].astype(int), pub["donor_y"][g].astype(int), [tuple(map(tuple, b)) for b in pub["bindings"][g].tolist()]
    D = UB.seen(pub["donor_X"][g][:, :d].astype(float), FK.DONOR)
    rows, fy, A = np.r_[pub["first"][g], pub["lots"][g]][:, :d].astype(float), pub["first_y"][g].astype(int), pub["asked"][g][:, :d].astype(float)
    n = len(rows)
    U = np.c_[UB.seen(np.r_[rows, A], n), np.r_[np.zeros(FK.FIRST), np.ones(FK.PAID), pub["away"][g]]]                      # the last column says on which side of the border a row lies
    out, facts, cols = ({}, {}), ({}, {}), sorted({c for b in B for p in b for c in p})
    share = lambda e: np.exp(e - np.logaddexp.reduce(e))

    def both(name, see, b0, **more):
        """``see(binding, X)``: the two quantities (or the four columns) under a binding; ``b0`` the donor's"""
        law = UB.Law(see(b0, D), yd, k)
        view = [lambda X, b=b: np.where(X[:, -1:] > .5, see(b, X), see(b0, X)) if b != b0 else see(b0, X) for b in (0, 1)]
        point = [np.exp(law(v(U))) for v in view]
        ys = {("own", i): np.r_[fy, y[i]] for i in (0, 1)}
        S = {(i, b): UB.posterior(view[b], law, U, ys["own", i], n, cols, draws=draws) for i in (0, 1) for b in (0, 1)}
        prior = [UB.posterior(v, law, U, [], n, cols, draws=draws)[0] for v in view]
        for i in (0, 1):
            own = ys["own", i]
            w = {"own": share(np.array([S[i, b][1] for b in (0, 1)])), "crossed": share(np.array([S[1 - i, b][1] for b in (0, 1)])),
                 "point": share(np.array([np.log(p[np.arange(n), own]).sum() for p in point]))}
            fresh = []
            for b in (0, 1):
                m, Z = S[i, b][0].mean(0), U.copy()
                Z[:, cols] = (Z[:, cols] - m[:, 0]) * np.exp(-m[:, 1])
                V = view[b](Z)
                fresh.append(SH.readout(V[:n], own, k, V[n:]))
            belief = [UB.averaged(view[b], law, U[n:], S[i, b][0], cols) for b in (0, 1)]
            for fit, Q, v in (("belief", belief, "own"), ("units from inputs", [UB.averaged(view[b], law, U[n:], prior[b], cols) for b in (0, 1)], "own"), ("point", [p[n:] for p in point], "point"), ("own rows", fresh, "own")):
                put = lambda a, p: out[i].__setitem__(f"{name}: {fit}: {a}", p)
                put("keep", Q[b0])
                put("likelier", Q[int(w[v].argmax())])
                put("mixture", w[v][0] * Q[0] + w[v][1] * Q[1])
                if fit in ("belief", "own rows"):
                    put("rebind always", Q[1 - b0])
                    put("crossed", Q[int(w["crossed"].argmax())])
                    put("crossed mixture", w["crossed"][0] * Q[0] + w["crossed"][1] * Q[1])
            facts[i][name] = dict(donor=int(b0), weight=round(float(w["own"][1 - b0]), 4), **{q: int(v.argmax()) for q, v in w.items()}, **more)
    for j, bank in enumerate(FK.BANKS):
        T = pub["bank"][g, j]
        l, b0, q = _donor(T, D, yd, k, B)
        both(bank, lambda b, X, q=q, T=T: np.stack([_values(T[[q[m] // 2]], X, B[b][m])[q[m] % 2] for m in (0, 1)], 1), b0, words=[int(v) for v in q], loss=round(l, 4))
    if told is not None:
        T = np.stack([f(*GRID) for f in told[0]]).astype(np.float32)
        best = min((float(RI.losses(torch.as_tensor(np.stack([_values(T[[m]], D[:384], B[told[1]][m])[o[m]] for m in (0, 1)], 1)[None]), torch.as_tensor(yd[:384]), k)[0]), o) for o in ((0, 0), (0, 1), (1, 0), (1, 1)))
        both("true operations", lambda b, X, o=best[1]: np.stack([_values(T[[m]], X, B[b][m])[o[m]] for m in (0, 1)], 1), told[1])
    raw = lambda b, X: X[:, [c for p in B[b] for c in p]]
    e = [float(RI.losses(torch.as_tensor(raw(b, D)[None, :512]), torch.as_tensor(yd[:512]), k)[0]) for b in (0, 1)]
    both("no words", raw, int(np.argmin(e)))
    for i in (0, 1):
        out[i]["restart"] = SH.readout(U[:n, :-1], np.r_[fy, y[i]], k, U[n:, :-1])
    return out, facts


def own(public, replies, out, only=None):
    pub, host = BK.opened(dict(np.load(public))), dict(np.load(replies))
    G, names, P, F = len(pub["k"]), None, None, []
    for g in range(G) if only is None else only:
        two, facts = arms(pub, host, g)
        for i, (a, f) in enumerate(zip(two, facts)):
            if names is None:
                names = list(a)
                P = np.full((len(names), G, 2, 2 * FK.HALF, 4), 0., np.float32)
            for j, q in enumerate(names):
                P[j, g, i, :, :a[q].shape[1]] = a[q]
            F.append(dict(group=g, recipient=i, **f))
    P = np.maximum(P, 1e-6)
    np.savez_compressed(out, arms=np.array(names), logp=np.log(P / P.sum(-1, keepdims=True)).astype(np.float16), facts=json.dumps(F))


def contrasts(pub, prv, names, logp):
    L = FK.judge(pub, prv, logp)                                                             # [arms, groups, kinds, sides]
    h = pub["history"]
    H = sorted(set(h.tolist()))
    unit = lambda v: RV.interval([v[h == q].mean() for q in H])
    at = {a: L[i] for i, a in enumerate(names)}

    def over(a, b):
        d = at[b] - at[a]
        return {"both": unit(d[:, :, 2].mean(1)), "stable": unit(d[:, 0, 2]), "rebound": unit(d[:, 1, 2])}
    out = {"histories": len(H), "groups": len(h), "loss (stable, rebound, both; all questions)": {a: [round(float(v[:, 0, 2].mean()), 4), round(float(v[:, 1, 2].mean()), 4), round(float(v[..., 2].mean()), 4)] for a, v in at.items()}}
    m = lambda bank, fit, a: f"{bank}: {fit}: {a}"
    for fit in ("belief", "own rows"):
        q = out[fit] = {f"mixture over {a}": over(m("new", fit, "mixture"), m("new", fit, a)) for a in ("keep", "rebind always", "likelier", "crossed mixture")}
        q["likelier over crossed"] = over(m("new", fit, "likelier"), m("new", fit, "crossed"))
        for b in ("four", "replay", "foreign", "no words"):
            q[f"new over {b}, mixture"] = over(m("new", fit, "mixture"), m(b, fit, "mixture"))
        q["mixture over restart"] = over(m("new", fit, "mixture"), "restart")
    out["what the belief about units is worth, mixture"] = {f"{b}: {x} over {y}": over(m(b, x, "mixture"), m(b, y, "mixture")) for b in ("new", "no words") for x, y in (("units from inputs", "point"), ("belief", "units from inputs"), ("belief", "point"))}
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "practice":
        practice(*a[1:])
    elif a[0] == "own":
        own(*a[1:4])
    else:
        pub, prv = BK.opened(dict(np.load(a[1]))), dict(np.load(a[2]))
        prv = {q[4:]: v for q, v in prv.items() if q.startswith("key_")} or prv
        Z = [np.load(f) for f in a[3:]]
        names = [str(x) for z in Z for x in z["arms"]]
        lp = np.concatenate([z["logp"].astype(np.float32) for z in Z])
        print(json.dumps({"read_with": receipt, **contrasts(pub, prv, names, lp - np.logaddexp.reduce(lp, -1, keepdims=True))}, indent=1))
