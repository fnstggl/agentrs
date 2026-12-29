"""Packet V6, a nameless bank of operations (R000051/F98, results/swm3/v3cpu/DESIGN_LINKED.md, second part)
  bank.py pack KEY GROUPS PUBLIC REPLIES PRIVATE ; bank.py own PUBLIC REPLIES PRIVATE ANSWERS [FROM TO] (the private file for the ceilings only) ; bank.py join ANSWERS PART ...
  bank.py dev GROUPS SALT ANSWERS ; bank.py judge PUBLIC PRIVATE ANSWERS [MORE ...]"""
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]

import roles as RS                                                                           # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import bank as BK, linked as LK, pins, revise as RV, space as SP             # noqa: E402
from swm2.v3cpu import roles as RO                                                           # noqa: E402

ROOM = RS.ROOM
WORDS = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "WORDS_V5.npz")
SETS = ("fresh", "all rows")                                                                 # the readout is fitted on the 32 rows of the recipient; on the donor's rows as well
OWN = ("choice", "mixture", "crossed choice", "crossed mixture", "blind", "donor's nodes")
TOLD = ("matched", "true")
ARMS = ("no operations", *(f"{s}: {a}" for s in SETS for a in (*OWN, *TOLD)))
KEEP, FITS = (-1, 0, 0, 1), 16                                                                # as many candidates at most are fitted for a mixture; the rest has no weight worth it


def points(n=64):
    """Tables of points of the learned space drawn from its prior: operations nobody needed"""
    s, (a, b) = SP.load("space.waves12"), np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    Z = torch.randn(n, s.d, generator=torch.Generator().manual_seed(77))
    return np.stack([SP.Point(s, z)(a.ravel(), b.ravel()).reshape(a.shape) for z in Z]).astype(np.float32)


def quick(Z, y, k, w=.6, noise=.3):
    """A small kernel readout for searching -> function of rows"""
    G = lambda A: np.exp(-np.maximum((A ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * A @ Z.T, 0) / (2 * w * w))
    B = np.linalg.solve(G(Z) + noise * np.eye(len(Z)), np.eye(k)[y] - 1 / k)

    def f(A):
        q = np.exp(4 * G(A) @ B)
        return .98 * q / q.sum(1, keepdims=True) + .02 / k
    return f


def tuned(Z, y, k):
    """The same with width and noise chosen by one half of the rows foretelling the other"""
    h = len(y) // 2
    s = lambda w, e: RV.loss(quick(Z[:h], y[:h], k, w, e)(Z[h:]), y[h:]) + RV.loss(quick(Z[h:], y[h:], k, w, e)(Z[:h]), y[:h])
    return quick(Z, y, k, *min(itertools.product((.2, .4, .8), (.1, .5)), key=lambda q: s(*q)))


def donors(X, y, k, bank, pairs, rows=384):
    """Which tables, read in which order, did the donor use? One node after the other, twice, by how well half of the donor's rows foretells the other half (a sign makes no difference to a readout) -> [(table, order), (table, order)]"""
    V = [[(np.clip(BK.read(t, X[:rows], p, o), -4, 4)) for t in bank for o in (0, 1)] for p in pairs]
    h, best = rows // 2, [None, None]
    raw = [X[:rows][:, list(p)] for p in pairs]
    score = lambda Z: RV.loss(quick(Z[:h], y[:h], k)(Z[h:]), y[h:rows]) + RV.loss(quick(Z[h:], y[h:rows], k)(Z[:h]), y[:h])
    for node in (0, 1, 0, 1):
        other = raw[1 - node] if best[1 - node] is None else V[1 - node][best[1 - node]][:, None]
        best[node] = int(np.argmin([score(np.c_[v, other]) for v in V[node]]))
    return [(b // 2, b % 2) for b in best]


def one(D, bank, slots, r, host, heard, told):
    k, first, lot, at, pairs = D.k, D.pub["first"], D.pub["lots"][D.far], D.pub["asked"][r], np.asarray(slots).reshape(2, 2)
    rows = np.r_[first, lot]
    y, z = (np.r_[D.pub["first_y"], h[r, D.far]].astype(int) for h in (host, heard))
    X, dy = D.X.astype(float), D.pub["donor_y"].astype(int)
    if "nodes" not in D.__dict__:
        D.nodes = donors(X[:RV.DONOR], dy, k, bank, pairs)
    base = [(bank[t], o, 1) for t, o in D.nodes]
    away = {"rows": ROOM.outside(D, rows), "at": ROOM.outside(D, at)}
    J = {"rows": rows, "at": at, "donor": np.arange(RV.DONOR)}

    def see(j, nodes, new=None):
        """Quantities of both nodes; outside, node ``new[0]`` holds the table ``new[1]`` read in the order ``new[2]`` with the sign ``new[3]``"""
        q = np.stack([BK.read(t, X[J[j]], p, o, s) for (t, o, s), p in zip(nodes, pairs)], 1)
        if new is not None and j != "donor":
            q[:, new[0]] = np.where(away[j], BK.read(new[1], X[J[j]], pairs[new[0]], new[2], new[3]), q[:, new[0]])
        return np.clip(q, -4, 4)
    C = candidates(len(bank))
    change = lambda c: None if c[0] < 0 else (c[0], bank[c[1]], *c[2:])
    steps = [np.arange(i, i + RV.LOT) for i in range(RV.FIRST, len(rows), RV.LOT)]
    raw = X[rows].astype(np.float32)
    none = {w: sum(np.log(ROOM.fitted(raw[:i[0]], v[:i[0]], k)(raw[i])[np.arange(RV.LOT), v[i]]).sum() for i in steps) for w, v in (("own", y), ("crossed", z))}
    out, picks = {"no operations": ROOM.fitted(raw, y, k)(X[at].astype(np.float32))}, []
    kept = tuned(see("donor", base)[:640], dy[:640], k)                                      # the donor's readout on its own nodes
    Q = {c: (see("rows", base, change(c)), see("at", base, change(c))) for c in C}
    for s in SETS:
        def fit(R, A, donor):
            if s == "fresh":
                return ROOM.fitted(R.astype(np.float32), y, k)(A.astype(np.float32))
            return ROOM.fitted(np.r_[donor, R].astype(np.float32), np.r_[dy, y], k)(A.astype(np.float32))
        d0, P = see("donor", base), {len(C): out["no operations"]}

        def p(i):
            if i not in P:
                P[i] = fit(*Q[C[i]], d0)
            return P[i]
        ev = {}
        for w, v in (("own", y), ("crossed", z)):
            if s == "fresh":
                e = [sum(np.log(quick(Q[c][0][:i[0]], v[:i[0]], k)(Q[c][0][i])[np.arange(RV.LOT), v[i]]).sum() for i in steps) for c in C]
            else:
                e = [np.log(kept(Q[c][0][RV.FIRST:])[np.arange(len(lot)), v[RV.FIRST:]]).sum() for c in C]
            prior = [np.log(.4), *[np.log(.4 / (len(C) - 1))] * (len(C) - 1), np.log(.2)]     # keep, one of the replacements, another law: fixed before any number
            ev[w] = np.array([*e, none[w]]) + prior
        def mixed(e):
            """The candidates with the largest weights, together as good as all"""
            top = np.argsort(-e)[:FITS]
            q = np.exp(e[top] - e[top].max())
            return sum(a * p(int(i)) for a, i in zip(q / q.sum(), top) if a > 1e-3) / (q / q.sum())[q / q.sum() > 1e-3].sum()
        i, j = int(ev["own"].argmax()), int(ev["crossed"].argmax())
        some = np.random.default_rng(int(D.pub["seed"]) % 2 ** 32).permutation(np.arange(1, len(C)))[:FITS]
        got = {"choice": p(i), "mixture": mixed(ev["own"]), "crossed choice": p(j), "crossed mixture": mixed(ev["crossed"]), "blind": sum(p(int(q)) for q in some) / FITS, "donor's nodes": p(0)}
        for a in TOLD:
            nodes, new = told[a]
            got[a] = fit(see("rows", nodes, new), see("at", nodes, new), see("donor", nodes))
        out |= {f"{s}: {a}": p for a, p in got.items()}
        picks.append((i, j))
    return out, np.array(picks), np.array(D.nodes)


def candidates(n):
    """Nothing replaced, or in one node one of the tables, in one of two orders, as it is or its negative"""
    return [KEEP, *itertools.product((0, 1), range(n), (0, 1), (1, -1))]


def ceilings(bank, prv, g, kind):
    """What the host would say: the words standing for the operations by name (the first of the two), and the operations themselves. In a law that holds nothing is replaced"""
    ops, node, new, what = prv["ops"][g], int(prv["node"][g]), str(prv["new"][g]), prv["what"][g]
    word = lambda o: (lambda t: (t, *BK.turned(t, o)))(bank[int(np.flatnonzero(what == o)[0])])
    on = kind in ("operation replaced", "no value")
    return {"matched": ([word(o) for o in ops], (node, *word(new)) if on else None), "true": ([(BK.true(o), 0, 1) for o in ops], (node, BK.true(new), 0, 1) if on else None)}


def own(pub, rep, prv, answers=None, a=0, b=None):
    G = np.arange(len(pub["seed"]))[int(a):None if b is None else int(b)]
    lp, picks, nodes, t = np.full((len(ARMS), len(G), 4, RV.ASKED, 4), -np.inf, np.float32), np.zeros((len(G), 4, 2, 2), np.uint8), np.zeros((len(G), 2, 2), np.uint8), time.process_time()
    for j, g in enumerate(G):
        ROOM._CACHE.clear()
        D = ROOM.Known({q: pub[q][g] for q in ("seed", "d", "k", "donor_y", "first", "first_y", "lots", "asked")})
        for r in range(4):
            p, picks[j, r], nodes[j] = one(D, pub["bank"][g], pub["slots"][g], r, rep["replies"][g], rep["crossed"][g], ceilings(pub["bank"][g], prv, g, BK.KINDS[prv["kind"][g, r]]))
            for i, n in enumerate(ARMS):
                q = np.clip(p[n], 1e-6, None)
                lp[i, j, r, :, :D.k] = np.log(q / q.sum(1, keepdims=True))
        print(g, round(time.process_time() - t), flush=True)
    out = dict(logp=lp.astype(np.float16), arms=np.array(ARMS), picks=picks, nodes=nodes, groups=G, seconds=np.array(time.process_time() - t))
    if answers:
        np.savez_compressed(answers, **out)
    return out


def join(out, *parts):
    A = sorted((dict(np.load(p)) for p in parts), key=lambda z: z["groups"][0])
    assert (np.concatenate([z["groups"] for z in A]) == np.arange(sum(len(z["groups"]) for z in A))).all()
    np.savez_compressed(out, logp=np.concatenate([z["logp"] for z in A], 1), arms=A[0]["arms"], seconds=sum(z["seconds"] for z in A), **{q: np.concatenate([z[q] for z in A]) for q in ("picks", "nodes", "groups")})


def judged(pub, prv, *answers):
    arms, lp = [str(a) for z in answers for a in z["arms"]], np.concatenate([z["logp"].astype(np.float32) for z in answers])
    L = LK.losses(pub, prv, lp - np.logaddexp.reduce(lp, -1, keepdims=True))
    x, new = "operation replaced", prv["new"].astype(str)
    c = lambda a, b, kind=x, side="outside", g=slice(None): RV.interval((L[side][arms.index(b)] - L[side][arms.index(a)])[g, BK.KINDS.index(kind)])
    o = {"groups": len(new), "loss (inside, outside)": {a: {q: [round(float(np.nanmean(L[s][i][:, j])), 3) if np.isfinite(L[s][i][:, j]).any() else None for s in ("inside", "outside")] for j, q in enumerate(BK.KINDS)} for i, a in enumerate(arms)}}
    for s in SETS:
        n = lambda a: f"{s}: {a}"
        o[s] = {f"{a} over {b}": c(n(a), b if b in arms else n(b)) for a, b in (("matched", "donor's nodes"), ("matched", "no operations"), ("true", "matched"), ("choice", "donor's nodes"), ("choice", "no operations"), ("choice", "crossed choice"), ("choice", "blind"),
                                                                              ("mixture", "choice"), ("mixture", "crossed mixture"), ("mixture", "donor's nodes"), ("mixture", "no operations"), ("matched", "mixture"))}
        o[s]["mixture over donor's nodes, by kind"] = {q: c(n("mixture"), n("donor's nodes"), q) for q in BK.KINDS[:3]}
        o[s]["mixture over no operations, by kind"] = {q: c(n("mixture"), "no operations", q) for q in BK.KINDS[:3]}
        o[s]["by the operation that is needed"] = {q: {"groups": int((new == q).sum()), **{f"{a} over donor's nodes": c(n(a), n("donor's nodes"), g=new == q) for a in ("matched", "choice", "mixture", "true")}} for q in BK.OPS if (new == q).sum() > 1}
    if "picks" in answers[0]:
        A, C = answers[0], [*candidates(BK.SIZE), "none"]
        hit = {s: {q: [0, 0, 0, 0] for q in BK.KINDS} for s in SETS}
        for g in range(len(new)):
            for r in range(4):
                for i, s in enumerate(SETS):
                    p, h = C[A["picks"][g, r, i, 0]], hit[s][BK.KINDS[prv["kind"][g, r]]]
                    h[0] += p == KEEP
                    h[1] += p == "none"
                    h[2] += p not in (KEEP, "none") and p[0] == int(prv["node"][g])
                    h[3] += p not in (KEEP, "none") and p[0] == int(prv["node"][g]) and str(prv["what"][g][p[1]]) == new[g]
        o["share of recipients: kept, another law, right node replaced, by a word of the right operation"] = {s: {q: [round(v / len(new), 2) for v in h] for q, h in H.items()} for s, H in hit.items()}
        o["donor's nodes found by name"] = round(float(np.mean([[str(prv["what"][g][A["nodes"][g, j, 0]]) == str(prv["ops"][g, j]) for j in (0, 1)] for g in range(len(new))])), 3)
    return o


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a, load = sys.argv[2:], lambda f: dict(np.load(f))
    if sys.argv[1] == "pack":
        secret = open(a[0], "rb").read()
        P = BK.pack(secret, a[1], E.HELD_FAM, load(WORDS), points())
        for f, d in zip(a[2:5], P):
            np.savez_compressed(f, **d)
        print(json.dumps({"groups": int(a[1]), **{f"{n}_digest": ROOM.digest(d) for n, d in zip(("public", "replies", "private"), P)}, "key_sha256": hashlib.sha256(secret).hexdigest()}, indent=1))
    elif sys.argv[1] == "dev":
        pub, rep, prv = BK.pack(("dev", a[1]), a[0], E.TRAIN_FAM, load(WORDS), points())
        print(json.dumps({"read_with": receipt, **judged(pub, prv, own(pub, rep, prv, a[2]))}, indent=1))
    elif sys.argv[1] == "own":
        own(load(a[0]), load(a[1]), load(a[2]), *a[3:])
    elif sys.argv[1] == "join":
        join(*a)
    else:
        print(json.dumps({"read_with": receipt, "answers_sha256": [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in a[2:]], **judged(load(a[0]), load(a[1]), *(load(f) for f in a[2:]))}, indent=1))
