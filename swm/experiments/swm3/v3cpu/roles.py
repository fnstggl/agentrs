"""Ordered edits after refitting (results/swm3/v3cpu/DESIGN_REVISE.md, fourth part)
  roles.py pack KEY GROUPS PUBLIC REPLIES PRIVATE ; roles.py own PUBLIC REPLIES ANSWERS ; roles.py dev GROUPS SALT ANSWERS PRIVATE (practice of the arms) ; roles.py judge PUBLIC PRIVATE ANSWERS [MORE ...]"""
import hashlib
import importlib.util
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src")]

from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import pins, revise as RV, roles as RO                                       # noqa: E402

spec = importlib.util.spec_from_file_location("changes", os.path.join(HERE, "changes.py"))
CH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CH)
ROOM = CH.ROOM
KEPT = ("kept, donor's order", "kept, weighed", "kept, weighed, crossed", "maps")
FRESH = ("refit, edited", "refit, severed", "refit, wrong pair", "refit, edited, crossed", "refit, no operations", "anew")


def one(D, tables, slots, r, host, heard):
    """All arms on recipient ``r`` with the same six telling lots; ``host`` true replies, ``heard`` replies of another recipient (only the choice of the edit hears them)"""
    k, first, lot, at = D.k, D.pub["first"], D.pub["lots"][D.far], D.pub["asked"][r]
    rows = np.r_[first, lot]
    y, z = (np.r_[D.pub["first_y"], h[r, D.far]].astype(int) for h in (host, heard))
    X, away, new = D.X, ROOM.outside(D, at), np.arange(RV.FIRST, len(rows))
    orders = list(itertools.product((0, 1), repeat=2))
    a, b, c, d = slots

    def turned(Z, o):
        Z = Z.copy()
        for on, (i, j) in zip(o, ((a, b), (c, d))):
            if on:
                Z[:, [i, j]] = Z[:, [j, i]]
        return Z
    P, Q = {o: D.law(turned(X[lot], o)) for o in orders}, {o: D.law(turned(X[at], o)) for o in orders}
    base = RO.quantities(X[:RV.DONOR].astype(float), tables, slots)
    std = lambda q: (q - base.mean(0)) / (base.std(0) + 1e-9)

    def seen(i, o):
        """Inputs and, beside them, the two quantities; outside read in the order ``o``"""
        out, x = ROOM.outside(D, i), X[i].astype(float)
        q = np.where(out[:, None], RO.quantities(x, tables, slots, o), RO.quantities(x, tables, slots))
        return np.c_[x, 2 * std(q)].astype(np.float32)

    def fresh(o, y, n):
        return ROOM.fitted(seen(rows[:n], o), y[:n], k)

    def weigh(e):
        e = np.array(e) - max(e)
        return np.exp(e) / np.exp(e).sum()

    def evidence(o, y):
        """Forecasts of every lot by the same graph fitted on the rows before it"""
        return sum(np.log(fresh(o, y, i)(seen(rows[i:i + RV.LOT], o))[np.arange(RV.LOT), y[i:i + RV.LOT]]).sum() for i in range(RV.FIRST, len(rows), RV.LOT))
    kept = lambda y: weigh([np.log(P[o][np.arange(len(lot)), y[RV.FIRST:]]).sum() for o in orders])
    I = {"maps": .98 * np.stack([D.law(X[np.r_[rows, at]]) @ np.eye(k)[list(m)] for m in itertools.product(range(k), repeat=k) if m != tuple(range(k))]) + .02 / k}
    s = np.r_[-np.ones(RV.FIRST), np.ones(len(lot)), np.where(away, 1., -1.)]
    maps = CH.answer("maps", I, D.law(X[np.r_[rows, at]]), X[np.r_[rows, at]], y, np.arange(len(rows)), np.arange(len(rows), len(rows) + len(at)), s, k)
    pick = {n: orders[int(np.argmax([evidence(o, v) for o in orders]))] for n, v in (("own", y), ("crossed", z))}
    ref = lambda o: fresh(o, y, len(rows))(seen(at, o))
    out = {"kept, donor's order": Q[0, 0], "kept, weighed": sum(w * Q[o] for w, o in zip(kept(y), orders)), "kept, weighed, crossed": sum(w * Q[o] for w, o in zip(kept(z), orders)), "maps": maps,
           "refit, edited": ref(pick["own"]), "refit, severed": ref((0, 0)), "refit, wrong pair": ref((0, 1)), "refit, edited, crossed": ref(pick["crossed"]), "refit, no operations": ROOM.fitted(X[rows], y, k)(X[at]), "anew": ROOM.fitted(X[rows], y, k)(X[at])}
    inside = ~away
    return {n: (p if n == "anew" else np.where(inside[:, None], Q[0, 0], p)) for n, p in out.items()}, pick["own"]


def own(pub, rep, answers=None):
    arms, G = [*KEPT, *FRESH], len(pub["seed"])
    lp, lots, picks = np.full((len(arms), G, 4, RV.ASKED, 4), -np.inf, np.float32), np.zeros((len(arms), G, 4, 2), np.uint8), np.zeros((G, 4, 2), int)
    for g in range(G):
        ROOM._CACHE.clear()
        D = ROOM.Known({q: pub[q][g] for q in ("seed", "d", "k", "donor_y", "first", "first_y", "lots", "asked")})
        for r in range(4):
            p, picks[g, r] = one(D, pub["tables"][g], pub["slots"][g], r, rep["replies"][g], rep["crossed"][g])
            for a, n in enumerate(arms):
                q = np.clip(p[n], 1e-6, None)
                lp[a, g, r, :, :D.k] = np.log(q / q.sum(1, keepdims=True))
                lots[a, g, r, D.far] = RV.LOTS
    out = dict(logp=lp, lots=lots, arms=np.array(arms), picks=picks)
    if answers:
        np.savez_compressed(answers, **out)
    return out


def judged(pub, prv, A):
    arms = [str(a) for z in A for a in z["arms"]]
    o = RV.judged(pub, prv, np.concatenate([z["logp"] for z in A]), np.concatenate([z["lots"] for z in A]), arms, arms[:len(KEPT) + len(FRESH)], RO.ROLES)
    if "picks" in A[0]:
        k = prv["kind"]
        o["order chosen by the refits, share of A turned and of B turned"] = {q: A[0]["picks"][k == i].mean(0).round(2).tolist() for i, q in enumerate(RO.ROLES)}
    return o


def show(o, pairs=(("kept, weighed", "kept, donor's order"), ("kept, weighed", "maps"), ("kept, weighed", "kept, weighed, crossed"), ("refit, edited", "refit, severed"), ("refit, edited", "refit, no operations"), ("refit, edited", "refit, edited, crossed"), ("refit, wrong pair", "refit, severed"), ("kept, weighed", "refit, edited"))):
    return {"loss with price": o["loss with price"], "over": {f"{a} over {b}": o["over"][f"{a} over {b}"] for a, b in pairs}, **{q: v for q, v in o.items() if q.startswith("order")}}


if __name__ == "__main__":
    receipt = pins.preflight()
    a = sys.argv[2:]
    load = lambda f: dict(np.load(f))
    if sys.argv[1] == "pack":
        secret = open(a[0], "rb").read()
        P = RO.pack(secret, a[1], E.HELD_FAM)
        for f, d in zip(a[2:5], P):
            np.savez_compressed(f, **d)
        print(json.dumps({"groups": int(a[1]), **{f"{n}_digest": ROOM.digest(d) for n, d in zip(("public", "replies", "private"), P)}, "key_sha256": hashlib.sha256(secret).hexdigest()}, indent=1))
    elif sys.argv[1] == "dev":
        pub, rep, prv = RO.pack(("dev", a[1]), a[0], E.TRAIN_FAM)
        print(json.dumps({"read_with": receipt, "groups": int(a[0]), **show(judged(pub, prv, [own(pub, rep, a[2])]))}, indent=1))
    elif sys.argv[1] == "own":
        own(load(a[0]), load(a[1]), a[2])
    else:
        pub, prv, A = load(a[0]), load(a[1]), [load(f) for f in a[2:]]
        o = judged(pub, prv, A)
        print(json.dumps({"read_with": receipt, "public_digest": ROOM.digest(pub), "answers_sha256": [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in a[2:]], "own arms": show(o), "all": o if len(A) > 1 else None}, indent=1))
