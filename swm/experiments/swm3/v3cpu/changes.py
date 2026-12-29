"""What kind of change can cheap inference find? (R000048/F95, results/swm3/v3cpu/DESIGN_REVISE.md, addendum to the second part)
  changes.py run practice|test GROUPS SALT OUT.jsonl     every policy on every kind of change (practice groups: only the five practised kinds)
  changes.py lock PRACTICE.jsonl LOCK.json ; changes.py read TEST.jsonl LOCK.json
  changes.py own PUBLIC.npz REPLIES.npz LOCK.json ANSWERS.npz     the locked policies play packet V2 through the host

*maps*: average over all k^k maps of the donor's classes. *exchanges*: the donor's own model with two columns exchanged, average over all pairs. *renamings*: the mixture of the first screen. All three keep the donor inside, know the side of a row, hold .4 on "nothing changed" and .3 on "an unrelated law" (the few-row learner)."""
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
from swm2.v3cpu import pins, revise as RV, reviser as RW                                     # noqa: E402

spec = importlib.util.spec_from_file_location("revise_room", os.path.join(HERE, "revise.py"))
ROOM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ROOM)
KINDS, W, F = RW.PRACTISED + RW.NOVEL, RV.LOT * RV.LOTS, RV.FIRST
WAYS, PLANS = ("discard", "local gate", "renamings", "maps", "exchanges", "maps and exchanges"), (0, 1, 2, 4, 6)
HEARS = {"holds": "reversed", "reversed": "other", "renamed": "holds", "other": "holds", "shifted": "reversed", "merged": "other", "column swapped": "holds"}


def ideas(X, law, P, k):
    """Every listed change as forecasts for all rows [ideas, rows, k], by family"""
    eye, d = np.arange(k), X.shape[1]
    M = [np.array(m) for m in itertools.product(range(k), repeat=k) if (np.array(m) != eye).any()]
    mapped = np.stack([P @ np.eye(k)[m] for m in M])
    pairs = [(i, j) for i in range(d) for j in range(i)]
    Z = np.repeat(X[None], len(pairs), 0)
    for q, (i, j) in enumerate(pairs):
        Z[q][:, [i, j]] = X[:, [j, i]]
    swapped = law(Z.reshape(-1, d)).reshape(len(pairs), len(X), k)
    soft = lambda p: .98 * p + .02 / k
    one = np.array([len(set(m)) == k for m in M])
    return {"renamings": soft(mapped[one]), "maps": soft(mapped), "exchanges": soft(swapped)}


def answer(way, I, P, X, y, rows, at, s, k):
    """``rows``: 0 to 7 the first eight, then bought ones outside; ``s`` > 0: outside"""
    alone = ROOM.fitted(X[rows], y, k)
    if way == "discard":
        return alone(X[at])
    new, last = rows[F:], 0.0
    before = [ROOM.fitted(X[rows[:i]], y[:i], k)(X[rows[i:i + RV.LOT]]) for i in range(F, len(rows), RV.LOT)]
    if before:
        last = float(np.log(np.concatenate(before)[np.arange(len(new)), y[F:]]).sum())
    same = float(np.log(P[new, y[F:]]).sum())
    if way == "local gate":
        q = P[at] if same >= last else alone(X[at])
    else:
        H = np.concatenate([I[w] for w in way.split(" and ")])
        e = np.r_[np.log(.4) + same, np.log(.3) + last, np.log(.3 / len(H)) + np.log(H[:, new, y[F:]]).sum(1)]
        w = np.exp(e - e.max())
        w /= w.sum()
        q = w[0] * P[at] + w[1] * alone(X[at]) + np.tensordot(w[2:], H[:, at], 1)
    return np.where(s[at][:, None] > 0, q, P[at])


def group(part, salt, i, fams, kinds):
    ROOM._CACHE.clear()
    g = RW.group((part, "changes", salt, i), fams)
    k, all_ = int(g["k"]), RV.inputs(g["seed"], g["d"], RV.DONOR + 2048)
    law = ROOM.fit(all_[:RV.DONOR], g["donor_y"], k)
    X, s = all_[g["rows"]], g["side"] * all_[g["rows"], g["column"]]
    P = law(X)
    I, outs, at, out = ideas(X, law, P, k), np.arange(F + W, F + 2 * W), np.arange(F + 2 * W, len(X)), {}
    for kind in kinds:
        y, r = g["y"][KINDS.index(kind)].astype(int), {}
        z = np.r_[y[:F], g["y"][KINDS.index(HEARS[kind])][F:]].astype(int)
        ask = lambda n, y: 1 if np.log(P[outs[:RV.LOT], y[outs[:RV.LOT]]]).mean() > -np.log(k) else n
        for way in WAYS:
            for plan in (*PLANS, "then 4", "then 6"):
                v = []
                for lab in (y, z):                                                           # its own answers, and those of a recipient with another law
                    n = plan if isinstance(plan, int) else ask(int(plan[-1]), lab)
                    rows = np.r_[np.arange(F), outs[:n * RV.LOT]]
                    v += [RV.loss(answer(way, I, P, X, lab[rows], rows, at, s, k), y[at]), n]
                r[f"{way} {plan}"] = v
        out[kind] = r
    return dict(group=i, k=k, d=int(g["d"]), policies=out)


def own(public, replies, locked, answers):
    K, pub, rep = json.load(open(locked)), dict(np.load(public)), dict(np.load(replies))
    todo = [("cheap", K["cheap"], "replies"), ("renamings", K["plan"]["renamings"], "replies"), ("exchanges", K["plan"]["exchanges"], "replies"), ("mixture", K["plan"]["maps and exchanges"], "replies"), ("mixture, crossed", K["plan"]["maps and exchanges"], "crossed"), ("anew", K["plan"]["discard"], "replies")]
    G = len(pub["seed"])
    lp, lots = np.full((len(todo), G, 4, RV.ASKED, 4), -np.inf, np.float32), np.zeros((len(todo), G, 4, 2), np.uint8)
    for g in range(G):
        ROOM._CACHE.clear()
        D = ROOM.Known({q: pub[q][g] for q in pub})
        for r in range(4):
            tell = D.pub["lots"][D.far]
            at = np.concatenate([D.pub["first"], tell, D.pub["asked"][r]])
            X, P, s = D.X[at], D.P[at], np.where(ROOM.outside(D, at), 1., -1.)
            I, ask = ideas(X, D.law, P, D.k), np.arange(F + len(tell), len(at))
            for a, (_, rule, t) in enumerate(todo):
                way, n = rule.rsplit(" ", 1)
                H = RV.Host(rep[t][g])
                y = np.concatenate([D.pub["first_y"], *[H.buy(r, D.far) for _ in range(int(n))]]).astype(int)
                p = np.clip(answer(way, I, P, X, y, np.arange(len(y)), ask, s, D.k), 1e-6, None)
                lp[a, g, r, :, :D.k], lots[a, g, r] = np.log(p / p.sum(1, keepdims=True)), H.bought[r]
    np.savez_compressed(answers, logp=lp, lots=lots, arms=np.array([t[0] for t in todo]))


def table(f):
    R = [json.loads(l) for l in open(f)]
    kinds = list(R[0]["policies"])
    A = list(R[0]["policies"][kinds[0]])
    return kinds, A, {a: np.array([[[r["policies"][q][a][j] + RV.PRICE * r["policies"][q][a][j + 1] for j in (0, 2)] for q in kinds] for r in R]) for a in A}


def lock(f):
    """One plan for every way, chosen on practice groups with the practised kinds; and the best of all that are cheap (everything but *exchanges*)"""
    kinds, A, V = table(f)
    m = {a: float(V[a][..., 0].mean()) for a in A}
    plan = {w: min((a for a in A if a.rsplit(" ", 2 if "then" in a else 1)[0] == w), key=m.get) for w in WAYS}
    return {"kinds": kinds, "plan": plan, "cheap": min((a for w, a in plan.items() if "exchanges" not in w), key=m.get), "practice loss with price": {a: round(m[a], 4) for a in plan.values()}, "practice sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()}


def read(f, locked):
    K = json.load(open(locked)) if isinstance(locked, str) else locked
    kinds, A, V = table(f)
    p, by = K["plan"], {}
    c = lambda a, b, i=0: {q: RV.interval(V[b][:, j, 0] - V[a][:, j, i]) for j, q in enumerate(kinds)}
    for a, b in (("maps", "local gate"), ("maps", "renamings"), ("exchanges", "maps"), ("exchanges", "local gate"), ("maps and exchanges", "maps"), ("maps and exchanges", "local gate"), ("maps and exchanges", "discard")):
        by[f"{a} over {b}"] = c(p[a], p[b])
    x = p["maps and exchanges"]
    return {"groups": len(next(iter(V.values()))), "locked": K, "loss with price by kind": {a: dict(zip(kinds, V[a][..., 0].mean(0).round(4).tolist())) for a in p.values()}, "at six lots": {w: dict(zip(kinds, (V[f"{w} 6"][..., 0].mean(0) - 6 * RV.PRICE).round(4).tolist())) for w in WAYS},
            "over": by, "with crossed replies, over the same policy hearing its own": {q: RV.interval(V[x][:, j, 1] - V[x][:, j, 0]) for j, q in enumerate(kinds)}}


if __name__ == "__main__":
    receipt = pins.preflight()
    a = sys.argv[2:]
    if sys.argv[1] == "run":
        with open(a[3], "a") as h:
            for i in range(int(a[1])):
                h.write(json.dumps(group(a[0], int(a[2]), i, *((E.TRAIN_FAM, RW.PRACTISED) if a[0] == "practice" else (E.HELD_FAM, KINDS)))) + "\n")
                h.flush()
    elif sys.argv[1] == "lock":
        with open(a[1], "x") as h:
            json.dump({"locked_with": receipt, **lock(a[0])}, h, indent=1)
    elif sys.argv[1] == "own":
        own(*a[:4])
    else:
        print(json.dumps({"read_with": receipt, **read(*a[:2])}, indent=1))
