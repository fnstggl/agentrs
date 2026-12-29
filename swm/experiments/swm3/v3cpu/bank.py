"""Packet V6, a nameless bank of operations (R000051/F98, results/swm3/v3cpu/DESIGN_LINKED.md, second part)
  bank.py pack KEY GROUPS WORDS PUBLIC REPLIES PRIVATE ; bank.py own PUBLIC REPLIES PRIVATE ANSWERS [FROM TO] (the private file for the ceilings only) ; bank.py join ANSWERS PART ...
  bank.py dev FROM TO SALT WORDS ANSWERS ; bank.py lock SALT WORDS LOCK.json ANSWERS ... (weights of the blind selector) ; bank.py judge LOCK.json PUBLIC PRIVATE ANSWERS [MORE ...]"""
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
SETS = ("all rows", "own rows")                                                               # the last readout is fitted on the donor's rows and the 32 of the recipient; on the 32 alone. The choice is the same
BANKS = ("rough", "sharp")
OWN = ("choice", "mixture", "crossed choice", "crossed mixture", "swapped identity", "average replacement", "donor's nodes", "matched", *("pooled choice", "told class", "told class and node", "told class, node and word"))
PARTS = ("donor's nodes", "average replacement", "no operations")                            # what the blind selector mixes
REPLACED = ("replaced A", "replaced B")


def arms(banks):
    return ("no operations", *(f"{s}: true" for s in SETS), *(f"{BANKS[b]}, {s}: {a}" for b in range(banks) for s in SETS for a in (*OWN, *(("held choice",) if b else ()))))


KEEP, FITS = (-1, 0, 0, 1), 8        # as many candidates at most are fitted for a mixture; the rest has no weight worth it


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


def one(D, banks, slots, r, host, heard, prv):
    """All arms for one recipient -> {arm: probabilities}, what was chosen in every bank (own, crossed, swapped identity)"""
    k, first, lot, at, pairs = D.k, D.pub["first"], D.pub["lots"][D.far], D.pub["asked"][r], np.asarray(slots).reshape(2, 2)
    rows = np.r_[first, lot]
    y, z = (np.r_[D.pub["first_y"], h[r, D.far]].astype(int) for h in (host, heard))
    X, dy = D.X.astype(float), D.pub["donor_y"].astype(int)
    away, J, raw = {"rows": ROOM.outside(D, rows), "at": ROOM.outside(D, at)}, {"rows": rows, "at": at, "donor": np.arange(RV.DONOR)}, X[rows].astype(np.float32)

    def see(j, nodes, new=None):
        """Quantities of both nodes; outside, node ``new[0]`` holds the table ``new[1]`` read in the order ``new[2]`` with the sign ``new[3]``"""
        q = np.stack([BK.read(t, X[J[j]], p, o, s) for (t, o, s), p in zip(nodes, pairs)], 1)
        if new is not None and j != "donor":
            q[:, new[0]] = np.where(away[j], BK.read(new[1], X[J[j]], pairs[new[0]], new[2], new[3]), q[:, new[0]])
        return np.clip(q, -4, 4)

    def deploy(s, nodes, new):
        R, A = see("rows", nodes, new).astype(np.float32), see("at", nodes, new).astype(np.float32)
        return ROOM.fitted(R, y, k)(A) if s == "own rows" else ROOM.fitted(np.r_[see("donor", nodes).astype(np.float32), R], np.r_[dy, y], k)(A)
    steps = [np.arange(i, i + RV.LOT) for i in range(RV.FIRST, len(rows), RV.LOT)]
    none = {w: sum(np.log(ROOM.fitted(raw[:i[0]], v[:i[0]], k)(raw[i])[np.arange(RV.LOT), v[i]]).sum() for i in steps) for w, v in (("own", y), ("crossed", z))}
    out, picks, C, held = {"no operations": ROOM.fitted(raw, y, k)(X[at].astype(np.float32))}, [], candidates(BK.SIZE), None
    some = np.random.default_rng(int(D.pub["seed"]) % 2 ** 32).permutation(np.arange(1, len(C)))[:FITS]
    prior = np.array([np.log(.4), *[np.log(.4 / (len(C) - 1))] * (len(C) - 1), np.log(.2)])  # keep, one of the replacements, another law: fixed before any number
    if "nodes" not in D.__dict__:
        D.nodes = [donors(X[:RV.DONOR], dy, k, bank, pairs) for bank in banks]
        D.kept = [None] * len(banks)
    for b, bank in enumerate(banks):
        base = [(bank[t], o, 1) for t, o in D.nodes[b]]
        change = lambda c: None if c[0] < 0 else (c[0], bank[c[1]], *c[2:])
        if D.kept[b] is None:
            D.kept[b] = tuned(see("donor", base)[:640], dy[:640], k)                         # the donor's readout on its own nodes, one for all candidates
        P = np.stack([D.kept[b](see("rows", base, change(c))[RV.FIRST:]) for c in C])         # [candidates, bought rows, k]
        ev = {w: np.array([*np.log(P[:, np.arange(len(lot)), v[RV.FIRST:]]).sum(1), none[w]]) + prior for w, v in (("own", y), ("crossed", z))}
        i, j = int(ev["own"].argmax()), int(ev["crossed"].argmax())
        own = swapped(C, ev["own"], ev["crossed"])
        need = {"holds": "keep", "other law": "raw"}.get(prv["kind"], "edit")
        gates = {"pooled choice": gated(C, ev["own"]), "told class": gated(C, ev["own"], need), "told class and node": gated(C, ev["own"], need, lambda c: c[0] == int(prv["node"])),
                 "told class, node and word": gated(C, ev["own"], need, lambda c: c[0] == int(prv["node"]) and prv["what"][c[1]] == prv["needs"])}
        for s in SETS:
            F = {}

            def p(i):
                if i not in F:
                    F[i] = out["no operations"] if i == len(C) else deploy(s, base, change(C[i]))
                return F[i]

            def mixed(e):
                """The candidates with the largest weights, together as good as all"""
                top = np.argsort(-e)[:FITS]
                q = np.exp(e[top] - e[top].max())
                q = np.where(q / q.sum() > 1e-3, q, 0)
                return sum(a * p(int(i)) for a, i in zip(q / q.sum(), top) if a)
            got = {"choice": p(i), "mixture": mixed(ev["own"]), "crossed choice": p(j), "crossed mixture": mixed(ev["crossed"]), "swapped identity": p(own), "average replacement": sum(p(int(q)) for q in some) / FITS, "donor's nodes": p(0),
                   "matched": deploy(s, *ceiling(prv, bank)), **{a: p(q) for a, q in gates.items()}}
            if b:                                                                            # nodes and replacement as chosen with the rough bank, the tables sharp
                c, nodes = held
                got["held choice"] = out["no operations"] if c == len(C) else deploy(s, [(bank[t], o, 1) for t, o in nodes], change(C[c]))
            else:
                out[f"{s}: true"] = deploy(s, *ceiling(prv))
            out |= {f"{BANKS[b]}, {s}: {a}": q for a, q in got.items()}
        held = held or (i, D.nodes[b])
        picks.append((i, j, own, gates["pooled choice"]))
    return out, np.array(picks), np.array(D.nodes)


def gated(C, e, what=None, among=lambda c: True):
    """First whether to keep, to edit or to start without operations, by the pooled weight of all candidates of a kind (96 edits share one prior: the best single one would have to outweigh a keep with all of it), then the best of the kind. ``what``, ``among``: said by the host (diagnosis)"""
    edits = [j for j, c in enumerate(C) if c != KEEP]
    mass = {"keep": e[0], "edit": np.logaddexp.reduce(e[edits]), "raw": e[len(C)]}
    what = what or max(mass, key=mass.get)
    return {"keep": 0, "raw": len(C)}[what] if what != "edit" else max((j for j in edits if among(C[j])), key=lambda j: e[j])


def swapped(C, own, twin):
    """The recipient's choice with the identity of the table alone taken from the twin's ranking for that node. No replacement: nothing to swap. The order and sign of the table by the recipient's own evidence"""
    i = int(own.argmax())
    if i == len(C) or C[i] == KEEP:
        return i
    here = [j for j, c in enumerate(C) if c[0] == C[i][0]]
    t = C[max(here, key=lambda j: twin[j])][1]
    return max((j for j in here if C[j][1] == t), key=lambda j: own[j])


def candidates(n):
    """Nothing replaced, or in one node one of the tables, in one of two orders, as it is or its negative"""
    return [KEEP, *itertools.product((0, 1), range(n), (0, 1), (1, -1))]


def ceiling(prv, bank=None):
    """What the host would say of one recipient: the first word that stands for each operation, by name (without a bank: the operations themselves), and what is replaced -> nodes, replacement"""
    ops, node, new = [str(o) for o in prv["ops"]], int(prv["node"]), prv["needs"]
    word = (lambda o: (BK.true(o), 0, 1)) if bank is None else (lambda o: (lambda t: (t, *BK.turned(t, o)))(bank[int(np.flatnonzero(prv["what"] == o)[0])]))
    return [word(o) for o in ops], None if new is None else (node, *word(new))


def needs(prv, g, kind):
    return None if kind in ("holds", "other law") else str(prv["new"][g][1 if kind == "replaced B" else 0])


def own(pub, rep, prv, answers=None, a=0, b=None):
    G, B, R = np.arange(len(pub["seed"]))[int(a):None if b is None else int(b)], pub["bank"].shape[1], len(BK.KINDS)
    names = arms(B)
    lp, picks, nodes, t = np.full((len(names), len(G), R, RV.ASKED, 4), -np.inf, np.float32), np.zeros((len(G), R, B, 4), np.uint8), np.zeros((len(G), B, 2, 2), np.uint8), time.process_time()
    for j, g in enumerate(G):
        ROOM._CACHE.clear()
        D = ROOM.Known({q: pub[q][g] for q in ("seed", "d", "k", "donor_y", "first", "first_y", "lots", "asked")})
        for r in range(R):
            said = dict(kind=BK.KINDS[prv["kind"][g, r]], ops=prv["ops"][g], node=prv["node"][g], what=prv["what"][g], needs=needs(prv, g, BK.KINDS[prv["kind"][g, r]]))
            p, picks[j, r], nodes[j] = one(D, pub["bank"][g], pub["slots"][g], r, rep["replies"][g], rep["crossed"][g], said)
            for i, n in enumerate(names):
                q = np.clip(p[n], 1e-6, None)
                lp[i, j, r, :, :D.k] = np.log(q / q.sum(1, keepdims=True))
        print(g, round(time.process_time() - t), flush=True)
    out = dict(logp=lp.astype(np.float16), arms=np.array(names), picks=picks, nodes=nodes, groups=G, seconds=np.array(time.process_time() - t))
    if answers:
        np.savez_compressed(answers, **out)
    return out


def blended(z, lock):
    """The blind selector as a further arm: fixed weights for keeping, replacing by anything and starting without operations"""
    lp, names = z["logp"].astype(np.float32), [str(a) for a in z["arms"]]
    lp, more = lp - np.logaddexp.reduce(lp, -1, keepdims=True), {}
    for part, w in lock.items():
        p = sum(v * np.exp(lp[names.index("no operations" if q == "no operations" else f"{part}: {q}")]) for v, q in zip(w, PARTS))
        with np.errstate(divide="ignore"):
            more[f"{part}: blind selector"] = np.log(p)
    return dict(z, arms=np.array([*names, *more]), logp=np.concatenate([lp, np.stack(list(more.values()))]))


def lock(pub, prv, z):
    """Weights of the blind selector for the smallest loss on *replaced*, outside, of practice groups"""
    grid, out = [w for w in itertools.product(np.arange(0, 1.01, .1).round(1), repeat=3) if abs(sum(w) - 1) < 1e-6], {}
    for part in (f"{BANKS[b]}, {s}" for b in range(pub["bank"].shape[1]) for s in SETS):
        loss = {w: float(np.mean([BK.losses(pub, prv, blended(z, {part: w})["logp"][-1:])["outside"][0][:, BK.KINDS.index(q)].mean() for q in REPLACED])) for w in grid}
        out[part] = [float(v) for v in min(loss, key=loss.get)]
    return out


def joined(parts):
    A = sorted(parts, key=lambda z: z["groups"][0])
    assert (np.concatenate([z["groups"] for z in A]) == np.arange(sum(len(z["groups"]) for z in A))).all()
    return dict(logp=np.concatenate([z["logp"] for z in A], 1), arms=A[0]["arms"], seconds=sum(z["seconds"] for z in A), **{q: np.concatenate([z[q] for z in A]) for q in ("picks", "nodes", "groups")})


def judged(pub, prv, weights, *answers):
    answers = [blended(z, weights) if "picks" in z else z for z in answers]
    names, lp = [str(a) for z in answers for a in z["arms"]], np.concatenate([z["logp"].astype(np.float32) for z in answers])
    L = BK.losses(pub, prv, lp - np.logaddexp.reduce(lp, -1, keepdims=True))
    K, new, B = BK.KINDS.index, prv["new"].astype(str), pub["bank"].shape[1]
    of = lambda a, kinds, side="outside": np.mean([L[side][names.index(a)][:, K(q)] for q in kinds], 0)
    c = lambda a, b, kinds=REPLACED, side="outside", g=slice(None): RV.interval((of(b, kinds, side) - of(a, kinds, side))[g])
    o = {"groups": len(new), "blind selector (donor's nodes, average replacement, no operations)": weights,
         "loss (inside, outside)": {a: {q: [round(float(np.nanmean(L[s][i][:, j])), 3) if np.isfinite(L[s][i][:, j]).any() else None for s in ("inside", "outside")] for j, q in enumerate(BK.KINDS)} for i, a in enumerate(names)}}
    whole = BK.losses(pub, prv, lp - np.logaddexp.reduce(lp, -1, keepdims=True), split=False)      # all questions of a recipient, then all five recipients of a donor: the only average a policy may be judged by
    every = lambda a, b: RV.interval((whole[names.index(b)] - whole[names.index(a)]).mean(1))
    each = lambda a, b: {q: RV.interval((whole[names.index(b)] - whole[names.index(a)])[:, K(q)]) for q in BK.KINDS}
    for b in range(B):
        for s in SETS:
            n = lambda a: a if a == "no operations" else f"{s}: true" if a == "true" else f"{BANKS[b]}, {s}: {a}"
            m = o[f"{BANKS[b]}, {s}"] = {f"{x} over {q}": c(n(x), n(q)) for x, q in (("matched", "donor's nodes"), ("matched", "no operations"), ("true", "matched"), ("choice", "donor's nodes"), ("choice", "no operations"), ("choice", "crossed choice"), ("choice", "blind selector"),
                 ("choice", "swapped identity"), ("pooled choice", "choice"), ("told class", "pooled choice"), ("told class and node", "told class"), ("told class, node and word", "told class and node"), ("mixture", "pooled choice"), ("mixture", "choice"), ("mixture", "crossed mixture"), ("mixture", "blind selector"), ("mixture", "donor's nodes"), ("mixture", "no operations"), ("matched", "mixture"))}
            m["mixture over donor's nodes, by kind"], m["mixture over no operations, by kind"] = ({q: c(n("mixture"), n(x), (q,)) for q in BK.KINDS[:4]} for x in ("donor's nodes", "no operations"))
            m["pooled over single choice, by kind"], m["told class over pooled choice, by kind"] = ({q: c(n(x), n(y), (q,)) for q in BK.KINDS[:4]} for x, y in (("pooled choice", "choice"), ("told class", "pooled choice")))
            m["pooled choice over donor's nodes, by kind"] = {q: c(n("pooled choice"), n("donor's nodes"), (q,)) for q in BK.KINDS[:4]}
            m["ALL five recipients, all questions (R000054/F101)"] = {f"{x} over {y}": every(n(x), n(y)) for x, y in (("choice", "donor's nodes"), ("choice", "no operations"), ("choice", "blind selector"), ("choice", "crossed choice"), ("pooled choice", "choice"), ("told class", "pooled choice"), ("told class and node", "told class"),
                 ("told class, node and word", "told class and node"), ("matched", "pooled choice"), ("mixture", "pooled choice"), ("mixture", "donor's nodes"), ("mixture", "no operations"), ("mixture", "blind selector"))} | ({"mixture, sharp over rough": every(n("mixture"), f"{BANKS[0]}, {s}: mixture"), "held choice over the rough choice": every(n("held choice"), f"{BANKS[0]}, {s}: choice"), "choice over held choice": every(n("choice"), n("held choice"))} if b else {})
            m["all questions, every recipient"] = {f"{x} over {y}": each(n(x), n(y)) for x, y in (("told class", "pooled choice"), ("pooled choice", "donor's nodes"), ("mixture", "donor's nodes"))}
            m["by the operation that is needed (A)"] = {q: {"groups": int((new[:, 0] == q).sum()), **{f"{x} over donor's nodes": c(n(x), n("donor's nodes"), ("replaced A",), g=new[:, 0] == q) for x in ("matched", "choice", "mixture", "true")}} for q in BK.OPS if (new[:, 0] == q).sum() > 1}
            if b:
                r = lambda a: f"{BANKS[0]}, {s}: {a}"
                m |= {"matched, sharp over rough": c(n("matched"), r("matched")), "mixture, sharp over rough": c(n("mixture"), r("mixture")), "held choice (precision of the tables alone) over the rough choice": c(n("held choice"), r("choice")), "choice over held choice (precision while choosing)": c(n("choice"), n("held choice"))}
    if "picks" in answers[0]:
        A, C, W = answers[0], [*candidates(BK.SIZE), "none"], {}
        for b in range(B):
            for way, i in (("choice", 0), ("pooled choice", 3)):
                hit = {q: np.zeros(5) for q in BK.KINDS}
                for g in range(len(new)):
                    for r in range(len(BK.KINDS)):
                        q = BK.KINDS[prv["kind"][g, r]]
                        p, w = (C[A["picks"][g, r, b, x]] for x in (i, 2))
                        on = p not in (KEEP, "none") and p[0] == int(prv["node"][g])
                        hit[q] += (p == KEEP, p == "none", on, on and str(prv["what"][g][p[1]]) == needs(prv, g, q), i == 0 and p not in (KEEP, "none") and p[1] != w[1])
                W[f"{BANKS[b]}, {way}"] = {q: (v / len(new)).round(3).tolist() for q, v in hit.items()}
        o["share of recipients: kept, another law, right node replaced, by a word of the right operation, table changed by the swap"] = W
        o["donor's nodes found by name"] = {BANKS[b]: round(float(np.mean([[str(prv["what"][g][A["nodes"][g, b, j, 0]]) == str(prv["ops"][g, j]) for j in (0, 1)] for g in range(len(new))])), 3) for b in range(B)}
        o["choices right by name"] = "a word counts by the commonest operation among its origins"
    return o


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a, load = sys.argv[2:], lambda f: BK.opened(dict(np.load(f)))
    if sys.argv[1] == "pack":
        secret = open(a[0], "rb").read()
        P = BK.pack(secret, a[1], E.HELD_FAM, load(a[2]), points())
        for f, d in zip(a[3:6], P):
            np.savez_compressed(f, **d)
        print(json.dumps({"groups": int(a[1]), **{f"{n}_digest": ROOM.digest(d) for n, d in zip(("public", "replies", "private"), P)}, "key_sha256": hashlib.sha256(secret).hexdigest()}, indent=1))
    elif sys.argv[1] == "dev":
        own(*BK.pack(("dev", a[2]), a[1], E.TRAIN_FAM, load(a[3]), points()), a[4], a[0], a[1])
    elif sys.argv[1] == "lock":
        parts = [load(f) for f in a[3:]]
        z = joined(parts)
        pub, _, prv = BK.pack(("dev", a[0]), len(z["groups"]), E.TRAIN_FAM, load(a[1]), points())
        w = lock(pub, prv, z)
        json.dump(w, open(a[2], "w"))
        print(json.dumps({"read_with": receipt, "practice groups": len(z["groups"]), **judged(pub, prv, w, z)}, indent=1))
    elif sys.argv[1] == "own":
        own(load(a[0]), load(a[1]), load(a[2]), *a[3:])
    elif sys.argv[1] == "join":
        np.savez_compressed(a[0], **joined([load(f) for f in a[1:]]))
    else:
        print(json.dumps({"read_with": receipt, "answers_sha256": [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in a[3:]], **judged(load(a[1]), load(a[2]), json.load(open(a[0])), *(load(f) for f in a[3:]))}, indent=1))
