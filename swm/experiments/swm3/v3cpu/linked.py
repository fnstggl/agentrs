"""Packet V5, the linked comparison (R000050/F97, results/swm3/v3cpu/DESIGN_LINKED.md)
  linked.py pack KEY GROUPS WORDS.npz,... PUBLIC REPLIES PRIVATE     linked.py own PUBLIC REPLIES ANSWERS [FROM TO]     linked.py join ANSWERS PART ...
  linked.py dev GROUPS SALT WORDS.npz,... ANSWERS PRIVATE_OUT         linked.py judge PUBLIC PRIVATE ANSWERS [MORE ...]"""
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

import resets                                                                                # noqa: E402
import roles as RS                                                                           # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import linked as LK, pins, practice as PR, revise as RV, roles as RO         # noqa: E402

ROOM, CH = RS.ROOM, RS.CH
ATTRIBUTION = ("fit edited, ask edited", "fit edited, ask in the donor's order", "fit in the donor's order, ask edited", "both in the donor's order", "crossed", "blind")
MIX, STATE = ("mixture", "mixture, crossed"), ("learner carried", "learner put back", "learner at once")
COMMON = ("donor", "maps", "no quantities")
ARMS = (*COMMON, *(f"{t}: {a}" for t in LK.SETS for a in (*ATTRIBUTION, *MIX, *STATE)))
ORDERS = list(itertools.product((0, 1), repeat=2))
ROUNDS = 12                                                                                  # chosen on practice problems, SCREEN_resets.json


@torch.no_grad()
def learner(m, Z, y, Zq, k):
    """My sequential learner on given columns: eight rows, a copy of that state, then the same 24 rows"""
    n = np.concatenate([Z, Zq])[:, :m.D]
    mu, sd = n[:8].mean(0), n[:8].std(0)
    n = np.clip((n - mu) / np.where(sd > 1e-6, sd, 1), -6, 6) * (sd > 1e-6)
    x = torch.zeros(1, len(n), m.D)
    x[0, :, :n.shape[1]] = torch.as_tensor(n, dtype=torch.float32)
    X, Xq, y, k = x[:, :32], x[:, 32:], torch.as_tensor(y)[None].long(), torch.tensor([k])
    zero, R = m.start(1), m.rows(X[:, :8], y[:, :8], k)
    f = m.start(1)
    for t in range(m.first):
        f = m.revise(f, R, True, None, t)
    g, R = m.start(1), m.rows(X, y, k)
    for t in range(ROUNDS):
        g = m.revise(g, R, True, None, min(t, m.first - 1))
    out = [resets.course(m, X, y, k, Xq, f, 8), resets.course(m, X, y, k, Xq, dict(zero), 8), torch.logsumexp(m.forecast(g, R, Xq) + g["logw"][:, :, None, None], 1)]
    return [torch.softmax(o[0, :, :int(k)], -1).double().numpy() for o in out]


def one(D, sets, slots, r, host, heard, m):
    """All arms on recipient ``r`` with the same six telling lots -> probabilities, the orders chosen, seconds"""
    k, first, lot, at, T = D.k, D.pub["first"], D.pub["lots"][D.far], D.pub["asked"][r], {}
    rows = np.r_[first, lot]
    y, z = (np.r_[D.pub["first_y"], h[r, D.far]].astype(int) for h in (host, heard))
    X, P = D.X, D.law(D.X[at])
    I = {"maps": .98 * np.stack([D.law(X[np.r_[rows, at]]) @ np.eye(k)[list(q)] for q in itertools.product(range(k), repeat=k) if q != tuple(range(k))]) + .02 / k}
    s = np.r_[-np.ones(RV.FIRST), np.ones(len(lot)), np.where(ROOM.outside(D, at), 1., -1.)]
    maps = CH.answer("maps", I, D.law(X[np.r_[rows, at]]), X[np.r_[rows, at]], y, np.arange(len(rows)), np.arange(len(rows), len(rows) + len(at)), s, k)
    out, picks = {"donor": P, "maps": maps, "no quantities": ROOM.fitted(X[rows], y, k)(X[at])}, []
    steps = range(RV.FIRST, len(rows), RV.LOT)
    fair = lambda see, y: sum(np.log(ROOM.fitted(see(rows[:i]), y[:i], k)(see(rows[i:i + RV.LOT]))[np.arange(RV.LOT), y[i:i + RV.LOT]]).sum() for i in steps)
    raw = {"own": fair(lambda i: X[i], y), "crossed": fair(lambda i: X[i], z)}
    for name, tables in zip(LK.SETS, sets):
        t0 = time.process_time()
        base = RO.quantities(X[:RV.DONOR].astype(float), tables, slots)

        def see(i, o):
            """Inputs and beside them the two quantities; outside read in the order ``o``"""
            x = X[i].astype(float)
            q = np.where(ROOM.outside(D, i)[:, None], RO.quantities(x, tables, slots, o), RO.quantities(x, tables, slots))
            return np.c_[2 * (q - base.mean(0)) / (base.std(0) + 1e-9), x].astype(np.float32)
        fit = {o: ROOM.fitted(see(rows, o), y, k) for o in ORDERS}
        say = lambda f, a: fit[f](see(at, a))
        ev = {w: np.array([fair(lambda i: see(i, o), v) for o in ORDERS]) for w, v in (("own", y), ("crossed", z))}
        e, c, d = ORDERS[int(ev["own"].argmax())], ORDERS[int(ev["crossed"].argmax())], (0, 0)
        out |= {f"{name}: {a}": p for a, p in zip(ATTRIBUTION, (say(e, e), say(e, d), say(d, e), say(d, d), say(c, c), sum(say(o, o) for o in ORDERS) / 4))}
        for a, w in zip(MIX, ("own", "crossed")):
            l = np.r_[ev[w], raw[w]]
            l = np.exp(l - l.max())
            out[f"{name}: {a}"] = sum(g * p for g, p in zip(l / l.sum(), [*(say(o, o) for o in ORDERS), out["no quantities"]]))
        T[name] = time.process_time() - t0
        out |= {f"{name}: {a}": p for a, p in zip(STATE, learner(m, see(rows, e), y, see(at, e), k))}
        picks.append((e, c))
    return out, np.array(picks), T


def own(pub, rep, answers=None, a=0, b=None):
    G = np.arange(len(pub["seed"]))[int(a):None if b is None else int(b)]
    lp, picks, sec = np.full((len(ARMS), len(G), 4, RV.ASKED, 4), -np.inf, np.float32), np.zeros((len(G), 4, 2, 2, 2), np.uint8), 0.0
    M = {s: PR.load(f"rel.learned.{s}", True) for s in (1, 2, 3, 4)}
    for j, g in enumerate(G):
        ROOM._CACHE.clear()
        D = ROOM.Known({q: pub[q][g] for q in ("seed", "d", "k", "donor_y", "first", "first_y", "lots", "asked")})
        for r in range(4):
            p, picks[j, r], T = one(D, pub["tables"][g], pub["slots"][g], r, rep["replies"][g], rep["crossed"][g], M[1 + g % 4])
            sec += sum(T.values())
            for i, n in enumerate(ARMS):
                q = np.clip(p[n], 1e-6, None)
                lp[i, j, r, :, :D.k] = np.log(q / q.sum(1, keepdims=True))
        print(g, round(sec), flush=True)
    out = dict(logp=lp.astype(np.float16), arms=np.array(ARMS), picks=picks, groups=G, seconds=np.array(sec))
    if answers:
        np.savez_compressed(answers, **out)
    return out


def join(out, *parts):
    A = sorted((dict(np.load(p)) for p in parts), key=lambda z: z["groups"][0])
    assert (np.concatenate([z["groups"] for z in A]) == np.arange(sum(len(z["groups"]) for z in A))).all()
    np.savez_compressed(out, logp=np.concatenate([z["logp"] for z in A], 1), arms=A[0]["arms"], picks=np.concatenate([z["picks"] for z in A]), groups=np.concatenate([z["groups"] for z in A]), seconds=sum(z["seconds"] for z in A))


def judged(pub, prv, *answers):
    """Every contrast of the design. Groups as units; groups whose first operation has no order apart"""
    arms, lp = [str(a) for z in answers for a in z["arms"]], np.concatenate([z["logp"].astype(np.float32) for z in answers])
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    L, even = LK.losses(pub, prv, lp), prv["even"].astype(bool)
    c = lambda a, b, kind, side, g: RV.interval((L[side][arms.index(b)] - L[side][arms.index(a)])[g, RO.ROLES.index(kind)])
    o = {"groups": {"ordered": int((~even).sum()), "even": int(even.sum())}, "loss, ordered groups (inside, outside)": {a: {q: [round(float(np.nanmean(L[s][i][~even, j])), 3) if np.isfinite(L[s][i][~even, j]).any() else None for s in ("inside", "outside")]
                                                                                                                             for j, q in enumerate(RO.ROLES)} for i, a in enumerate(arms)}}
    x, V = "roles exchanged", {}
    for t in LK.SETS:
        n = lambda a: f"{t}: {a}"
        ee, ed, de, dd = (n(a) for a in ATTRIBUTION[:4])
        V[t] = {"1 routing of the questions, same fitted model": c(ee, ed, x, "outside", ~even), "2 alignment of the fitted rows, questions edited": c(ee, de, x, "outside", ~even), "whole edit over the donor's order": c(ee, dd, x, "outside", ~even),
                "4 whole edit over no quantities": c(ee, "no quantities", x, "outside", ~even), "whole edit over crossed": c(ee, n("crossed"), x, "outside", ~even), "whole edit over blind": c(ee, n("blind"), x, "outside", ~even),
                "3 inside, routing of the questions": c(ee, ed, x, "inside", ~even), "inside, alignment of the fitted rows": c(ee, de, x, "inside", ~even), "3 even groups, routing": c(ee, ed, x, "outside", even), "3 even groups, alignment": c(ee, de, x, "outside", even),
                "3 holds, whole edit over the donor's order": c(ee, dd, "holds", "outside", ~even), "other law, whole edit over the donor's order": c(ee, dd, "other law", "outside", ~even),
                "mixture over the whole edit": {q: c(n("mixture"), ee, q, "outside", ~even) for q in RO.ROLES[:3]}, "mixture over mixture, crossed": c(n("mixture"), n("mixture, crossed"), x, "outside", ~even),
                "mixture over maps": {q: c(n("mixture"), "maps", q, "outside", ~even) for q in RO.ROLES[:3]},
                "5 state carried over put back": {q: c(n("learner carried"), n("learner put back"), q, "outside", ~even) for q in RO.ROLES[:3]}, "state carried over all at once": {q: c(n("learner carried"), n("learner at once"), q, "outside", ~even) for q in RO.ROLES[:3]}}
    o["contrasts"], ops = V, np.array([(RO.ORDERED + RO.EVEN)[j[0]] for j in prv["op"]])
    o["by the ordered operation, roles exchanged, outside"] = {q: {"groups": int(((ops == q) & ~even).sum()), **{t: {n: c(f"{t}: {a}", b if b in arms else f"{t}: {b}", x, "outside", (ops == q) & ~even) for n, a, b in
                                                                  (("routing", *ATTRIBUTION[:2]), ("alignment", ATTRIBUTION[0], ATTRIBUTION[2]), ("whole edit over no quantities", ATTRIBUTION[0], "no quantities"))} for t in LK.SETS}} for q in RO.ORDERED}
    a = (L["outside"][arms.index("no quantities")] - L["outside"][arms.index("true: fit edited, ask edited")])[~even, 1].mean()
    o["share of the gain over no quantities that found tables keep"] = round(float((L["outside"][arms.index("no quantities")] - L["outside"][arms.index("found: fit edited, ask edited")])[~even, 1].mean() / a), 3)
    if "picks" in answers[0]:
        o["share in which the first pair is turned, own replies (true tables, found tables)"] = {q: answers[0]["picks"][prv["kind"] == j][:, :, 0, 0].mean(0).round(2).tolist() for j, q in enumerate(RO.ROLES)}
    if len(answers) > 1:
        mine = len(answers[0]["arms"])
        o["others, outside, roles exchanged and holds, over no quantities"] = {a: [c(a, "no quantities", q, "outside", ~even) for q in (x, "holds")] for a in arms[mine:]}
        for t in LK.SETS:                                                                    # the same verdicts for the other worker's live path
            n = lambda a: f"gpu, {t}: {a}"
            if n("live") in arms:
                ee, ed, de, dd = n("fit edited, ask edited"), n("fit edited, ask in the donor's order"), n("fit in the donor's order, ask edited"), n("fit in the donor's order, ask in the donor's order")
                price = .01 * np.stack([np.take_along_axis(z["lots"].astype(float), np.broadcast_to(np.argsort(prv["kind"], 1)[None], z["lots"].shape), 2) for z in answers[1:]][0:1])[0]
                at = {a: i for i, a in enumerate(arms[mine:])}
                paid = lambda a: np.nanmean(np.stack([L["inside"][arms.index(a)], L["outside"][arms.index(a)]]), 0) + price[at[a]]
                o[f"gpu, {t}"] = {"1 routing of the questions": c(ee, ed, x, "outside", ~even), "2 alignment of the fitted rows": c(ee, de, x, "outside", ~even), "whole edit over the donor's order": c(ee, dd, x, "outside", ~even), "3 even groups, routing": c(ee, ed, x, "outside", even), "3 even groups, alignment": c(ee, de, x, "outside", even),
                                  "3 inside, routing": c(ee, ed, x, "inside", ~even), "3 holds, whole edit over the donor's order": c(ee, dd, "holds", "outside", ~even), "over crossed": c(ee, n("crossed, fit edited, ask edited"), x, "outside", ~even),
                                  "with the donor's rows: live over": {b: {q: c(n("live"), n(b), q, "outside", ~even) for q in RO.ROLES[:3]} for b in ("cheap rule", "six lots", "crossed", "blind", "discard", "belief put back before lot 4", "live, exact mixture")},
                                  "loss and price of lots, all kinds and sides, live over": {b: RV.interval((paid(n(b)) - paid(n("live"))).mean(1)) for b in ("cheap rule", "six lots", "live, exact mixture", "cheap rule, exact mixture")},
                                  "live over the CPU worker's donor and mixture": {q: [c(n("live"), "donor", q, "outside", ~even), c(n("live"), f"{t}: mixture", q, "outside", ~even)] for q in RO.ROLES[:3]}, "lots bought, live, by kind": dict(zip(RO.ROLES, price[at[n("live")]].mean(0).round(4).tolist()))}
    return o


def words(files):
    Z = [np.load(f) for f in files.split(",")]
    return {q: np.concatenate([z[q] for z in Z]) for q in ("names", "tables", "kin")}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a, load = sys.argv[2:], lambda f: dict(np.load(f))
    if sys.argv[1] == "pack":
        secret = open(a[0], "rb").read()
        P = LK.pack(secret, a[1], E.HELD_FAM, words(a[2]), ROOM.fitted)
        for f, d in zip(a[3:6], P):
            np.savez_compressed(f, **d)
        print(json.dumps({"groups": int(a[1]), **{f"{n}_digest": ROOM.digest(d) for n, d in zip(("public", "replies", "private"), P)}, "key_sha256": hashlib.sha256(secret).hexdigest()}, indent=1))
    elif sys.argv[1] == "dev":
        pub, rep, prv = LK.pack(("dev", a[1]), a[0], E.TRAIN_FAM, words(a[2]), ROOM.fitted)
        print(json.dumps({"read_with": receipt, **judged(pub, prv, own(pub, rep, a[3]))}, indent=1))
    elif sys.argv[1] == "own":
        own(load(a[0]), load(a[1]), *a[2:])
    elif sys.argv[1] == "join":
        join(*a)
    else:
        print(json.dumps({"read_with": receipt, "answers_sha256": [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in a[2:]], **judged(load(a[0]), load(a[1]), *(load(f) for f in a[2:]))}, indent=1))
