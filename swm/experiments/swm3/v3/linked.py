"""The ordered node on the live path (R000049/F96, R000050/F97): episode.research_episode buys, forecasts and stops, episode.deploy fits a new readout from the artifact. No learned part.
python linked.py NAME practice [groups=96 seed=51]      locks the rule of buying and the way of deploying on groups of seed + 1000, then judges fresh ones
python linked.py NAME packet PRACTICE [dir=RUNS/packet_v5]      the CPU worker's packet V5 with the rule locked in PRACTICE; for the true tables and for those found in unlabelled streams; its judge is not here
Way of deploying: "own" only the bought rows are fitted; "donor" the donor's 1024 rows too, his side as it is, the other through the order; where the belief says "another law", only the rows bought there speak outside.
Arms with matched purchases (six telling lots for everyone, one choice of the order, frozen):  fit x ask y with e = the order chosen, d = the donor's; one fit answers both; crossed: the choice has heard another recipient, the fit has true labels
State: belief carried; put back to the prior before lot 4 (rows and purchases unchanged); rebuilt from all lots (must be the same numbers)."""
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import contract, episode as E, records as RD, solve as SO, tables as TB
from evidence import pair
from ordered import KINDS, invent

PRICE, SIZE = 0.01, 48


def bench(g, R, i, heard=None):
    t = lambda x: torch.as_tensor(x, device="cuda")
    return TB.Bench(*(g[k][i] for k in ("first", "first_y", "lots", "asked", "donor_X", "donor_y", "k", "slots", "tables")), t(R[i.cpu().numpy()]), None if heard is None else t(heard[i.cpu().numpy()]))


def go(b, rule, intervention=None):
    return E.research_episode(None, b, None, None, intervention, policy=rule)


def mean(v, w):
    return (v * w).sum(1) / w.sum(1).clamp(min=1)


def both(b, art, s):
    """Hard choice and exact mixture from the same five fits -> log probabilities"""
    A = TB.candidates(art, b)
    w = torch.log_softmax(s.belief, 1)
    r = torch.arange(b.B, device=b.dev)
    assert torch.equal(A[r, art.order], E.deploy(art, b, None, None, None, donor=True)) or (A[r, art.order].exp() - E.deploy(art, b, None, None, None, donor=True).exp()).abs().max() < 1e-3
    return A[r, art.order], torch.logsumexp(A + w[:, :, None, None], 1)


@torch.no_grad()
def lock(seed, groups):
    g, R, C, y, kind = invent(seed, groups)
    best, tried = None, {}
    for prior in (0.1, 0.3):
        for sure in (0.9, 0.97, 0.995, 0.999, 0.9999):
            L = {}
            for a in range(0, len(R), SIZE):
                i = torch.arange(a, min(a + SIZE, len(R)), device="cuda")
                b = bench(g, R, i)
                art, _, s = go(b, TB.Rule(sure, 6, prior))
                L.setdefault("donor", []).append(E.deploy(art, b, None, None, y[i], donor=True).mean(1) + PRICE * b.sold)
            for way, v in L.items():
                tried[f"{way}, prior {prior}, sure {sure}"] = v = round(float(torch.cat(v).mean()), 4)
                if best is None or v < best[0]:
                    best = v, way, prior, sure
    return best, tried


def opened(folder):
    p, h = (dict(np.load(f"{folder}/LINKED_V5_{f}.npz", allow_pickle=False)) for f in ("public", "replies"))
    n, i = len(p["k"]), np.repeat(np.arange(len(p["k"])), 4)
    X = np.stack([np.pad(np.random.default_rng(int(s)).normal(0, 1, (4096, int(d))).astype(np.float32), ((0, 0), (0, 10 - int(d)))) for s, d in zip(p["seed"], p["d"])])
    t = lambda x: torch.as_tensor(x, device="cuda")
    e = lambda x: t(np.asarray(x).astype(np.int64)[i])
    g = dict(first=t(np.stack([X[j][p["first"][j]] for j in range(n)])[i]), first_y=e(p["first_y"]), lots=t(np.stack([X[j][p["lots"][j]] for j in range(n)])[i]), asked=t(np.stack([X[j][p["asked"][j, m]] for j in range(n) for m in range(4)])),
             donor_X=t(X[:, :1024][i]), donor_y=e(p["donor_y"]), k=e(p["k"]), slots=e(p["slots"]))
    return g, {"true": t(p["tables"][:, 0][i]), "found": t(p["tables"][:, 1][i])}, *(h[q].astype(np.int64).reshape(-1, 2, 24) for q in ("replies", "crossed"))


@torch.no_grad()
def answered(g, R, C, rule, way):
    """All arms without a single true answer -> {arm: log probabilities}, {arm: lots}, trace"""
    A, N, trace = {}, {}, []
    for a in range(0, len(R), SIZE):
        i = torch.arange(a, min(a + SIZE, len(R)), device="cuda")
        put = lambda n, v, l: (A.setdefault(n, []).append(v.half().cpu()), N.setdefault(n, []).append(l.cpu()))
        z, D = torch.zeros(len(i), dtype=torch.long, device="cuda"), dict(donor=way == "donor")
        b = bench(g, R, i)
        art, tr, s = go(b, rule)
        h, m = both(b, art, s)
        put("live", h, b.sold.clone()), put("live, exact mixture", m, b.sold.clone())
        cb = bench(g, R, i)
        ca, _, cs = go(cb, TB.Rule(1.0, 6, rule.prior, cheap=True))
        h, m = both(cb, ca, cs)
        put("cheap rule", h, cb.sold.clone()), put("cheap rule, exact mixture", m, cb.sold.clone())
        trace.append(dict(lots=b.sold.tolist(), order=art.order.tolist(), bought=[t.bought.tolist() for t in tr], expected=[[round(float(v), 3) for v in t.expected] for t in tr], seen=[[None if v != v else round(float(v), 3) for v in t.seen.tolist()] for t in tr]))
        fixed = TB.Rule(1.0, 6, rule.prior, True)
        b = bench(g, R, i)
        art, tr, s = go(b, fixed)
        n, e = b.sold.clone(), torch.where(art.order == TB.NONE, z, art.order)
        for f, w in (("edited", e), ("in the donor's order", z)):
            for q, v in zip(("edited", "in the donor's order"), E.deploy(art, b, None, None, None, fit=w, ask=[e, z])):
                put(f"fit {f}, ask {q}", v, n)
        h, m = both(b, art, s)
        put("six lots", h, n), put("six lots, exact mixture", m, n)
        c = bench(g, R, i, C)
        x = go(c, fixed)[0].order
        put("crossed", E.deploy(TB.Ordered(b.tables, b.slots, x), c, None, None, None, **D), n)
        x = torch.where(x == TB.NONE, z, x)
        put("crossed, fit edited, ask edited", E.deploy(TB.Ordered(b.tables, b.slots, x), c, None, None, None), n)
        put("blind", torch.logsumexp(torch.stack([E.deploy(TB.Ordered(b.tables, b.slots, z + o), b, None, None, None) for o in range(4)]), 0) - math.log(4), n)
        put("discard", E.deploy(TB.Ordered(b.tables, b.slots, z + TB.NONE), b, None, None, None, donor=True), n)
        back = torch.tensor([(1 - rule.prior) / 4] * 4 + [rule.prior], device="cuda").log()
        r = bench(g, R, i)
        put("belief put back before lot 4", E.deploy(go(r, fixed, lambda t, v: back.expand_as(v).clone() if t == 3 else v)[0], r, None, None, None, **D), n)
    return {k: torch.cat(v) for k, v in A.items()}, {k: torch.cat(v) for k, v in N.items()}, trace


def packet(name, practice, folder):
    t0, P = time.time(), RD.facts(f"v3_linked_{practice}")
    _, way, prior, sure = P["locked"]
    g, tables, R, C = opened(folder)
    logp, lots, arms, trace = [], [], [], {}
    gone = torch.arange(SO.C, device="cpu")[None, None] >= g["k"].cpu()[:, None, None]
    for kind, T_ in tables.items():
        A, N, trace[kind] = answered(g | dict(tables=T_), R, C, TB.Rule(sure, 6, prior), way)
        for a in A:
            arms.append(f"gpu, {kind}: {a}"), lots.append(N[a].view(-1, 4).numpy().astype(np.int8))
            logp.append(torch.log_softmax(A[a].float().masked_fill(gone, -torch.inf), 2).view(-1, 4, 256, SO.C).numpy().astype(np.float16))
    X = g["first"]
    x = SO.solve(torch.cat([X, X[:, :0]], 1), g["asked"], g["first_y"], torch.ones_like(g["first_y"], dtype=torch.bool), torch.arange(SO.C, device="cuda")[None] < g["k"][:, None])[1].cpu()
    arms.append("gpu: eight rows, all columns, nothing bought"), lots.append(np.zeros_like(lots[0])), logp.append(torch.log_softmax(x.masked_fill(gone, -torch.inf), 2).view(-1, 4, 256, SO.C).numpy().astype(np.float16))
    f = f"{RD.RUNS}/answers_{name}.npz"
    np.savez_compressed(f, logp=np.stack(logp), lots=np.stack(lots), arms=np.array(arms))
    h = hashlib.sha256(open(f, "rb").read()).hexdigest()
    print("answers", h, "arms", len(arms), {k: dict(lots=round(float(np.mean([l for t in v for l in t["lots"]])), 2), orders=np.bincount([o for t in v for o in t["order"]], minlength=5).tolist()) for k, v in trace.items()}, flush=True)
    RD.save(f"v3_linked_{name}", dict(practice=practice, locked=P["locked"], arms=arms, sha256=h, trace=trace, seconds=round(time.time() - t0), complete=True))


if __name__ == "__main__":
    contract.check()
    name, what, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:] if "=" in x), time.time()
    print("card", RD.cap(3), "GB", flush=True)
    if what == "packet":
        packet(name, sys.argv[3], kw.get("dir", f"{RD.RUNS}/packet_v5"))
        raise SystemExit
    seed, groups = int(kw.get("seed", 51)), int(kw.get("groups", 96))
    best, tried = lock(seed + 1000, groups)
    _, way, prior, sure = best
    print("locked", best, json.dumps(tried), flush=True)
    g, R, C, y, kind = invent(seed, groups)
    A, lots, trace = {}, {}, []
    for a in range(0, len(R), SIZE):
        i = torch.arange(a, min(a + SIZE, len(R)), device="cuda")
        b = bench(g, R, i)
        out = b.outside(b.asked)
        put = lambda n, v, l: (A.setdefault(n, []).append(torch.stack([v.mean(1), mean(v, out), mean(v, ~out)], 1)), lots.setdefault(n, []).append(l))
        said = lambda v: -v.clamp(min=math.log(1e-4)).gather(2, y[i][..., None])[..., 0]
        zero = torch.zeros(len(i), dtype=torch.long, device="cuda")
        put("nothing bought, donor's order", E.deploy(TB.Ordered(b.tables, b.slots, zero), b, None, None, y[i], donor=True), b.sold.clone())
        art, tr, s = go(b, TB.Rule(sure, 6, prior))                                          # live: forecast, buy, stop
        h, m = both(b, art, s)
        put("live", said(h), b.sold.clone()), put("live, mixture", said(m), b.sold.clone())
        cb = bench(g, R, i)
        ca, _, cs = go(cb, TB.Rule(1.0, 6, prior, cheap=True))                               # zero lots where only inside is asked, six elsewhere
        h, m = both(cb, ca, cs)
        put("cheap rule", said(h), cb.sold.clone()), put("cheap rule, mixture", said(m), cb.sold.clone())
        trace.append(dict(kind=kind[i].tolist(), lots=b.sold.tolist(), order=art.order.tolist(), expected=[[round(float(z), 3) for z in t.expected] for t in tr], seen=[[None if z != z else round(float(z), 3) for z in t.seen.tolist()] for t in tr]))
        fixed = TB.Rule(1.0, 6, prior, True)
        b = bench(g, R, i)
        art, tr, s = go(b, fixed)
        n, z = b.sold.clone(), zero
        e = torch.where(art.order == TB.NONE, z, art.order)                                  # the attribution is about orders; "another law" keeps the donor's
        for f, w in (("e", e), ("d", z)):
            for q, v in zip("ed", E.deploy(art, b, None, None, y[i], fit=w, ask=[e, z])):
                put(f"fit {f}, ask {q}", v, n)
        h, m = both(b, art, s)
        put("six lots, " + way, said(h), n), put("six lots, mixture", said(m), n)
        c = bench(g, R, i, C)
        x = go(c, fixed)[0].order
        put("crossed", E.deploy(TB.Ordered(b.tables, b.slots, x), c, None, None, y[i], donor=way == "donor"), n)
        put("blind", said(torch.logsumexp(torch.stack([E.deploy(TB.Ordered(b.tables, b.slots, z + o), b, None, None, None, donor=way == "donor") for o in range(4)]), 0) - math.log(4)), n)
        put("discard", E.deploy(TB.Ordered(b.tables, b.slots, z + TB.NONE), b, None, None, y[i], donor=True), n)
        back = torch.tensor([(1 - prior) / 4] * 4 + [prior], device="cuda").log()
        r = bench(g, R, i)
        put("belief put back before lot 4", E.deploy(go(r, fixed, lambda t, v: back.expand_as(v).clone() if t == 3 else v)[0], r, None, None, y[i], donor=way == "donor"), n)
        r = bench(g, R, i)
        again = go(r, fixed)[2].belief
        assert torch.equal(again, s.belief)
    A, lots = {k: torch.cat(v).cpu() for k, v in A.items()}, {k: torch.cat(v).cpu().float() for k, v in lots.items()}
    kind, res = kind.cpu(), {}
    for j, k in enumerate((*KINDS, "all")):
        m = kind == j if j < 4 else kind >= 0
        P = {a: A[a][m] + PRICE * lots[a][m][:, None] for a in A}
        block = lambda v: v if j < 4 else v.view(-1, 4).mean(1)                              # the group is the unit
        d = lambda a, b, c=0: pair(block(P[b][:, c]), block(P[a][:, c]))
        res[k] = dict(priced={a: round(float(P[a][:, 0].mean()), 4) for a in A}, lots={a: round(float(lots[a][m].mean()), 2) for a in A}, right=round(float(torch.tensor([o for t in trace for o in t["order"]])[m].remainder(2).eq(1).float().mean()), 3),
                      over={"live over nothing bought": d("live", "nothing bought, donor's order"), "live over its mixture": d("live", "live, mixture"), "live over six lots": d("live", "six lots, " + way), "live over the cheap rule": d("live", "cheap rule"), "six lots over its mixture, same fits": d("six lots, " + way, "six lots, mixture"), "live over discard": d("live", "discard"),
                            "own feedback over crossed": d("six lots, " + way, "crossed"), "own feedback over blind": d("six lots, " + way, "blind"), "carried over put back": d("six lots, " + way, "belief put back before lot 4"),
                            **({f"questions' routing, {p}": d("fit e, ask e", "fit e, ask d", c) for p, c in (("outside", 1), ("inside", 2))} | {f"fitted rows' routing, {p}": d("fit e, ask e", "fit d, ask e", c) for p, c in (("outside", 1), ("inside", 2))} if j < 3 else {})})
        print(k, json.dumps(res[k]["priced"]), json.dumps({a: v for a, v in res[k]["lots"].items() if a.startswith("live")}), flush=True)
        raw = lambda a, b: pair(block(A[b][m][:, 0]), block(A[a][m][:, 0]))
        res[k]["raw"] = {f"{a} over {b}": raw(a, b) for a, b in (("live", "six lots, " + way), ("live", "cheap rule"), ("live", "live, mixture"))}      # without the price of lots
        for a, v in (res[k]["over"] | {f"RAW {x}": v for x, v in res[k]["raw"].items()}).items():
            print("  ", k, a, v, flush=True)
    RD.save(f"v3_linked_{name}", dict(groups=groups, seed=seed, locked=best, tried=tried, results=res, trace=trace, seconds=round(time.time() - t0), complete=True))
