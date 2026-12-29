"""The ordered node on the live path (R000049/F96, R000050/F97): episode.research_episode buys, forecasts and stops, episode.deploy fits a new readout from the artifact. No learned part.
python linked.py practice NAME [groups=96 seed=51]      locks the rule of buying and the way of deploying on groups of seed + 1000, then judges fresh ones
Way of deploying: "own" only the bought rows are fitted; "donor" the donor's 1024 rows too, his side as it is, the other through the order; where the belief says "another law", only the rows bought there speak outside.
Arms with matched purchases (six telling lots for everyone, one choice of the order, frozen):  fit x ask y with e = the order chosen, d = the donor's; one fit answers both; crossed: the choice has heard another recipient, the fit has true labels
State: belief carried; put back to the prior before lot 4 (rows and purchases unchanged); rebuilt from all lots (must be the same numbers)."""
import json
import math
import sys
import time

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


def mixture(b, art, s):
    """The strong cheap control on the same purchases: every order with the donor's readout and "another law" with a new one, weighed by the belief"""
    B, dev = b.B, b.dev
    out = b.outside(b.asked)
    zero = torch.zeros(B, dtype=torch.long, device=dev)
    donor = TB.quantities(art.tables, art.slots, b.donor_X, b.outside(b.donor_X) & False, zero)
    on = torch.ones_like(b.donor_y, dtype=torch.bool)
    h = [TB.solved(donor, TB.quantities(art.tables, art.slots, b.asked, out, zero + o), b.donor_y, on, b.classes) for o in range(4)]
    new = E.deploy(TB.Ordered(art.tables, art.slots, zero + TB.NONE), b, None, None, None, fit=zero, ask=zero, donor=True)
    return torch.logsumexp(torch.stack(h + [new], 1) + torch.log_softmax(s.belief, 1)[:, :, None, None], 1)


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
                for way in ("own", "donor"):
                    L.setdefault(way, []).append(E.deploy(art, b, None, None, y[i], donor=way == "donor").mean(1) + PRICE * b.sold)
            for way, v in L.items():
                tried[f"{way}, prior {prior}, sure {sure}"] = v = round(float(torch.cat(v).mean()), 4)
                if best is None or v < best[0]:
                    best = v, way, prior, sure
    return best, tried


if __name__ == "__main__":
    contract.check()
    what, name, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]), time.time()
    print("card", RD.cap(3), "GB", flush=True)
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
        put("live", E.deploy(art, b, None, None, y[i], donor=way == "donor"), b.sold.clone()), put("live, mixture", said(mixture(b, art, s)), b.sold.clone())
        trace.append(dict(kind=kind[i].tolist(), lots=b.sold.tolist(), order=art.order.tolist(), expected=[[round(float(z), 3) for z in t.expected] for t in tr], seen=[[None if z != z else round(float(z), 3) for z in t.seen.tolist()] for t in tr]))
        fixed = TB.Rule(1.0, 6, prior, True)
        b = bench(g, R, i)
        art, tr, s = go(b, fixed)
        n, z = b.sold.clone(), zero
        e = torch.where(art.order == TB.NONE, z, art.order)                                  # the attribution is about orders; "another law" keeps the donor's
        for f, w in (("e", e), ("d", z)):
            for q, v in zip("ed", E.deploy(art, b, None, None, y[i], fit=w, ask=[e, z])):
                put(f"fit {f}, ask {q}", v, n)
        put("six lots, " + way, E.deploy(art, b, None, None, y[i], donor=way == "donor"), n), put("six lots, mixture", said(mixture(b, art, s)), n)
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
                      over={"live over nothing bought": d("live", "nothing bought, donor's order"), "live over its mixture": d("live", "live, mixture"), "live over six lots": d("live", "six lots, " + way), "live over discard": d("live", "discard"),
                            "own feedback over crossed": d("six lots, " + way, "crossed"), "own feedback over blind": d("six lots, " + way, "blind"), "carried over put back": d("six lots, " + way, "belief put back before lot 4"),
                            **({f"questions' routing, {p}": d("fit e, ask e", "fit e, ask d", c) for p, c in (("outside", 1), ("inside", 2))} | {f"fitted rows' routing, {p}": d("fit e, ask e", "fit d, ask e", c) for p, c in (("outside", 1), ("inside", 2))} if j < 3 else {})})
        print(k, json.dumps(res[k]["priced"]), json.dumps({a: v for a, v in res[k]["lots"].items() if a.startswith("live")}), flush=True)
        for a, v in res[k]["over"].items():
            print("  ", k, a, v, flush=True)
    RD.save(f"v3_linked_{name}", dict(groups=groups, seed=seed, locked=best, tried=tried, results=res, trace=trace, seconds=round(time.time() - t0), complete=True))
