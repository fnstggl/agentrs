"""Does paid evidence say WHICH operation to reuse, or only that something changed? (R000052/F99)
python twins.py NAME PRACTICE [groups=128 seed=71 train=384]      PRACTICE: record of banked.py whose locked rule is used

A group has two recipients, A and B: the same donor, node, readout, first rows, bank, lots and questions; outside, the operation of that node is replaced by two DIFFERENT ones. Six telling lots for everybody (live path, forecast before every lot).
  own        the recipient's choice (keep / node, table, order, sign / another law)
  swapped    in the recipient's own chosen node ONLY the table comes from the ranking of the twin; order and sign of ANY table are those the recipient's own labels prefer, which favours this arm. Not an edit of a node: left as it is
  swapped, the twin's order and sign too
  restored   the own table put back: must be the same numbers
  blind      in the chosen node the table a TRAINED selector prefers that sees everything but the labels of the lots (384 practice groups, seed + 1000); order and sign as above
  told       in the chosen node the right word (ceiling of retrieval); order and sign as above
  keep, no operations
Everything is deployed afresh from the recipient's true 32 rows ("fresh"), and with the donor's rows too ("all rows").
  sharper    the same words with a third of their own error, table numbers, node, order and sign FROZEN from the first bank; "chosen anew": the whole choice again on them
Groups are the units (mean of the twins). Differences: positive = the first is better."""
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import bank as BK, contract, episode as E, records as RD
from evidence import pair
import banked as B

T, D, F = B.T, B.D, B.F


def shelves(r, use):
    """As banked.shelf, and the same tables with a third of their own part -> two banks, operation of every table"""
    a, b = np.meshgrid(B.grid, B.grid, indexing="ij")
    u = lambda t: BK.units(torch.tensor(t)[None])[0].numpy()
    out = []
    for o in use:
        for _ in (0, 1):
            c, turn, sign, own = r.uniform(.75, .99), int(r.integers(2)), int(r.integers(2)), u(B.smooth(r))
            f = lambda c_: (lambda t: (t.T if turn else t) * (1 - 2 * sign))(c_ * u(B.OPS[o](a, b)) + math.sqrt(1 - c_ * c_) * own)
            e = math.sqrt(1 - c * c) / 3
            out.append((f(c), f(math.sqrt(1 - e * e)), o))
    while len(out) < T:
        t = u(B.smooth(r))
        out.append((t, t, -1))
    i = r.permutation(T)
    return *(np.stack([out[j][q] for j in i]).astype(np.float32) for q in (0, 1)), np.array([out[j][2] for j in i])


def invent(seed, groups):
    G, key = [], 0
    a, b = np.meshgrid(B.grid, B.grid, indexing="ij")
    while len(G) < 2 * groups:
        r = np.random.default_rng([seed, 7, key])
        key += 1
        d, k = int(r.integers(6, D + 1)), int(r.integers(2, 5))
        X = r.normal(0, 1, (4096, D)).astype(np.float32)
        X[:, d:] = 0
        use, node, slots = r.choice(len(B.OPS), 4, replace=False), int(r.integers(2)), r.permutation(d)[:4]
        ops = [int(use[0]), int(use[1])]
        new = r.permutation([int(o) for o in use if o != ops[node]])[:2]
        tr = BK.units(torch.tensor(np.stack([B.OPS[o](a, b) for o in (*ops, *new)]))).numpy().astype(np.float32)
        c, side = int(r.choice([q for q in range(d) if q not in slots])), int(r.choice([-1, 1]))
        outside = side * X[:, c] > 0
        q = [BK.quantities(torch.tensor(tr)[None], torch.tensor(slots)[None], torch.tensor([[0, 2]]), torch.tensor([h]), torch.tensor(X)[None], torch.ones(1, len(X), dtype=torch.bool))[0].numpy() for h in (0, *(BK.named(4, node, t, 0, 0) for t in (2, 3)))]
        W, o, p = r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)
        s = [np.sin(v @ W.T + p) @ o for v in q]
        cuts = np.quantile(s[0], np.arange(1, k) / k)
        f, ga, gb = (np.searchsorted(cuts, v) for v in s)
        inn, out = np.nonzero(~outside[1024:])[0] + 1024, np.nonzero(outside[1024:])[0] + 1024
        if min((x[out] != y[out]).mean() for x, y in ((f, ga), (f, gb), (ga, gb))) < .15 or np.bincount(f[:1024], minlength=k).min() < 1024 / k / 3 or len(np.unique(f[inn[:F]])) < 2:
            continue
        flip = int(r.integers(2))
        lots, ask = np.stack([inn[F:F + 24], out[:24]][::-1 if flip else 1]), np.concatenate([inn[200:328], out[200:328]])
        t0, t1, what = shelves(r, use)
        for j, g in enumerate((ga, gb)):
            y = np.where(outside, g, f)
            G.append(dict(first=X[inn[:F]], first_y=f[inn[:F]], lots=X[lots], asked=X[ask], donor_X=X[:1024], donor_y=f[:1024], k=k, slots=slots, tables=t0, sharper=t1, replies=y[lots], y=y[ask], what=what, ops=ops, node=node, new=int(new[j]), other=int(new[1 - j])))
    t = lambda q: torch.as_tensor(np.stack([g[q] for g in G]), device="cuda")
    return {q: t(q) for q in G[0] if q not in ("replies", "y")}, np.stack([g["replies"] for g in G]), t("y")


# ---------------------------------------------------------------- the trained selector that never sees a label of a lot
def seen(tables, nodes):
    """What can be known about a table without the recipient's labels: likeness to its likest and second likest companion, to the donor's two tables, roughness -> [B, 2 nodes, T, features]"""
    B_, w = len(tables), torch.exp(-BK.GRID.to(tables.device) ** 2 / 2)
    w = w[:, None] * w[None]
    w = w / w.sum()
    t = tables.flatten(2) * w.flatten().sqrt()
    u = tables.transpose(2, 3).flatten(2) * w.flatten().sqrt()
    like = torch.maximum((t @ t.transpose(1, 2)).abs(), (t @ u.transpose(1, 2)).abs())       # [B, T, T], order and sign do not count
    top = like.masked_fill(torch.eye(tables.shape[1], dtype=torch.bool, device=tables.device), 0).topk(2, 2).values
    rough = (((tables[:, :, 1:] - tables[:, :, :-1]) ** 2 * w[1:]).sum((2, 3)) + ((tables[..., 1:] - tables[..., :-1]) ** 2 * w[:, 1:]).sum((2, 3)))
    r = torch.arange(B_, device=tables.device)
    don = torch.stack([like[r, nodes[:, q] // 2] for q in (0, 1)], 2)                         # [B, T, 2]
    return torch.stack([torch.cat([top, rough[..., None].log(), don[..., [q, 1 - q]], (don > .999).float()[..., [q, 1 - q]]], 2) for q in (0, 1)], 1)


def selector(g, nodes):
    """Trained on practice groups to name a table of the operation that is needed, on the right node"""
    r = torch.arange(len(nodes), device="cuda")
    f = seen(BK.units(g["tables"]), nodes)[r, g["node"]]
    m, s = f.mean((0, 1)), f.std((0, 1)) + 1e-6
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(f.shape[-1], 32), torch.nn.GELU(), torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)).cuda()
    want, hold = g["what"] == g["new"][:, None], r >= len(r) * 3 // 4
    o, best = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=.01), (math.inf, None)
    for step in range(1500):
        p = torch.log_softmax(net((f - m) / s)[..., 0], 1)
        l = -torch.logsumexp(p.masked_fill(~want, -1e9), 1)
        l[~hold].mean().backward()
        o.step()
        o.zero_grad()
        if step % 25 == 0 and float(l[hold].detach().mean()) < best[0]:
            best = float(l[hold].detach().mean()), {k: v.detach().clone() for k, v in net.state_dict().items()}, float((want.gather(1, p.argmax(1)[:, None])[:, 0])[hold].float().mean())
    net.load_state_dict(best[1])
    return (lambda t, n: net((seen(BK.units(t), n) - m) / s)[..., 0].detach()), dict(held_loss=round(best[0], 3), held_right=round(best[2], 3), chance=round(2 / T, 3))


def oriented(belief, node, table):
    """Hypothesis with ``table`` in ``node``, order and sign as ``belief`` [B, 8T + 2] prefers"""
    r = torch.arange(len(belief), device=belief.device)
    v = belief[:, 1:8 * T + 1].view(-1, 2, T, 4)[r, node, table]
    return 1 + node * 4 * T + table * 4 + v.argmax(1)


@torch.no_grad()
def judged(g, R, y, rule, blind):
    A, notes = {}, []
    fixed = BK.Rule(1., 6, rule["prior"], True, False, rule["keep"], rule["gain"], rule["trust"])
    for i in B.groups_of(R):
        b = B.bench(g, R, i)
        art, tr, s = B.go(b, fixed)
        far, r, twin = b.outside(b.asked).float(), torch.arange(len(i), device="cuda"), torch.arange(len(i), device="cuda") ^ 1
        edit = (art.change > 0) & (art.change <= 8 * T)
        node, table = (art.change - 1).clamp(0, 8 * T - 1) // (4 * T), (art.change - 1).clamp(0, 8 * T - 1) % (4 * T) // 4
        rank = s.belief[:, 1:8 * T + 1].view(-1, 2, T, 4).amax(3)[twin][r, node]             # the twin's ranking of the tables, for the node the recipient chose
        his = rank.argmax(1)
        put_in = lambda t, who=s.belief: torch.where(edit, oriented(who, node, t), art.change)
        right = g["what"][i] == g["new"][i][:, None]
        told = torch.where(right, s.belief[:, 1:8 * T + 1].view(-1, 2, T, 4).amax(3)[r, node], -torch.inf).argmax(1)
        arms = {"own": art.change, "swapped": put_in(his), "swapped, the twin's order and sign too": put_in(his, s.belief[twin]), "blind": put_in(blind(b.tables, s.nodes)[r, node].argmax(1)), "told": put_in(told), "keep": torch.zeros_like(art.change)}
        assert torch.equal(put_in(table), art.change)
        sharp = B.bench(g, R, i, tables="sharper")
        sharp.sold = b.sold.clone()

        def put(n, logp):
            l = -logp.clamp(min=math.log(1e-4)).gather(2, y[i][..., None])[..., 0]
            A.setdefault(n, []).append(torch.stack([(l * far).sum(1) / far.sum(1), (l * (1 - far)).sum(1) / (1 - far).sum(1)], 1).cpu())
        for way, donor in (("fresh", False), ("all rows", True)):
            for n, h in arms.items():
                put(f"{n}, {way}", E.deploy(art.swapped(h), b, None, None, None, donor=donor))
                if n in ("own", "swapped", "told"):
                    put(f"{n}, sharper, {way}", E.deploy(BK.Grafted(sharp.tables, sharp.slots, s.nodes, h), sharp, None, None, None, donor=donor))
            put(f"restored, {way}", E.deploy(art.swapped(arms["swapped"]).swapped(art.change), b, None, None, None, donor=donor))
            z = B.bench(g, R, i, tables="sharper")
            a2, _, _ = B.go(z, fixed)
            put(f"chosen anew, sharper, {way}", E.deploy(a2, z, None, None, None, donor=donor))
        X, ya, on = b.bought()
        put("no operations, fresh", BK.TB.solved(X, b.asked, ya, on, b.classes, 64))
        W = g["what"][i]
        notes.append(torch.stack([edit, edit & (node == g["node"][i]), edit & (node == g["node"][i]) & right[r, table], edit & (node == g["node"][i]) & (W[r, table] == g["other"][i]), edit & (his == table), art.change == 0, art.change > 8 * T], 1).float().cpu())
    return {k: torch.cat(v) for k, v in A.items()}, torch.cat(notes)


if __name__ == "__main__":
    contract.check()
    name, practice, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    n, seed, m = int(kw.get("groups", 128)), int(kw.get("seed", 71)), int(kw.get("train", 384))
    rule = RD.facts(f"v3_banked_{practice}")["locked"]
    g, R, y = invent(seed + 1000, m)
    nodes = torch.cat([BK.donors(B.bench(g, R, i)) for i in B.groups_of(R)])
    blind, how = selector(g, nodes)
    print("blind selector", how, round(time.time() - t0), "s", flush=True)
    g, R, y = invent(seed, n)
    A, notes = judged(g, R, y, rule, blind)
    said = dict(zip(("an edit of a node", "on the right node", "the right operation", "the twin's operation", "the twin's table is the same", "keep", "another law"), [round(float(x), 3) for x in notes.mean(0)]))
    print(said, flush=True)
    loss = {k: [round(float(x), 4) for x in v.mean(0)] for k, v in A.items()}
    out, some = {}, notes[:, 0].view(-1, 2)
    for way in ("fresh", "all rows"):
        by = lambda k: A[f"{k}, {way}"][:, 0].view(-1, 2)
        some_ = some.sum(1) > 0
        for a, b in (("own", "swapped"), ("own", "swapped, the twin's order and sign too"), ("own", "blind"), ("told", "own"), ("own", "keep"), ("told", "keep"), ("own", "restored"), ("own, sharper", "own"), ("own, sharper", "swapped, sharper"), ("told, sharper", "told"), ("chosen anew, sharper", "own, sharper")):
            d = [by(b).mean(1), by(a).mean(1)]
            e = [(by(q) * some).sum(1)[some_] / some.sum(1)[some_] for q in (b, a)]
            out[f"{way}: {a} over {b}"] = dict(all=pair(*d), edits=pair(*e))
    nop = A["no operations, fresh"][:, 0].view(-1, 2).mean(1)
    for a in ("own", "told", "told, sharper", "chosen anew, sharper", "blind"):
        out[f"fresh: {a} over no operations"] = dict(all=pair(nop, A[f"{a}, fresh"][:, 0].view(-1, 2).mean(1)))
    for k, v in loss.items():
        print("   ", f"{k:55s}", v, flush=True)
    for k, v in out.items():
        print("      ", f"{k:62s}", v, flush=True)
    c = lambda k: out[f"fresh: {k}"]["all"][1] > 0
    verdict = dict(identity=c("own over swapped"), over_the_trained_blind_selector=c("own over blind"), restored=out["fresh: own over restored"]["all"] == [0.0, 0.0, 0.0], reuse_pays=c("own over no operations"))
    print(verdict, flush=True)
    RD.save(f"v3_twins_{name}", dict(groups=n, seed=seed, rule=rule, selector=how, picked=said, loss=loss, results=out, verdict=verdict, seconds=round(time.time() - t0), complete=True))
