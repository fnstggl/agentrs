"""The linked handoff (R000061/F109, with F104, F107, F108): do operations learned from NEW problems let an investigator learn more from the replies it PAYS for than operations from equally long replay?
python handoff.py NAME GROWN PRACTICE [groups=8 key=0 streams=0]      GROWN: record of growing.py (its words of every stream); PRACTICE: another such record, on whose streams the blind selector is trained (other groups are drawn if it is the same)

A stream has four hidden operations; its investigator owns the words it learned: after four problems (``four``) and from there after 12 more NEW problems, the same number of REPLAYS, or new ROWS of the old problems. Word j of every one of these banks
descends from word j of ``four``: the candidates are aligned by descent. Eight words of other streams (their ``four``) stand among them, in the same places for everybody; nobody has names.
Donor: 1024 rows, a law of two operations on two pairs of columns; nobody says which columns. Recipient: beyond a border one of the operations is replaced. Its TWIN has the same donor, first rows, lots and questions, but another replacement: only replies differ.
Held the same for all scorers: columns and nodes read off the donor's rows with ``four``; the belief after the eight first rows (inside, they say nothing); six lots of four rows beyond the border. Forked: ONLY the tables that foretell and score the 24 replies.
The likeliest edit (round 36: always edit) goes as a NUMBER through bank.Grafted into one deployment bank, the same for all, and is fitted afresh on the recipient's true 32 rows.
  own       scored with the true replies          crossed    scored with the twin's replies, fitted on the true rows          restored   scored with the true ones again: must be the same numbers
  trained blind   node and table from a selector that sees everything but the replies (trained on practice groups), order and sign as the recipient's own labels prefer, which favours it
  best blind      no replies: the ONE edit that is best for both twins together, chosen in hindsight on half of the questions and judged on the other half: no blind rule can know more than that
  keep, told (the word nearest to the needed operation, on the right node), no operations
Scoring is a sum over rows: an investigator whose recipient state is erased and computed again from the same 32 rows makes the same choice (checked). So nothing here can credit a carried state (F108).
Units: streams = independent histories. Differences: positive = the first is better."""
import itertools
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import bank as BK, contract, episode as E, records as RD, streams as ST, tables as TB
from evidence import pair
import twins as TW

D, F, T, OWN, SCORERS = ST.D, 8, 12, 4, ("four", "new 16", "replay 16", "rows 16", "true")
DEPLOY = ("four", "new 16", "replay 16", "true")
T0 = time.time()
GRID = np.linspace(-4, 4, 65)
A_, B_ = np.meshgrid(GRID, GRID, indexing="ij")


def spread(f):
    """A function with mean 0 and spread 1 on standard normal inputs, as a function"""
    z = f(*np.random.default_rng(3).normal(size=(2, 8192)))
    m, s = z.mean(), z.std()
    return lambda a, b: ((f(a, b) - m) / s).clip(-4, 4)


def shelves(name):
    """-> facts of the record, tables {bank: [S, 4, 65, 65]} of all its words, networks of ``four``"""
    R, W = RD.facts(f"v3_growing_{name}"), torch.load(f"{RD.RUNS}/v3_growing_{name}_losses.pt", weights_only=False)["words"]
    x = torch.as_tensor(np.stack([A_, B_], -1).reshape(1, -1, 2), dtype=torch.float32, device="cuda")
    one = lambda b: [torch.cat([part[j] for part in W[b]]).float().cuda() for j in range(6)]
    draw = lambda P: torch.cat([ST.say([p[i] for p in P], x.expand(len(i), -1, -1)) for i in torch.arange(len(P[0]), device="cuda").split(64)]).view(-1, OWN, 65, 65).clamp(-6, 6)
    with torch.no_grad():
        tabs = {b: draw(one(b)) for b in SCORERS if b != "true"}
    S = len(tabs["four"])
    tabs["true"] = torch.as_tensor(np.stack([[spread(f)(A_, B_) for f in ST.operations(R["seed"], s)] for s in range(S)]), dtype=torch.float32, device="cuda")
    perm = named(tabs)
    return R, tabs, one("four"), perm


def named(tabs):
    """For the host only: which operation each word of ``four`` stands for, one to one, the pairing with the highest likeness; then tabs["true"] is put in the words' places, read and signed as they are -> [S, 4]"""
    near, all_ = alike(tabs["four"], tabs["true"]), torch.tensor(list(itertools.permutations(range(OWN))), device="cuda")
    perm = all_[near[:, torch.arange(OWN, device="cuda"), all_].sum(2).argmax(1)]
    t = tabs["true"].gather(1, perm[..., None, None].expand(-1, -1, 65, 65))
    w = torch.exp(-BK.GRID.cuda() ** 2 / 2)
    c = lambda a: (BK.units(a) * BK.units(tabs["four"]) * w[:, None] * w).sum((2, 3)) / w.sum() ** 2
    a, b = c(t), c(t.transpose(2, 3))
    turn = (b.abs() > a.abs())[..., None, None]
    tabs["true"] = torch.where(turn, t.transpose(2, 3), t) * torch.where(turn, b[..., None, None], a[..., None, None]).sign()
    return perm


def alike(a, b):
    """|correlation| of tables a [S, n, ..] with b [S, m, ..] on normal inputs, the better of both orders -> [S, n, m]"""
    w = torch.exp(-BK.GRID.to(a.device) ** 2 / 2)
    w = (w[:, None] * w[None] / w.sum() ** 2).flatten().sqrt()
    f = lambda t: BK.units(t).flatten(2) * w
    return torch.maximum((f(a) @ f(b).transpose(1, 2)).abs(), (f(a) @ f(b.transpose(2, 3)).transpose(1, 2)).abs())


def invent(seed, S, groups, key):
    """[S x groups x 2] recipients; ``use``: numbers of the stream's operations"""
    G = []
    for s in range(S):
        ops, r, n = [spread(f) for f in ST.operations(seed, s)], np.random.default_rng([seed, s, 77, key]), 0
        while n < groups:
            d, k = int(r.integers(6, D + 1)), int(r.integers(2, 5))
            X = r.normal(0, 1, (3072, D)).astype(np.float32)
            X[:, d:] = 0
            use, node, slots = r.permutation(4), int(r.integers(2)), r.permutation(d)[:4]
            c, side = int(r.choice([q for q in range(d) if q not in slots])), int(r.choice([-1, 1]))
            outside = side * X[:, c] > 0
            v = lambda o, q: ops[o](X[:, slots[2 * q]], X[:, slots[2 * q + 1]])
            q0 = np.stack([v(use[0], 0), v(use[1], 1)], 1)
            W, o, p = r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)
            say = lambda q: np.sin(q @ W.T + p) @ o
            cuts = np.quantile(say(q0), np.arange(1, k) / k)
            f = np.searchsorted(cuts, say(q0))
            g = []
            for new in use[2:]:
                q1 = q0.copy()
                q1[:, node] = v(new, node)
                g.append(np.searchsorted(cuts, say(q1)))
            inn, out = np.nonzero(~outside[1024:])[0] + 1024, np.nonzero(outside[1024:])[0] + 1024
            if min((a[out] != b[out]).mean() for a, b in ((f, g[0]), (f, g[1]), (g[0], g[1]))) < .15 or np.bincount(f[:1024], minlength=k).min() < 1024 / k / 3 or len(np.unique(f[inn[:F]])) < 2:
                continue
            flip, places = int(r.integers(2)), r.permutation(T)
            lots, ask = np.stack([inn[F:F + 24], out[:24]][::-1 if flip else 1]), np.concatenate([inn[200:456], out[200:456]])
            others = [(s + 1 + int(j)) % S for j in r.choice(min(S - 1, 8), 2, replace=False)]
            for j in (0, 1):
                y = np.where(outside, g[j], f)
                G.append(dict(first=X[inn[:F]], first_y=f[inn[:F]], lots=X[lots], asked=X[ask], donor_X=X[:1024], donor_y=f[:1024], k=k, d=d, replies=y[lots], y=y[ask], stream=s, others=others, places=places, node=node, new=int(use[2 + j]), slots=slots, use=use[:2].copy()))
            n += 1
    t = lambda q: torch.as_tensor(np.stack([g[q] for g in G]), device="cuda")
    return {q: t(q) for q in G[0]}


def bank(tabs, g, b, shuffled=True):
    """[B, T, 65, 65]: the stream's own words as ``b`` has them, two other streams' words as ``four`` has them, in the places of the group"""
    own, far = tabs[b][g["stream"]], tabs["four"][g["others"]].flatten(1, 2)
    return torch.cat([own, far], 1).gather(1, g["places"][..., None, None].expand(-1, -1, 65, 65))


@torch.no_grad()
def interpreted(nets, g):
    """The donor read with ``four``: words and columns of his two nodes -> slots [B, 4], nodes [B, 2] (table * 2 + order 0). One reading a group: twins share the donor"""
    i = torch.arange(0, len(g["k"]), 2, device="cuda")
    at = torch.cat([g["stream"][i, None] * OWN + torch.arange(OWN, device="cuda"), (g["others"][i][..., None] * OWN + torch.arange(OWN, device="cuda")).flatten(1)], 1).gather(1, g["places"][i])
    w, c, _ = ST.explain([p[at.flatten()] for p in nets], T, g["donor_X"][i], g["donor_y"][i], g["k"][i], g["d"][i])
    two = lambda v: v.repeat_interleave(2, 0)
    return two(c.flatten(1)), two(w) * 2


def oriented(belief, node, table):
    """Order and sign the own labels prefer for ``table`` on ``node``"""
    r = torch.arange(len(node), device=node.device)
    j = belief[:, 1:-1].view(len(node), 2, -1, 4)[r, node, table].argmax(1)
    return 1 + node * 4 * T + table * 4 + j


@torch.no_grad()
def played(g, tabs, perm, slots, nodes, rule, blind, size=32):
    """-> {(scorer, replies, deployment): [B] loss}, notes per recipient"""
    L, note, B = {}, {}, len(g["k"])
    put = lambda k, i, v: L.setdefault(k, torch.zeros(B)).__setitem__(i.cpu(), v.float().cpu())
    mark = lambda k, i, v: note.setdefault(k, torch.zeros(B)).__setitem__(i.cpu(), v.float().cpu())
    for i in torch.arange(B, device="cuda").split(size):
        h = {k: v[i] for k, v in g.items()}
        r, twin, zero = torch.arange(len(i), device="cuda"), torch.arange(len(i), device="cuda") ^ 1, torch.zeros(len(i), dtype=torch.long, device="cuda")
        all_ = {b: bank(tabs, h, b) for b in SCORERS}
        def bench(b, heard=None):
            return BK.Bank(*(h[k] for k in ("first", "first_y", "lots", "asked", "donor_X", "donor_y", "k")), slots[i], all_[b], h["replies"], heard)
        full = bench("four")
        full.sold += 6
        lost = lambda dep, change, donor=False: E.deploy(BK.Grafted(BK.units(all_[dep]), slots[i], nodes[i], change), full, None, None, h["y"], donor=donor)
        kind = lambda c: torch.where((c > 0) & (c <= 8 * T), h["places"][r, (c - 1).clamp(0, 8 * T - 1) % (4 * T) // 4], -1)      # which word stands there: 0..3 the stream's own
        op = perm[h["stream"]]                                                               # operation of each own word
        change = {}
        for b in SCORERS:
            for way, heard in (("own", None), ("crossed", h["replies"][twin]), ("restored", None)):
                q = bench(b, heard)
                _, trace, s = BK.episode(rule, q, nodes=nodes[i], common=all_["four"])
                c = change[b, way] = BK.actions(s)[:, 1]
                assert bool((q.sold == 6).all()) and q._true is h["replies"]
                if way == "own":
                    mark(f"{b}: surprise of the replies", i, torch.stack([t.seen for t in trace]).mean(0))
                    w = kind(c)
                    mark(f"{b}: right word", i, (w >= 0) & (w < OWN) & (op[r, w.clamp(0, OWN - 1)] == h["new"]))
                    mark(f"{b}: right word and node", i, (w >= 0) & (w < OWN) & (op[r, w.clamp(0, OWN - 1)] == h["new"]) & same(slots[i], (c - 1) // (4 * T), h))
                    if b == "four":
                        belief = s.belief
                        sel = blind(q.tables, nodes[i]).flatten(1).argmax(1)
                        change["trained blind", "own"] = oriented(belief, sel // T, sel % T)
                        x = h["places"].argsort(1)[r, (op == h["new"][:, None]).float().argmax(1)]      # the word nearest to the needed operation
                        at = torch.stack([same(slots[i], torch.full_like(zero, q_), h) for q_ in (0, 1)], 1).float().argmax(1)
                        change["told", "own"] = oriented(belief, at, x)
                if way == "restored":
                    assert torch.equal(c, change[b, "own"]), "not restored"
        change["keep", "own"] = zero
        for (b, way), c in change.items():
            for dep in DEPLOY:
                l = lost(dep, c)
                put((b, way, dep), i, l.mean(1))
                if dep == "four":
                    put((b, way, "four, second half"), i, l[:, 1::2].mean(1))
                    put((b, way, "four, donor's rows too"), i, lost(dep, c, True).mean(1))
        a = torch.stack([lost("four", torch.full_like(zero, c)) for c in range(8 * T + 1)], 1)      # every edit, for the best blind one
        if int(i[0]) % (size * 4) == 0:
            print("recipients", int(i[-1]) + 1, "of", B, round(time.time() - T0), "s", flush=True)
        both = (a[:, :, ::2].mean(2) + a[twin][:, :, ::2].mean(2)).argmin(1)
        put(("best blind", "own", "four, second half"), i, a[r, both][:, 1::2].mean(1))
        X, ya, on = full.bought()
        put(("no operations", "own", "four"), i, -TB.solved(X, full.asked, ya, on, full.classes, 64).clamp(min=math.log(1e-4)).gather(2, h["y"][..., None])[..., 0].mean(1))
    return L, note


def same(slots, node, h):
    """Does ``node`` of the reading stand on the columns whose operation was replaced?"""
    r = torch.arange(len(slots), device=slots.device)
    a = torch.stack([slots[r, 2 * node], slots[r, 2 * node + 1]], 1).sort(1).values
    b = torch.stack([h["slots"][r, 2 * h["node"]], h["slots"][r, 2 * h["node"] + 1]], 1).sort(1).values
    return (a == b).all(1)


def selector(seed, tabs, nets, perm, groups, key):
    """The blind selector: trained on practice groups to name a word near to the needed operation, on the right node"""
    g = invent(seed, len(tabs["four"]), groups, key)
    slots, nodes = interpreted(nets, g)
    near = perm[g["stream"]]
    what = torch.cat([near, torch.full((len(near), T - OWN), -1, device="cuda")], 1).gather(1, g["places"])
    node = torch.where(same(slots, torch.zeros_like(g["node"]), g), 0, 1)
    f, how = TW.selector(dict(tables=bank(tabs, g, "four"), node=node, what=what, new=g["new"]), nodes)
    return f, how


def report(L, note, S):
    per = lambda k: L[k].view(S, -1).mean(1)
    loss = {" | ".join(k): round(float(v.mean()), 4) for k, v in L.items()}
    out = {}
    for dep in DEPLOY:
        x = lambda b, way="own": per((b, way, dep))
        for a, b in (("new 16", "replay 16"), ("new 16", "four"), ("replay 16", "four"), ("new 16", "rows 16"), ("rows 16", "replay 16"), ("true", "new 16")):
            out[f"{dep}: {a} over {b}, own replies"] = pair(x(b), x(a))
            out[f"{dep}: {a} over {b}, more than with crossed replies"] = pair(x(b) - x(b, "crossed"), x(a) - x(a, "crossed"))
        for a in SCORERS:
            out[f"{dep}: {a}, own over crossed"] = pair(x(a, "crossed"), x(a))
        for b in ("trained blind", "keep"):
            out[f"{dep}: new 16 over {b}"] = pair(x(b), x("new 16"))
        out[f"{dep}: told over new 16"] = pair(x("new 16"), x("told"))
    half = lambda b: per((b, "own", "four, second half"))
    out["four: new 16 over best blind"], out["four: replay 16 over best blind"] = pair(half("best blind"), half("new 16")), pair(half("best blind"), half("replay 16"))
    out["four, donor's rows too: new 16 over replay 16, own replies"] = pair(per(("replay 16", "own", "four, donor's rows too")), per(("new 16", "own", "four, donor's rows too")))
    out["four: new 16 over no operations"] = pair(per(("no operations", "own", "four")), per(("new 16", "own", "four")))
    N = {k: v.view(S, -1).mean(1) for k, v in note.items()}
    for w in ("right word", "right word and node"):
        out[f"{w}: new 16 more often than replay 16"] = pair(N[f"replay 16: {w}"] * -1, N[f"new 16: {w}"] * -1)
    out["surprise of the replies: new 16 less than replay 16"] = pair(N["replay 16: surprise of the replies"], N["new 16: surprise of the replies"])
    up = lambda k: out[k][1] > 0
    verdict = dict(better_use_of_replies=up("four: new 16 over replay 16, own replies") and up("four: new 16 over replay 16, more than with crossed replies") and up("four: new 16 over trained blind"),
                   replies_are_used=up("four: new 16, own over crossed") and up("four: new 16 over best blind"))
    return loss, {k: round(float(v.mean()), 4) for k, v in N.items()}, out, verdict


if __name__ == "__main__":
    contract.check()
    name, grown, practice, kw, t0 = *sys.argv[1:4], dict(x.split("=", 1) for x in sys.argv[4:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    groups, key = int(kw.get("groups", 8)), int(kw.get("key", 0))
    P, ptabs, pnets, pperm = shelves(practice)
    blind, how = selector(P["seed"], ptabs, pnets, pperm, int(kw.get("train", 12)), 1000)
    print("blind selector", how, round(time.time() - t0), "s", flush=True)
    R, tabs, nets, perm = (P, ptabs, pnets, pperm) if grown == practice else shelves(grown)
    S = int(kw.get("streams", 0)) or len(tabs["four"])
    g = invent(R["seed"], len(tabs["four"]), groups, key)
    g = {k: v[g["stream"] < S] for k, v in g.items()}
    slots, nodes = interpreted(nets, g)
    pairs = lambda c: c.view(-1, 2, 2).sort(2).values
    a, b = pairs(slots), pairs(g["slots"])
    found = ((a == b).flatten(1).all(1) | (a == b.flip(1)).flatten(1).all(1)).float().mean()
    print("donor's columns found", round(float(found), 3), round(time.time() - t0), "s", flush=True)
    lock = RD.facts("v3_banked_bnk1")["locked"] if "rule" not in kw else json.loads(kw["rule"])
    rule = BK.Rule(1., 6, lock["prior"], True, keep=lock["keep"], gain=lock["gain"], trust=lock["trust"])
    L, note = played(g, tabs, perm, slots, nodes, rule, blind)
    loss, notes, out, verdict = report(L, note, S)
    for q in (loss, notes, out):
        for k, v in q.items():
            print("  ", f"{k:80s}", v, flush=True)
    print("VERDICT", verdict, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    torch.save(dict(L=L, note=note), f"{RD.RUNS}/v3_handoff_{name}_losses.pt")
    RD.save(f"v3_handoff_{name}", dict(grown=grown, practice=practice, streams=S, groups=groups, key=key, columns_found=round(float(found), 4), blind=how, locked=lock, loss=loss, notes=notes, over=out, verdict=verdict, seconds=round(time.time() - t0), complete=True))
