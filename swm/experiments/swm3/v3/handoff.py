"""The linked handoff (R000061/F109, with F104, F107, F108): do operations learned from NEW problems let an investigator learn more from the replies it PAYS for than operations from equally long replay?
python handoff.py NAME GROWN PRACTICE [groups=8 key=0 streams=0]      GROWN: record of growing.py (its words of every stream); PRACTICE: another such record, on whose streams the blind selector is trained (other groups are drawn if it is the same)

A stream has four hidden operations; its investigator owns the words it learned: after four problems (``four``) and from there after 12 more NEW problems, the same number of REPLAYS, or new ROWS of the old problems. Word j of every one of these banks
descends from word j of ``four``: the candidates are aligned by descent. Eight words of other streams (their ``four``) stand among them, in the same places for everybody; nobody has names.
Donor: 1024 rows, a law of two operations on two pairs of columns; nobody says which columns. Recipient: beyond a border one of the operations is replaced. Its TWIN has the same donor, first rows, lots and questions, but another replacement: only replies differ.
Held the same for all scorers: columns and nodes read off the donor's rows with ``four``; the belief after the eight first rows (inside, they say nothing); six lots of four rows beyond the border. Forked: ONLY the tables that foretell and score the 24 replies.
The policy's decision (Rule.decide: the likeliest edit, round 36) is read off the RETURNED artifact and goes as a NUMBER through bank.Grafted into one deployment bank, the same for all, and is fitted afresh on the recipient's true 32 rows.
  own       scored with the true replies          crossed    scored with the twin's replies, fitted on the true rows          restored   scored with the true ones again: must be the same numbers
  joint blind     ONE decision over all actions (keep, node x table x order x sign), trained on other groups by the loss after the fresh refit, frozen; no paid label reaches it, crossing the replies cannot move it (R000063/F111)
  best blind      no replies: the ONE edit that is best for both twins together, chosen in hindsight on half of the questions and judged on the other half: no blind rule can know more than that
  after 4 .. 20   the choice from the first replies only, fitted on the same 32 true rows: does a scorer need fewer paid replies?
  best edit       the ONE edit best for this recipient, chosen in hindsight on half of the questions, judged on the other half: all the room a better reader of the replies could have (F110)
  keep, told (the word nearest to the needed operation, on the right node), no operations
Scoring is a sum over rows: an investigator whose recipient state is erased and computed again from the same 32 rows makes the same choice (checked). So nothing here can credit a carried state (F108).
Units: streams = independent histories. Differences: positive = the first is better."""
import itertools
import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

from swm2.v3gpu import bank as BK, contract, episode as E, records as RD, streams as ST, tables as TB
import evidence

pair = lambda a, b: evidence.pair(a, b, 16)                                                  # 64 streams: 16 blocks of four; 16 practice streams: each for itself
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
    f = f"{RD.RUNS}/v3_growing_{name}_words.pt"
    R = torch.load(f if os.path.exists(f) else f.replace("_words", "_losses"), weights_only=False)
    W, R = R["words"], dict(seed=R["seed"] if "seed" in R else RD.facts(f"v3_growing_{name}")["seed"])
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
    """Order and sign the own labels prefer for ``table`` on ``node`` (only for the arm that is told the word)"""
    r = torch.arange(len(node), device=node.device)
    j = belief[:, 1:-1].view(len(node), 2, -1, 4)[r, node, table].argmax(1)
    return 1 + node * 4 * T + table * 4 + j


def likeliest(bench, trace, s):
    return BK.actions(s)[:, 1]


@torch.no_grad()
def every(full, nodes, y, chunk=48):
    """Loss of every action after its own fresh refit on the rows ``full`` holds -> [B, 8T + 1, questions]; the same numbers as one episode.deploy after the other (tested)"""
    X, ya, on = full.bought()
    B, n, zero = full.B, 8 * T, torch.zeros(full.B, dtype=torch.long, device=full.dev)
    def all_(Z):
        base, far = BK.quantities(full.tables, full.slots, nodes, zero, Z, full.outside(Z)), full.outside(Z)
        V = BK.readings(full.tables, full.slots, Z)
        V = torch.stack([V, -V], 4)
        Q = base[:, None].expand(-1, n + 1, -1, -1).clone()
        for q in (0, 1):
            part = slice(1 + q * n // 2, 1 + (q + 1) * n // 2)
            Q[:, part, :, q] = torch.where(far[:, None], V[:, q].flatten(1, 3), Q[:, part, :, q])
        return Q.flatten(0, 1)
    up = lambda v: v.repeat_interleave(n + 1, 0)
    a = TB.solved(all_(X), all_(full.asked), up(ya), up(on), up(full.classes), chunk)
    return -a.clamp(min=math.log(1e-4)).gather(2, up(y)[..., None])[..., 0].view(B, n + 1, -1)


def views(tables, nodes):
    """What can be known about every action without a reply -> [B, 8T, features], in the order of the numbers of bank.named: likeness of the new reading to the old one (with sign), to the other node, to the likest and second likest table, roughness"""
    w = torch.exp(-BK.GRID.to(tables.device) ** 2 / 2)
    w = (w[:, None] * w[None] / w.sum() ** 2).sqrt()
    B, r = len(tables), torch.arange(len(tables), device=tables.device)
    t, u = (tables * w).flatten(2), (tables.transpose(2, 3) * w).flatten(2)
    reads = torch.stack([t, u], 2)                                                           # [B, T, order, ..]
    like = torch.maximum((t @ t.transpose(1, 2)).abs(), (t @ u.transpose(1, 2)).abs())
    top = like.masked_fill(torch.eye(T, dtype=torch.bool, device=tables.device), 0).topk(2, 2).values
    rough = ((tables[:, :, 1:] - tables[:, :, :-1]) * w[1:]).square().sum((2, 3)) + ((tables[..., 1:] - tables[..., :-1]) * w[:, 1:]).square().sum((2, 3))
    out = []
    for q in (0, 1):
        old, other = (reads[r, nodes[:, j] // 2, nodes[:, j] % 2] for j in (q, 1 - q))
        a, b = torch.einsum("btof,bf->bto", reads, old), torch.einsum("btof,bf->bto", reads, other)
        f = torch.stack([torch.stack([a * g, a.abs(), b.abs(), (a.abs().amax(2, keepdim=True) > .999).float().expand_as(a), (b.abs().amax(2, keepdim=True) > .999).float().expand_as(a), *(top[..., [j]].expand_as(a) for j in (0, 1)), rough.log()[..., None].expand_as(a)], 3) for g in (1, -1)], 3)
        out.append(f.flatten(1, 3))
    return torch.cat(out, 1)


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
                art, trace, s = BK.episode(rule, q, nodes=nodes[i], common=all_["four"])
                c = change[b, way] = art.change                                              # what the policy returned, nothing else
                assert bool((q.sold == 6).all()) and q._true is h["replies"]
                if way != "restored":
                    for t in range(5):
                        change[b, way, 4 * t + 4] = 1 + trace[t].belief[:, 1:-1].argmax(1)
                if way == "own":
                    mark(f"{b}: surprise of the replies", i, torch.stack([t.seen for t in trace]).mean(0))
                    w = kind(c)
                    mark(f"{b}: right word", i, (w >= 0) & (w < OWN) & (op[r, w.clamp(0, OWN - 1)] == h["new"]))
                    mark(f"{b}: right word and node", i, (w >= 0) & (w < OWN) & (op[r, w.clamp(0, OWN - 1)] == h["new"]) & same(slots[i], (c - 1) // (4 * T), h))
                    if b == "four":
                        belief = s.belief
                        change["joint blind", "own"] = blind(q.tables, nodes[i])
                        x = h["places"].argsort(1)[r, (op == h["new"][:, None]).float().argmax(1)]      # the word nearest to the needed operation
                        at = torch.stack([same(slots[i], torch.full_like(zero, q_), h) for q_ in (0, 1)], 1).float().argmax(1)
                        change["told", "own"] = oriented(belief, at, x)
                if way == "crossed" and b == "four":
                    assert torch.equal(blind(q.tables, nodes[i]), change["joint blind", "own"]), "the blind decision moved"
                if way == "restored":
                    assert torch.equal(c, change[b, "own"]), "not restored"
        change["keep", "own"] = zero
        for (b, way, few), c in [(k, c) for k, c in change.items() if len(k) == 3]:
            put((b, f"{way}, after {few}", "four"), i, lost("four", c).mean(1))
        for (b, way), c in [(k, c) for k, c in change.items() if len(k) == 2]:
            for dep in DEPLOY if way != "restored" else ("four",):
                l = lost(dep, c)
                put((b, way, dep), i, l.mean(1))
                if dep == "four":
                    put((b, way, "four, second half"), i, l[:, 1::2].mean(1))
                    put((b, way, "four, donor's rows too"), i, lost(dep, c, True).mean(1))
        a = every(full, nodes[i], h["y"])                                                    # every action, for the two hindsight arms
        assert (a[r, change["four", "own"]] - lost("four", change["four", "own"])).abs().max() < 2e-3, "not the same as episode.deploy"
        if int(i[0]) == 0:
            witness(rule, bench("four"), all_["four"], slots[i], nodes[i], full, change["four", "own"])
        if int(i[0]) % (size * 4) == 0:
            print("recipients", int(i[-1]) + 1, "of", B, round(time.time() - T0), "s", flush=True)
        both = (a[:, :, ::2].mean(2) + a[twin][:, :, ::2].mean(2)).argmin(1)
        put(("best blind", "own", "four, second half"), i, a[r, both][:, 1::2].mean(1))
        put(("best edit", "own", "four, second half"), i, a[r, a[:, :, ::2].mean(2).argmin(1)][:, 1::2].mean(1))
        put(("best edit", "own", "four, all questions"), i, a.mean(2).min(1).values)         # R000064/F112: no reader of the replies can do better than this among these actions
        mark("columns read rightly", i, (same(slots[i], zero, h) & same(slots[i], zero + 1, h, 1)) | (same(slots[i], zero + 1, h) & same(slots[i], zero, h, 1)))
        X, ya, on = full.bought()
        put(("no operations", "own", "four"), i, -TB.solved(X, full.asked, ya, on, full.classes, 64).clamp(min=math.log(1e-4)).gather(2, h["y"][..., None])[..., 0].mean(1))
    return L, note


def witness(rule, q, tables, slots, nodes, full, own):
    """Two forced decisions through the same caller: the number that is forced arrives at deployment, the answers differ, the own decision restores them exactly"""
    say = lambda c: E.deploy(BK.Grafted(BK.units(tables), slots, nodes, c), full, None, None, None)
    said, before = [], say(own)
    for h in (BK.named(T, 0, 1, 0, 0), BK.named(T, 1, 7, 1, 1)):
        q.sold.zero_()
        art = BK.episode(replace(rule, decide=lambda b, t, s: torch.full_like(own, h)), q, nodes=nodes, common=tables)[0]
        assert bool((art.change == h).all()), "the decision does not arrive"
        said.append(say(art.change))
    q.sold.zero_()
    art = BK.episode(rule, q, nodes=nodes, common=tables)[0]
    assert (said[0] - said[1]).abs().mean() > .01 and torch.equal(art.change, own) and torch.equal(say(art.change), before), "forced decisions change nothing, or are not restored"
    print("witness: forced decisions arrive, differ by", round(float((said[0] - said[1]).abs().mean()), 3), "and are restored exactly", flush=True)


def same(slots, node, h, other=0):
    """Does ``node`` of the reading stand on the columns whose operation was replaced (``other``: on those of the other operation)?"""
    r = torch.arange(len(slots), device=slots.device)
    a = torch.stack([slots[r, 2 * node], slots[r, 2 * node + 1]], 1).sort(1).values
    b = torch.stack([h["slots"][r, 2 * (h["node"] ^ other)], h["slots"][r, 2 * (h["node"] ^ other) + 1]], 1).sort(1).values
    return (a == b).all(1)


def selector(seed, tabs, nets, groups, key, size=32):
    """The joint blind decision: trained on practice groups by the mean fresh-refit loss of the actions it would take -> (tables, nodes) -> action [B]"""
    g = invent(seed, len(tabs["four"]), groups, key)
    slots, nodes = interpreted(nets, g)
    F_, L_ = [], []
    for i in torch.arange(len(nodes), device="cuda").split(size):
        h = {k: v[i] for k, v in g.items()}
        q = BK.Bank(*(h[k] for k in ("first", "first_y", "lots", "asked", "donor_X", "donor_y", "k")), slots[i], bank(tabs, h, "four"), h["replies"])
        q.sold += 6
        F_.append(views(q.tables, nodes[i])), L_.append(every(q, nodes[i], h["y"]).mean(2))
    f, l = torch.cat(F_), torch.cat(L_).float()
    m, sd = f.mean((0, 1)), f.std((0, 1)) + 1e-6
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(f.shape[2], 32), torch.nn.GELU(), torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 1)).cuda()
    keep = torch.nn.Parameter(torch.zeros(1, device="cuda"))
    said = lambda f: torch.cat([keep.expand(len(f), 1), net((f - m) / sd)[..., 0]], 1)
    hold = g["stream"] % 4 == 3                                                              # whole histories are held out
    o, best = torch.optim.AdamW([*net.parameters(), keep], lr=3e-3, weight_decay=.01), (math.inf, None)
    for step in range(2000):
        (torch.softmax(said(f[~hold]), 1) * l[~hold]).sum(1).mean().backward()
        o.step()
        o.zero_grad()
        if step % 20 == 19:
            with torch.no_grad():
                v = float(l[hold].gather(1, said(f[hold]).argmax(1)[:, None]).mean())
            if v < best[0]:
                best = v, [p.detach().clone() for p in (*net.parameters(), keep)]
    with torch.no_grad():
        for p, q in zip((*net.parameters(), keep), best[1]):
            p.copy_(q)
        how = dict(held_out_histories=round(best[0], 4), keep_there=round(float(l[hold][:, 0].mean()), 4), one_action_for_all=round(float(l[hold][:, l[~hold].mean(0).argmin()].mean()), 4), hindsight=round(float(l[hold].min(1).values.mean()), 4), recipients=len(l))
    return torch.no_grad()(lambda tables, nodes: said(views(tables, nodes)).argmax(1)), how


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
        for b in ("joint blind", "keep"):
            out[f"{dep}: new 16 over {b}"] = pair(x(b), x("new 16"))
        out[f"{dep}: told over new 16"] = pair(x("new 16"), x("told"))
    half = lambda b: per((b, "own", "four, second half"))
    out["four: new 16 over best blind"], out["four: replay 16 over best blind"] = pair(half("best blind"), half("new 16")), pair(half("best blind"), half("replay 16"))
    out["four, donor's rows too: new 16 over replay 16, own replies"] = pair(per(("replay 16", "own", "four, donor's rows too")), per(("new 16", "own", "four, donor's rows too")))
    out["four: new 16 over no operations"] = pair(per(("no operations", "own", "four")), per(("new 16", "own", "four")))
    out["four: room, best edit in hindsight over new 16"], out["four: room, best edit in hindsight over replay 16"] = pair(half("new 16"), half("best edit")), pair(half("replay 16"), half("best edit"))
    top = per(("best edit", "own", "four, all questions"))
    for b in ("new 16", "replay 16"):
        out[f"four: ceiling, best action over {b}, all questions"] = pair(per((b, "own", "four")), top)
    ok = note["columns read rightly"] > 0
    for b in ("new 16", "keep", "told", "best edit"):
        k = (b, "own", "four, all questions" if b == "best edit" else "four")
        loss[f"{b}, own, four: columns read rightly / wrongly"] = [round(float(L[k][ok].mean()), 4), round(float(L[k][~ok].mean()), 4) if bool((~ok).any()) else None]
    for few in (4, 8, 12, 16, 20):
        x = lambda b, way="own": per((b, f"{way}, after {few}", "four"))
        for a, b in (("new 16", "replay 16"), ("new 16", "four"), ("true", "new 16")):
            out[f"after {few} replies: {a} over {b}, own replies"] = pair(x(b), x(a))
        out[f"after {few} replies: new 16 over replay 16, more than with crossed replies"] = pair(x("replay 16") - x("replay 16", "crossed"), x("new 16") - x("new 16", "crossed"))
        out[f"new 16: what the replies after {few} still give"] = pair(x("new 16"), per(("new 16", "own", "four")))
    N = {k: v.view(S, -1).mean(1) for k, v in note.items()}
    for w in ("right word", "right word and node"):
        out[f"{w}: new 16 more often than replay 16"] = pair(N[f"replay 16: {w}"] * -1, N[f"new 16: {w}"] * -1)
    out["surprise of the replies: new 16 less than replay 16"] = pair(N["replay 16: surprise of the replies"], N["new 16: surprise of the replies"])
    up = lambda k: out[k][1] > 0
    verdict = dict(better_use_of_replies=up("four: new 16 over replay 16, own replies") and up("four: new 16 over replay 16, more than with crossed replies") and up("four: new 16 over joint blind"),
                   room_for_a_better_reader=out["four: ceiling, best action over new 16, all questions"][2] >= .03,
                   replies_are_used=up("four: new 16, own over crossed") and up("four: new 16 over best blind"))
    return loss, {k: round(float(v.mean()), 4) for k, v in N.items()}, out, verdict


if __name__ == "__main__":
    contract.check()
    name, grown, practice, kw, t0 = *sys.argv[1:4], dict(x.split("=", 1) for x in sys.argv[4:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    groups, key = int(kw.get("groups", 8)), int(kw.get("key", 0))
    P, ptabs, pnets, pperm = shelves(practice)
    blind, how = selector(P["seed"], ptabs, pnets, int(kw.get("train", 12)), 1000)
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
    rule = BK.Rule(1., 6, lock["prior"], True, keep=lock["keep"], gain=lock["gain"], trust=lock["trust"], decide=likeliest)
    L, note = played(g, tabs, perm, slots, nodes, rule, blind)
    loss, notes, out, verdict = report(L, note, S)
    for q in (loss, notes, out):
        for k, v in q.items():
            print("  ", f"{k:80s}", v, flush=True)
    print("VERDICT", verdict, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    torch.save(dict(L=L, note=note), f"{RD.RUNS}/v3_handoff_{name}_losses.pt")
    RD.save(f"v3_handoff_{name}", dict(grown=grown, practice=practice, streams=S, groups=groups, key=key, columns_found=round(float(found), 4), blind=how, locked=lock, loss=loss, notes=notes, over=out, verdict=verdict, seconds=round(time.time() - t0), complete=True))
