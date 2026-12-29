"""Which operation of a nameless bank is needed? The live path of R000051/F98 (episode.research_episode on v3gpu/bank.py, episode.deploy of its artifact). Ordinary inference by listing, no learned part.
python banked.py NAME practice [groups=96 seed=61 lock=48]      locks the rule on groups of seed + 1000, then judges fresh groups with operations of my own
python banked.py NAME packet PRACTICE dir=.. [file=BANK_V6]      the CPU worker's packet V6 with the rule locked in PRACTICE, for every bank in it; its key and judge are not here
Told arms are ceilings: "matched" (which word stands for which operation, order and sign are told), "true" (the operations themselves).
Matched purchases: six lots of the telling name for every arm. Priced: loss + .01 a lot; "cheap rule": six lots where somebody asks outside, else none."""
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import bank as BK, contract, episode as E, records as RD, solve as SO
from evidence import pair

KINDS = ("holds", "operation replaced", "other law", "no value")
F, D, T, PRICE, SIZE = 8, 10, 12, 0.01, 32
grid = np.linspace(-4, 4, 65)
OPS = (lambda a, b: np.arctan2(a, b), lambda a, b: np.sin(2 * a + .7 * b), lambda a, b: a * np.exp(-b ** 2 / 2), lambda a, b: np.maximum(a, 2 * b),
       lambda a, b: np.sqrt(a ** 2 + b ** 2), lambda a, b: np.minimum(np.abs(a), np.abs(b)), lambda a, b: a * b, lambda a, b: np.cos(a - b))


def smooth(r):
    """A random smooth table"""
    a, b = np.meshgrid(grid, grid, indexing="ij")
    W, p, o = r.normal(0, .9, (10, 2)), r.uniform(0, 6.3, 10), r.normal(0, 1, 10)
    return np.sin(a[..., None] * W[:, 0] + b[..., None] * W[:, 1] + p) @ o


def shelf(r, use, exact):
    """T nameless tables: two unlike words for each of ``use`` (operation, plus something smooth of its own; either sign, either order), the rest never needed -> tables, operation (-1: none), order, sign"""
    a, b = np.meshgrid(grid, grid, indexing="ij")
    u = lambda t: BK.units(torch.tensor(t)[None])[0].numpy()
    out = []
    for o in use:
        for _ in (0, 1):
            c, turn, sign = 1.0 if exact else r.uniform(.75, .99), int(r.integers(2)), int(r.integers(2))
            t = c * u(OPS[o](a, b)) + math.sqrt(1 - c * c) * u(smooth(r))
            out.append(((t.T if turn else t) * (1 - 2 * sign), o, turn, sign))
    while len(out) < T:
        out.append((u(smooth(r)), -1, 0, 0))
    i = r.permutation(T)
    return np.stack([out[j][0] for j in i]).astype(np.float32), *(np.array([out[j][q] for j in i]) for q in (1, 2, 3))


def invent(seed, groups, exact=False):
    G, key = [], 0
    a, b = np.meshgrid(grid, grid, indexing="ij")
    while len(G) < 4 * groups:
        r = np.random.default_rng([seed, key])
        key += 1
        d, k = int(r.integers(6, D + 1)), int(r.integers(2, 5))
        X = r.normal(0, 1, (4096, D)).astype(np.float32)
        X[:, d:] = 0
        use, node, slots = r.choice(len(OPS), 4, replace=False), int(r.integers(2)), r.permutation(d)[:4]
        ops = [int(use[0]), int(use[1])]
        new = int(r.choice([o for o in use if o != ops[node]]))
        tr = BK.units(torch.tensor(np.stack([OPS[o](a, b) for o in (*ops, new)]))).numpy().astype(np.float32)      # 0, 1: the donor's; 2: the new one
        c, side = int(r.choice([q for q in range(d) if q not in slots])), int(r.choice([-1, 1]))
        outside = side * X[:, c] > 0
        q = [BK.quantities(torch.tensor(tr)[None], torch.tensor(slots)[None], torch.tensor([[0, 2]]), torch.tensor([h]), torch.tensor(X)[None], torch.ones(1, len(X), dtype=torch.bool))[0].numpy() for h in (0, BK.named(3, node, 2, 0, 0))]

        def law():
            W, o, p = r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)
            s = [np.sin(v @ W.T + p) @ o for v in q]
            cuts = np.quantile(s[0], np.arange(1, k) / k)
            return [np.searchsorted(cuts, v) for v in s]
        (f, g_), (h, _) = law(), law()
        inn, out = np.nonzero(~outside[1024:])[0] + 1024, np.nonzero(outside[1024:])[0] + 1024
        if (f[out] != g_[out]).mean() < .15 or np.bincount(f[:1024], minlength=k).min() < 1024 / k / 3 or len(np.unique(f[inn[:F]])) < 2:
            continue
        laws = {"holds": f, "operation replaced": np.where(outside, g_, f), "other law": np.where(outside, h, f)}
        laws["no value"] = laws["operation replaced"]
        flip = int(r.integers(2))
        lots = np.stack([inn[F:F + 24], out[:24]][::-1 if flip else 1])
        mixed, only = np.concatenate([inn[200:328], out[200:328]]), inn[200:456]
        tab, what, turn, sign = shelf(r, use, exact)
        word = lambda o: int(np.flatnonzero(what == o)[0])
        w = [word(o) for o in (*ops, new)]
        nodes = [w[i] * 2 + turn[w[i]] for i in (0, 1)]
        moved = BK.named(T, node, w[2], turn[w[2]], (sign[w[2]] + sign[w[node]]) % 2)
        for j, kind in enumerate(KINDS):
            ask, y, on = only if kind == "no value" else mixed, laws[kind], kind in ("operation replaced", "no value")
            G.append(dict(first=X[inn[:F]], first_y=f[inn[:F]], lots=X[lots], asked=X[ask], donor_X=X[:1024], donor_y=f[:1024], k=k, slots=slots, tables=tab, replies=y[lots], y=y[ask], kind=j, true=tr, what=what,
                          told_nodes=nodes, told_change=moved if on else 0, true_nodes=[0, 2], true_change=BK.named(3, node, 2, 0, 0) if on else 0, ops=ops, node=node, new=new if on else -1))
    R = np.stack([g["replies"] for g in G])
    hears = np.array([1, 2, 0, 0])
    cross = R[np.arange(len(G)) // 4 * 4 + hears[[g["kind"] for g in G]]]
    t = lambda q: torch.as_tensor(np.stack([g[q] for g in G]), device="cuda")
    keys = ("first", "first_y", "lots", "asked", "donor_X", "donor_y", "k", "slots", "tables", "true", "what", "told_nodes", "told_change", "true_nodes", "true_change", "node", "ops", "new")
    return {q: t(q) for q in keys}, R, cross, t("y"), t("kind")


def bench(g, R, i, heard=None, tables="tables"):
    t = lambda x: torch.as_tensor(x, device="cuda")
    return BK.Bank(*(g[k][i] for k in ("first", "first_y", "lots", "asked", "donor_X", "donor_y", "k", "slots", tables)), t(R[i.cpu().numpy()]), None if heard is None else t(heard[i.cpu().numpy()]))


def go(b, rule, nodes=None):
    """The way everybody goes; ``nodes``: the donor's nodes if they were read before (the same rows give the same nodes)"""
    if nodes is None:
        return E.research_episode(None, b, None, None, None, policy=rule)
    return BK.episode(rule, b, nodes=nodes)


def groups_of(R):
    return [torch.arange(a, min(a + SIZE, len(R)), device="cuda") for a in range(0, len(R), SIZE)]


@torch.no_grad()
def lock(g, R, y):
    """prior and trust on six lots, by the choice; then the threshold of buying, by the priced loss"""
    tried, nodes, best = {}, [], None
    for keep, prior, trust in ((.4, .2, 1.), (.4, .2, .6), (.4, .2, .35), (.4, .05, 1.), (.4, .05, .6), (.2, .1, 1.), (.2, .1, .6)):
        L = []
        for j, i in enumerate(groups_of(R)):
            b = bench(g, R, i)
            art, _, s = go(b, BK.Rule(1., 6, prior, True, keep=keep, trust=trust), nodes[j] if len(nodes) > j else None)
            if len(nodes) <= j:
                nodes.append(s.nodes)
            L.append(E.deploy(art, b, None, None, y[i], donor=True).mean(1))
        v = tried[f"keep {keep}, another law {prior}, trust {trust}"] = round(float(torch.cat(L).mean()), 4)
        if best is None or v < best[0]:
            best = v, dict(keep=keep, prior=prior, trust=trust)
    out = None
    for gain in (.005, .01, .02, .04, .08, .16):
        L = []
        for j, i in enumerate(groups_of(R)):
            b = bench(g, R, i)
            art, _, _ = go(b, BK.Rule(1., 6, gain=gain, **best[1]), nodes[j])
            L.append(E.deploy(art, b, None, None, y[i], donor=True).mean(1) + PRICE * b.sold)
        v = tried[f"gain {gain}"] = round(float(torch.cat(L).mean()), 4)
        if out is None or v < out[0]:
            out = v, best[1] | dict(gain=gain)
    return out, tried


@torch.no_grad()
def judged(g, R, C, y, kind, rule):
    A, picks = {}, []
    for i in groups_of(R):
        b, Y = bench(g, R, i), y[i]
        far = b.outside(b.asked).float()

        def put(n, logp, lots):
            l = -logp.clamp(min=math.log(1e-4)).gather(2, Y[..., None])[..., 0]
            m = lambda w: torch.where(w.sum(1) > 0, (l * w).sum(1) / w.sum(1).clamp(min=1), torch.nan)
            A.setdefault(n, []).append(torch.stack([l.mean(1), m(1 - far), m(far), lots.float()], 1).cpu())
        art, tr, s = go(b, BK.Rule(1., 6, **rule))
        c, m, _ = BK.answers(art, b, s, True)
        put("live", c, b.sold.clone()), put("live, mixture", m, b.sold.clone())
        N = s.nodes
        fixed = lambda most, cheap=False: BK.Rule(1., most, rule["prior"], not cheap, cheap, rule["keep"], rule["gain"], rule["trust"])
        cb = bench(g, R, i)
        ca, _, cs = go(cb, fixed(6, True), N)
        c, m, _ = BK.answers(ca, cb, cs, True)
        put("cheap rule", c, cb.sold.clone()), put("cheap rule, mixture", m, cb.sold.clone())
        for lots in (0, 1, 2, 4):
            q = bench(g, R, i)
            a, _, z = go(q, fixed(lots), N)
            c, m, _ = BK.answers(a, q, z, True)
            put(f"choice, {lots} lots", c, q.sold.clone()), put(f"mixture, {lots} lots", m, q.sold.clone())
        b = bench(g, R, i)
        art, tr, s = go(b, fixed(6), N)
        n, zero = b.sold.clone(), torch.zeros_like(art.change)
        x = bench(g, R, i, C)
        xa, _, xs = go(x, fixed(6), N)
        r = torch.Generator().manual_seed(int(i[0]))
        some = [torch.randint(1, 8 * T + 1, (len(i),), generator=r).cuda() for _ in range(12)]
        for way, donor in (("", True), (", fresh", False)):
            c, m, held = BK.answers(art, b, s, donor)
            put("choice" + way, c, n), put("mixture" + way, m, n)
            assert (E.deploy(art, b, None, None, None, donor=donor) - c).abs().max() < 1e-3
            put("donor's nodes" + way, E.deploy(art.swapped(zero), b, None, None, None, donor=donor), n)
            put("restored" + way, E.deploy(art.swapped(zero).swapped(art.change), b, None, None, None, donor=donor), n)
            c, m, _ = BK.answers(xa, x, xs, donor)
            put("crossed" + way, c, n), put("crossed, mixture" + way, m, n)
            put("blind" + way, torch.logsumexp(torch.stack([E.deploy(art.swapped(h), b, None, None, None, donor=donor) for h in some]), 0) - math.log(len(some)), n)
            put("matched" + way, E.deploy(BK.Grafted(b.tables, b.slots, g["told_nodes"][i], g["told_change"][i]), b, None, None, None, donor=donor), n)
            tb = bench(g, R, i, tables="true")
            tb.sold = n.clone()
            put("true" + way, E.deploy(BK.Grafted(tb.tables, tb.slots, g["true_nodes"][i], g["true_change"][i]), tb, None, None, None, donor=donor), n)
        X, ya, on = b.bought()
        put("no operations", BK.TB.solved(X, b.asked, ya, on, b.classes, 64), n)
        put("no operations, donor's rows inside", torch.where(b.outside(b.asked)[..., None], BK.TB.solved(X, b.asked, ya, on, b.classes, 64), BK.TB.solved(b.donor_X, b.asked, b.donor_y, torch.ones_like(b.donor_y, dtype=torch.bool), b.classes)), n)
        ch, none = art.change, art.change > 8 * T
        cc = (ch - 1).clamp(0, 8 * T - 1)
        W, nd, r_ = g["what"][i], cc // (4 * T), torch.arange(len(i), device="cuda")
        right = (ch > 0) & ~none & (nd == g["node"][i]) & (W[r_, cc % (4 * T) // 4] == g["new"][i])
        found = torch.stack([W[r_, N[:, q] // 2] == g["ops"][i][:, q] for q in (0, 1)], 1)
        picks.append(torch.stack([kind[i], ch == 0, right, none, found[:, 0], found[:, 1], held > .99], 1).cpu())
    return {k: torch.cat(v) for k, v in A.items()}, torch.cat(picks)


def report(A, picks, kind):
    out = {}
    over = lambda x, y_, m, c, price=0.: pair((A[y_][:, c] + price * A[y_][:, 3])[m], (A[x][:, c] + price * A[x][:, 3])[m])
    for j, k in enumerate(KINDS):
        m = kind == j
        c = 0 if k == "no value" else 2
        o = out[k] = dict(loss={a: [round(float(torch.nanmean(v[m][:, q])), 4) if bool((v[m][:, q] == v[m][:, q]).any()) else None for q in (1, 2, 3)] for a, v in A.items()}, side="all inside" if c == 0 else "outside")
        P = picks[m].float().mean(0)
        o["picked"] = dict(zip(("the donor's nodes stay", "the right operation on the right node", "another law", "first node of the donor found", "second node found", "six fits hold 99% of the belief"), [round(float(x), 3) for x in P[1:]]))
        o["over"] = {f"{a} over {b}": over(a, b, m, c) for a, b in (("matched", "donor's nodes"), ("matched", "no operations"), ("choice", "donor's nodes"), ("choice", "no operations"), ("choice", "crossed"), ("choice", "blind"), ("matched", "choice"), ("true", "matched"), ("mixture", "choice"),
                                                                   ("choice", "restored"), ("choice, fresh", "donor's nodes, fresh"), ("choice, fresh", "crossed, fresh"), ("matched, fresh", "donor's nodes, fresh"), ("choice", "choice, fresh"), ("live", "cheap rule"))}
        o["priced"] = {f"{a} over {b}": over(a, b, m, 0, PRICE) for a, b in (("live", "cheap rule"), ("live, mixture", "cheap rule, mixture"), ("live", "choice"))}
        print(k, json.dumps(o["picked"]), flush=True)
        for a, v in o["loss"].items():
            print("   ", f"{a:38s}", v, flush=True)
        for a, v in (o["over"] | {"PRICED " + x: v for x, v in o["priced"].items()}).items():
            print("      ", f"{a:52s}", v, flush=True)
    grp = lambda a, p: (A[a][:, 0] + p * A[a][:, 3]).view(-1, 4).mean(1)
    out["all kinds, by group"] = {f"{a} over {b}{' priced' if p else ''}": pair(grp(b, p), grp(a, p)) for a, b, p in (("live", "cheap rule", PRICE), ("live", "cheap rule", 0), ("live, mixture", "cheap rule, mixture", PRICE), ("mixture", "choice", 0), ("live", "choice, 0 lots", PRICE), ("cheap rule", "choice, 0 lots", PRICE))}
    for a, v in out["all kinds, by group"].items():
        print("ALL", a, v, flush=True)
    return out


def opened(folder, stem):
    p, h = (dict(np.load(f"{folder}/{stem}_{f}.npz", allow_pickle=False)) for f in ("public", "replies"))
    n, m = p["asked"].shape[:2]                                                              # groups, recipients a group
    i = np.repeat(np.arange(n), m)
    X = np.stack([np.pad(np.random.default_rng(int(s)).normal(0, 1, (4096, int(d))).astype(np.float32), ((0, 0), (0, D - int(d)))) for s, d in zip(p["seed"], p["d"])])
    t = lambda x: torch.as_tensor(x, device="cuda")
    e = lambda x: t(np.asarray(x).astype(np.int64)[i])
    g = dict(first=t(np.stack([X[j][p["first"][j]] for j in range(n)])[i]), first_y=e(p["first_y"]), lots=t(np.stack([X[j][p["lots"][j]] for j in range(n)])[i]), asked=t(np.stack([X[j][p["asked"][j, q]] for j in range(n) for q in range(m)])),
             donor_X=t(X[:, :1024][i]), donor_y=e(p["donor_y"]), k=e(p["k"]), slots=e(p["slots"]))
    whole = p["pool"][p["place"]].swapaxes(1, 2) if "pool" in p else p["bank"]               # V6 stores every table once
    banks = whole[:, None] if whole.ndim == 4 else whole                                     # [groups, banks, tables, 65, 65]
    twin = h["twin"].astype(int) if "twin" in h else np.full((n, m), -1)                     # by position in the group; -1: none
    twin = np.where(twin < 0, -1, twin + np.arange(n)[:, None] * m).reshape(-1)
    return g, [t(banks[:, b].astype(np.float32)[i]) for b in range(banks.shape[1])], *(h[q].astype(np.int64).reshape(-1, 2, 24) for q in ("replies", "crossed")), torch.as_tensor(twin, device="cuda"), m


@torch.no_grad()
def answered(g, R, C, rule, twin, blind, size, held=None):
    """All arms without a true answer -> {arm: log probabilities}, {arm: lots}, notes, (donor's nodes, chosen changes of six lots, those with the twin's table). ``held``: these three from another bank, whose tables stand in the same places"""
    from twins import oriented
    A, N, note, kept = {}, {}, [], []
    T_ = g["tables"].shape[1]
    fixed = lambda most, cheap=False: BK.Rule(1., most, rule["prior"], not cheap, cheap, rule["keep"], rule["gain"], rule["trust"])
    for i in torch.arange(len(R), device="cuda").split(size):
        put = lambda n, v, l: (A.setdefault(n, []).append(v.half().cpu()), N.setdefault(n, []).append(l.cpu()))
        b = bench(g, R, i)
        art, tr, s = go(b, BK.Rule(1., 6, **rule))
        nodes = s.nodes
        c, m, _ = BK.answers(art, b, s, True)
        put("live", c, b.sold.clone()), put("live, mixture", m, b.sold.clone())
        q = bench(g, R, i)
        a, _, z = go(q, fixed(6, True), nodes)
        c, m, _ = BK.answers(a, q, z, True)
        put("cheap rule", c, q.sold.clone()), put("cheap rule, mixture", m, q.sold.clone())
        b, x = bench(g, R, i), bench(g, R, i, C)
        (art, tr6, s), (xa, _, xs) = go(b, fixed(6), nodes), go(x, fixed(6), nodes)
        n, zero, r = b.sold.clone(), torch.zeros_like(art.change), torch.arange(len(i), device="cuda")
        seed = torch.Generator().manual_seed(int(i[0]))
        some = [torch.randint(1, 8 * T_ + 1, (len(i),), generator=seed).cuda() for _ in range(12)]
        at = torch.where(twin[i] >= 0, twin[i] - i[0], r)                                    # a group is never split between two parts
        edit, k = (art.change > 0) & (art.change <= 8 * T_), (art.change - 1).clamp(0, 8 * T_ - 1)
        node = k // (4 * T_)
        put_in = lambda t, on: torch.where(edit & on, oriented(s.belief, node, t), art.change)
        his = put_in(s.belief[:, 1:8 * T_ + 1].view(-1, 2, T_, 4).amax(3)[at][r, node].argmax(1), twin[i] >= 0)
        said = put_in(blind(b.tables, nodes)[r, node].argmax(1), torch.ones_like(edit))
        for way, donor in (("all rows: ", True), ("fresh: ", False)):
            go_ = lambda h, art=art: E.deploy(art.swapped(h), b, None, None, None, donor=donor)
            c, m, _ = BK.answers(art, b, s, donor)
            put(way + "choice", c, n), put(way + "mixture", m, n)
            c, m, _ = BK.answers(xa, x, xs, donor)
            put(way + "crossed choice", c, n), put(way + "crossed mixture", m, n)
            put(way + "donor's nodes", go_(zero), n)
            put(way + "swapped identity", go_(his), n)
            put(way + "always the likeliest edit", go_(BK.actions(s)[:, 1]), n)              # round 36, added before the packet was played
            put(way + "own table put back", E.deploy(art.swapped(his).swapped(art.change), b, None, None, None, donor=donor), n)
            put(way + "trained blind selector", go_(said), n)
            put(way + "average replacement", torch.logsumexp(torch.stack([go_(h) for h in some]), 0) - math.log(len(some)), n)
            if held is not None:
                H = BK.Grafted(b.tables, b.slots, held[0][i], held[1][i])
                put(way + "held choice", E.deploy(H, b, None, None, None, donor=donor), n), put(way + "held, swapped identity", E.deploy(H.swapped(held[2][i]), b, None, None, None, donor=donor), n)
                put(way + "held, donor's nodes", E.deploy(H.swapped(zero), b, None, None, None, donor=donor), n)
        X, ya, on = b.bought()
        put("no operations", BK.TB.solved(X, b.asked, ya, on, b.classes, 64), n)
        f = lambda v: [[None if x != x else round(float(x), 3) for x in t.tolist()] for t in v]
        note.append(dict(nodes=nodes.tolist(), change=art.change.tolist(), swapped=his.tolist(), crossed=xa.change.tolist(), expected=f([t.expected for t in tr6]), seen=f([t.seen for t in tr6]), live_lots=N["live"][-1].tolist()))
        kept.append((nodes, art.change, his))
    return {k: torch.cat(v) for k, v in A.items()}, {k: torch.cat(v) for k, v in N.items()}, note, [torch.cat(v) for v in zip(*kept)]


def packet(name, practice, folder, stem, train):
    import twins as TW
    t0, rule = time.time(), RD.facts(f"v3_banked_{practice}")["locked"]
    q, qR, _ = TW.invent(2071, train)
    blind, how = TW.selector(q, torch.cat([BK.donors(bench(q, qR, i)) for i in groups_of(qR)]))
    print("blind selector", how, round(time.time() - t0), "s", flush=True)
    g, banks, R, C, twin, m = opened(folder, stem)
    logp, lots, arms, notes, gone, held = [], [], [], [], torch.arange(SO.C)[None, None] >= g["k"].cpu()[:, None, None], None
    for j, T_ in enumerate(banks):
        A, N, note, kept = answered(g | dict(tables=T_), R, C, rule, twin, blind, 30 // m * m, held)
        held = held or kept
        notes.append(note)
        for a in A:
            arms.append(f"gpu, bank {j}: {a}"), lots.append(N[a].view(-1, m).numpy().astype(np.int8))
            logp.append(torch.log_softmax(A[a].float().masked_fill(gone, -torch.inf), 2).view(-1, m, A[a].shape[1], SO.C).numpy().astype(np.float16))
        print("bank", j, len(A), "arms", round(time.time() - t0), "s", flush=True)
    f = f"{RD.RUNS}/answers_{name}.npz"
    np.savez_compressed(f, logp=np.stack(logp), lots=np.stack(lots), arms=np.array(arms))
    h = hashlib.sha256(open(f, "rb").read()).hexdigest()
    print("answers", h, "arms", len(arms), flush=True)
    RD.save(f"v3_banked_{name}", dict(practice=practice, locked=rule, selector=how, arms=arms, sha256=h, notes=notes, seconds=round(time.time() - t0), complete=True))


if __name__ == "__main__":
    contract.check()
    name, what, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:] if "=" in x), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    if what == "packet":
        packet(name, sys.argv[3], kw["dir"], kw.get("file", "BANK_V6"), int(kw.get("train", 384)))
        raise SystemExit
    seed, n, m = int(kw.get("seed", 61)), int(kw.get("groups", 96)), int(kw.get("lock", 48))
    g, R, C, y, kind = invent(seed + 1000, m)
    best, tried = lock(g, R, y)
    print("locked", best, tried, round(time.time() - t0), "s", flush=True)
    g, R, C, y, kind = invent(seed, n)
    A, picks = judged(g, R, C, y, kind, best[1])
    out = report(A, picks, kind.cpu())
    RD.save(f"v3_banked_{name}", dict(groups=n, seed=seed, locked=best[1], lock=dict(groups=m, seed=seed + 1000, tried=tried), kinds=KINDS, results=out, seconds=round(time.time() - t0), complete=True))
    print("done", round(time.time() - t0), "s", flush=True)
