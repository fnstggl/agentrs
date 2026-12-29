"""Round 43, linked: an operation nobody has is inferred from paid replies, written down as a table (or a bundle of them), and refitted afresh (swm2.v3gpu.forge through episode.research_episode and episode.deploy).
python forged.py NAME NET RIVALS seed=.. [donors=256 tune=64]
Two recipients per donor share everything (donor, rows, questions, node) but the missing operation. 8 first rows inside the border (they say nothing about it), labels to buy out of 256 open rows beyond it, 256 questions beyond it.
The table is frozen twice: after 8 bought labels (16 in all, F114) and after 24 (32 in all).
  own ways to buy   the investigator (lots 4, 4, 8, 8); the ordinary whole (list and process as locked in RIVALS) one label at a time or in the same lots; each also on the other's rows
  controls of asking (investigator's reading)   chance rows; "unsure": rows its hypotheses disagree about; "blind": all rows chosen before the first reply; "asked after crossed": rows chosen after the twin's replies, read with the own ones
  controls of reading   crossed: hears the twin's labels (own rows, or the very same rows as with its own replies), is fitted on its true ones; restored: must be the same to the last digit; restart: the same rows in one lot from the empty state
  without    keep the old operation, no operation there (zero), another law (own rows alone), and the true one (ceiling)
  fits       on 512 of the donor's 1024 rows (all 1024 made the belief) and the recipient's labelled ones: its OWN first 8 + bought, or 8 + 24 COMMON chance rows for everybody (their labels are given by the host after the table is written down)
How a belief is written down (one table: mean, mean with unit spread, likeliest function; or a bundle: 16 functions drawn by it, each in a graph of its own, forecasts averaged) and whether the donor's rows go into the fit is locked on practice donors (seed + 1), for every arm by itself. Donors are the units, 16 blocks."""
import math
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import bank as BK, contract, episode as E, forge as FO, inventor as I, records as RD
import absent as A
import evidence
import ordinary as O

pair = lambda a, b: evidence.pair(a, b, 16)


@torch.no_grad()
def world(N, kind, seed, M=256, Q=256, rows=1024, extra=24):
    """N donors -> shops for 2 N recipients (i and i ^ 1 are twins), and the host's sheet"""
    g, c = torch.Generator("cuda").manual_seed(seed), torch.Generator().manual_seed(seed)
    n = lambda *s: torch.randn(*s, device="cuda", generator=g)
    P, L = 4 * N, 8 + M + Q + extra
    X, R = n(P, rows + L, 4), dict(W=n(P, 12, 2) * 1.2, p=torch.rand(P, 12, device="cuda", generator=g) * 6.3, o=n(P, 12), k=torch.randint(2, I.C + 1, (P,), device="cuda", generator=g))
    old = [I.Waves(P, g), I.Waves(P, g)]
    q = torch.stack([old[s](X[..., 2 * s:2 * s + 2]) for s in (0, 1)], 2)
    s = (torch.sin(q[:, :rows] @ R["W"].transpose(1, 2) + R["p"][:, None]) @ R["o"][..., None])[..., 0].sort(1).values
    j = torch.arange(1, I.C, device="cuda")[None]
    R["cuts"] = torch.where(j < R["k"][:, None], s.gather(1, (j * rows / R["k"][:, None]).long().clamp(max=rows - 1)), torch.inf)
    miss, r = torch.randint(2, (P,), device="cuda", generator=g), torch.arange(P, device="cuda")
    at = X.view(P, -1, 2, 2)[r, :, miss]                                                     # the two columns of the missing operation
    y, new, tab, G = [I.truth(R, q)], [], [], FO.grid()
    names = torch.stack([torch.randperm(len(A.ST.KNOWN), generator=c)[:2] for _ in range(P)]).tolist()
    for t in (0, 1):
        f = I.Waves(P, g) if kind == "waves" else None
        v = f(at) if f else torch.stack([A.named(names[i][t], at[i]) for i in range(P)])
        tab.append((f(G.expand(P, -1, -1)) if f else torch.stack([A.named(names[i][t], G[0]) for i in range(P)])).view(P, 65, 65))
        z = q.clone()
        z[r, :, miss] = v
        y.append(I.truth(R, z))
    far = slice(rows + 8, None)
    d = lambda a, b: (y[a][:, far] != y[b][:, far]).float().mean(1)
    ok = ((d(0, 1) > .15) & (d(0, 2) > .15) & (d(1, 2) > .15)).nonzero()[:N, 0]
    assert len(ok) == N, "too few donors"
    turn = torch.stack([torch.randperm(4, generator=c) for _ in range(P)]).cuda()            # columns stand in any order; slots say where
    Xp = torch.zeros(P, rows + L, 5, device="cuda").scatter(2, turn[:, None].expand(-1, rows + L, -1), X)
    Xp[..., 4] = n(P, rows + L).abs() * torch.where(torch.arange(rows + L, device="cuda") < rows + 8, -1., 1.)
    tables = torch.stack([f(G.expand(P, -1, -1)).view(P, 65, 65) for f in old], 1)
    two = ok.repeat_interleave(2)
    pick = torch.stack([y[1][ok], y[2][ok]], 1).flatten(0, 1)                                # [2 N, rows + L]
    a, b = rows + 8, rows + 8 + M
    T = torch.stack([tab[0][ok], tab[1][ok]], 1).flatten(0, 1)
    return SimpleNamespace(first=Xp[two, rows:a], first_y=y[0][two, rows:a], open_=Xp[two, a:b], asked=Xp[two, b:b + Q], donor_X=Xp[two, :rows], donor_y=y[0][two, :rows], k=R["k"][two], slots=turn[two], tables=tables[two], missing=miss[two],
                           labels=pick[:, a:b]), SimpleNamespace(y=pick[:, b:b + Q], common=(Xp[two, b + Q:], pick[:, b + Q:]), true=T)


def shop(W, i, heard=None):
    w = {k: v[i] for k, v in vars(W).items()}
    return FO.Shop(**w, heard=None if heard is None else heard[i])


class Brain:
    """The ordinary whole as locked by invent.py equal: how it buys and what it believes"""

    def __init__(self, locked, N=65536):
        self.lib, self.N, self.l = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), N, locked
        self.w = None
        self.grid = None

    def buys(self, D, free, j, y, lot, g, given):
        (way, trust), B = self.l["buys"], len(D.k)
        if j.shape[1] == 0:
            self.w, self.n = torch.zeros(B, self.N, device="cuda"), 0
        if j.shape[1] > self.n:
            r = torch.arange(B, device="cuda")[:, None]
            jj, yy = j[:, self.n:], y[:, self.n:]
            self.w = self.w + trust * O.proof(self.lib, self.N, SimpleNamespace(x=D.x[r, jj], curves=D.curves[r, jj], y=yy, k=D.k)).sum(2)
            self.n = j.shape[1]
        v, h = self.w.topk(512, 1) if way == "likeliest" else O.drawn(self.w, 512, g)[::-1]
        P = I.decode(self.lib.own(D.x, h), D.curves, D.k)
        got = I.worth(P, v, I.decode(self.lib.own(D.z, h), D.asked, D.k), free, lot, g) if given is None else given
        r = torch.arange(B, device="cuda")[:, None, None]
        return got, torch.logsumexp(P[r, torch.arange(512, device="cuda")[None, :, None], got[:, None]] + torch.log_softmax(v, 1)[..., None, None], 1)

    def believes(self, D, j, y):
        B, m, r = len(D.k), j.shape[1], torch.arange(len(D.k), device="cuda")[:, None]
        b = SimpleNamespace(x=D.x[r, j], curves=D.curves[r, j], y=y, k=D.k)
        if self.grid is None:
            self.grid = torch.cat([self.lib.every(FO.grid(), i)[0].half() for i in torch.arange(self.N, device="cuda").split(2048)])      # [N, 65 * 65]
        _, trust, way = self.l["listed"][str(m)]
        w = O.proof(self.lib, self.N, b).sum(2) * trust
        v, h = w.topk(self.N if way == "whole" else 512, 1)
        p, mean = torch.softmax(v, 1), torch.zeros(B, 65 * 65, device="cuda")
        for i in torch.arange(v.shape[1], device="cuda").split(512):
            mean += torch.einsum("bn,bng->bg", p[:, i], self.grid[h[:, i]].float()) if way != "whole" else 0
        if way == "whole":
            q = torch.softmax(w, 1)
            for i in torch.arange(self.N, device="cuda").split(8192):
                mean += q[:, i] @ self.grid[i].float()
        s, g = self.l["share"][str(m)], torch.Generator("cuda").manual_seed(m)
        some = self.grid[torch.multinomial(torch.softmax(w, 1), FO.DRAWN, replacement=True, generator=g) if way == "whole" else h[r, torch.multinomial(p, FO.DRAWN, replacement=True, generator=g)]].float()
        if s > 0:
            middle, drawn = smooth(b, self.l["width"], self.l["trust"], FO.grid())
            n = round(s * FO.DRAWN)
            mean, some = (1 - s) * mean + s * middle, torch.cat([some[:, n:], drawn[:, :n]], 1)
        return mean, self.grid[h[:, 0]].float(), some


@torch.no_grad()
def smooth(b, width, trust, ask, chains=24, steps=300, burn=150, inner=8, seed=0):
    """Mean of the process at the points ``ask`` [1, G, 2] given the labelled rows, and one function of every chain (sampler as in ordinary.process)"""
    B, M, g = *b.y.shape, torch.Generator("cuda").manual_seed(seed)
    k = lambda a, c: torch.exp(-torch.cdist(a, c).square() / (2 * width ** 2)).double()
    R = torch.linalg.cholesky(k(b.x, b.x) + 1e-3 * torch.eye(M, device="cuda"))
    W, R = torch.cholesky_solve(k(b.x, ask.expand(B, -1, -1)), R).float(), R.float()
    draw = lambda: torch.randn(B, chains, M, device="cuda", generator=g) @ R.transpose(1, 2)
    like, rand = lambda f: trust * O.true(I.decode(f, b.curves, b.k), b.y).sum(2), lambda: torch.rand(B, chains, device="cuda", generator=g)
    f, tot, n = draw(), 0, 0
    now = like(f)
    for t in range(steps):
        nu, bar, a = draw(), now + torch.log(rand()), rand() * 2 * math.pi
        lo, hi, todo, new, val = a - 2 * math.pi, a, torch.ones_like(a, dtype=torch.bool), f, now
        for _ in range(inner):
            c = f * torch.cos(a)[..., None] + nu * torch.sin(a)[..., None]
            v = like(c)
            ok = todo & (v > bar)
            new, val, todo = torch.where(ok[..., None], c, new), torch.where(ok, v, val), todo & ~ok
            lo, hi = torch.where(a < 0, a, lo), torch.where(a < 0, hi, a)
            a = lo + (hi - lo) * rand()
        f, now = new, val
        if t >= burn and t % 10 == 9:
            tot, n = tot + f.mean(1), n + 1
    return ((tot / n)[:, None] @ W)[:, 0], (f @ W).clamp(-4, 4)


STAGES = (8, 24)


@torch.no_grad()
def play(W, H, net, brain, depth, size=32):
    """-> {(arm, way, donor's rows in the fit, fitted rows, labels bought): [B] loss}, notes"""
    L, note, B, lots = {}, {}, len(W.k), FO.Budget().lots
    twin = W.labels[torch.arange(B, device="cuda") ^ 1]
    for i in torch.arange(B, device="cuda").split(size):
        y, com, view = H.y[i], (H.common[0][i], H.common[1][i]), None

        def judged(word, way, q, art, n):
            for fit, s in (("own", q.fitted(q.open[R, q.rows[:, :n]], q._true[R, q.rows[:, :n]], 512)), ("common", q.fitted(*com, 512))):
                for d in (True, False):
                    L.setdefault((word, way, d, fit, n), []).append(E.deploy(art, s, None, None, y, donor=d).mean(1))

        def run(word, policy, heard=None, lots_=lots, stages=STAGES, keep=True):
            nonlocal view
            q, frozen = shop(W, i, heard), {}
            q._view = view
            art, trace, p = E.research_episode(None, q, FO.Budget(lots_), torch.Generator("cuda").manual_seed(1000 + int(i[0])), (lambda n, p: frozen.update({n: p.tables()}) if n in stages else None) if keep else None, policy=policy)
            view, n = q._view, sum(lots_)
            frozen[n] = p.tables()
            assert int(q.taken.sum()) == n * len(i)                                          # paid: so many labels, no more
            assert torch.equal(FO.graft(q, frozen[n][p.how]).tables, art.tables)             # what is judged is what the episode handed over
            for n in frozen if keep else ():
                for way, t in frozen[n].items():
                    judged(word, way, q, FO.graft(q, t), n)
                note.setdefault(f"{word}, {n}: error of the table", []).append(((frozen[n]["mean"] - H.true[i]) ** 2 * BOX).sum((1, 2)))
            if keep:
                note.setdefault(f"{word}: surprise per label", []).append(sum(t.seen * t.rows.shape[1] for t in trace) / n)
            return q, art
        R = torch.arange(len(i), device="cuda")[:, None]
        rec = lambda **k: FO.Recurrent(net, depth, **k)
        lis = lambda single=False, **k: FO.Listing(brain.buys, brain.believes, single, **k)
        a, art = run("investigator", rec())
        o, _ = run("ordinary, one at a time", lis(True))
        run("ordinary, in lots", lis())
        run("investigator, ordinary's rows", rec(given=o.rows)), run("ordinary, investigator's rows", lis(given=a.rows))
        run("investigator, chance rows", rec(choose="chance")), run("investigator, unsure rows", rec(choose="unsure")), run("ordinary, chance rows", lis(given=torch.arange(24, device="cuda").expand(len(i), -1)))
        blind, _ = run("", rec(), lots_=(24,), keep=False)
        run("investigator, blind rows", rec(given=blind.rows))
        for n in STAGES:
            run("investigator, restart", rec(given=a.rows), lots_=(n,), stages=())
        c, _ = run("investigator, crossed", rec(), heard=twin)
        run("investigator, crossed on its rows", rec(given=a.rows), heard=twin), run("investigator, asked after crossed", rec(given=c.rows))
        c, _ = run("ordinary, crossed", lis(True), heard=twin)
        run("ordinary, asked after crossed", lis(True, given=c.rows))
        assert torch.equal(a.rows[:, :4], blind.rows[:, :4])                             # the first purchase knows no reply
        b, again = run("", rec(), keep=False)
        assert torch.equal(b.rows, a.rows) and torch.equal(again.tables, art.tables), "not restored"
        G = FO.graft(a, H.true[i])
        for n in STAGES:
            judged("true operation", "", a, G, n), judged("no operation there", "", a, FO.graft(a, torch.zeros_like(H.true[i])), n)
            for word, c in (("keep", torch.zeros_like(G.change)), ("another law", torch.full_like(G.change, 8 * 3 + 1))):
                judged(word, "", a, G.swapped(c), n)
        if int(i[0]) % 128 == 0:
            print("recipients", int(i[-1]) + 1, "of", B, round(time.time() - T0), "s", flush=True)
    return {k: torch.cat(v) for k, v in L.items()}, {k: torch.cat(v) for k, v in note.items()}


u = torch.exp(-FO.GRID ** 2 / 2)
BOX = (u[:, None] * u[None] / u.sum() ** 2).cuda() if torch.cuda.is_available() else None    # weight of the inputs on the table

if __name__ == "__main__":
    contract.check()
    name, train_, rivals_, kw, T0 = sys.argv[1], sys.argv[2], sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    d, locked, seed = torch.load(f"{RD.RUNS}/v3_invent_{train_}.pt", weights_only=False), RD.facts(f"v3_invent_{rivals_}")["locked"], int(kw["seed"])
    net = I.Inventor(**d["cfg"]).cuda().eval()
    net.load_state_dict(d["m"])
    brain, depth = Brain(locked), int(kw.get("depth", 2))
    L, _ = play(*world(int(kw.get("tune", 64)), "waves", seed + 1), net, brain, depth)
    how = {}
    for side in dict.fromkeys(k[0] for k in L):                                              # every arm its own way: a control must not lose by a way that suits another arm's rows
        for fit in ("own", "common"):
            for n in STAGES:
                how[side, fit, n] = min((k[1:3] for k in L if k[0] == side and k[3:] == (fit, n)), key=lambda q: float(L[(side, *q, fit, n)].mean()))
    print("locked on practice donors", {" / ".join(map(str, k)): v for k, v in how.items()}, round(time.time() - T0), "s", flush=True)
    S, O1, OL = "investigator", "ordinary, one at a time", "ordinary, in lots"
    res, raw = {}, {}
    pairs = [(S, O1), (S, OL), (f"{S}, ordinary's rows", O1), (S, f"ordinary, {S}'s rows"), *((S, f"{S}, {c}") for c in ("chance rows", "unsure rows", "blind rows", "asked after crossed", "crossed", "crossed on its rows", "restart")), (O1, "ordinary, chance rows"), (O1, "ordinary, asked after crossed"), (O1, "ordinary, crossed"),
             *((a, b) for a in (S, O1) for b in ("keep", "another law", "no operation there")), ("true operation", S), ("true operation", O1)]
    for kind in ("waves", "named"):
        W, H = world(int(kw.get("donors", 256)), kind, seed + 10 * (kind == "named"))
        L, note = play(W, H, net, brain, depth)
        F = {(a, fit, n): L[(a, *how[a, fit, n], fit, n)].view(-1, 2).mean(1) for a in dict.fromkeys(k[0] for k in L) for fit in ("own", "common") for n in STAGES}
        for a in dict.fromkeys(k[0] for k in F):
            print("   ", kind, a.ljust(36), {f"{n} bought, fit {fit}": round(float(F[a, fit, n].mean()), 4) for n in STAGES for fit in ("own", "common")}, flush=True)
        over = {f"{a} over {b}, {n} bought, fit {fit}": pair(F[b, fit, n], F[a, fit, n]) for n in STAGES for fit in ("own", "common") for a, b in pairs}
        for k, v in over.items():
            print("       ", kind, k.ljust(84), v, flush=True)
        notes = {k: round(float(v.mean()), 4) for k, v in note.items()}
        print("    notes", notes, flush=True)
        res[kind], raw[kind] = dict(loss={f"{a}, {n} bought, fit {f}": round(float(v.mean()), 4) for (a, f, n), v in F.items()}, over=over, notes=notes), dict(loss={k: v.cpu() for k, v in L.items()}, notes={k: v.cpu() for k, v in note.items()})
    ok = lambda a, b, ns=STAGES: {f"{k}, {n}": all(res[k]["over"][f"{a} over {b}, {n} bought, fit {f}"][1] > 0 for f in ("own", "common")) for k in res for n in ns}
    both = lambda *x: {k: all(q[k] for q in x) for k in x[0]}
    verdict = dict(investigator_over_both_ordinary=both(ok(S, O1), ok(S, OL)), investigator_asks=both(*(ok(S, f"{S}, {c}") for c in ("chance rows", "unsure rows", "asked after crossed"))), investigator_uses_replies=ok(S, f"{S}, crossed on its rows"),
                   ordinary_asks=both(ok(O1, "ordinary, chance rows"), ok(O1, "ordinary, asked after crossed")), ordinary_uses_replies=ok(O1, "ordinary, crossed"), operation_worth_it={a: both(*(ok(a, b) for b in ("keep", "another law", "no operation there"))) for a in (S, O1)})
    print("VERDICT", verdict, round(time.time() - T0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    torch.save(raw, f"{RD.RUNS}/v3_forged_{name}_losses.pt")
    RD.save(f"v3_forged_{name}", dict(net=train_, steps=d["step"], rivals=rivals_, seed=seed, donors=int(kw.get("donors", 256)), depth=depth, how={" / ".join(map(str, k)): v for k, v in how.items()}, results=res, verdict=verdict, complete=True))
