"""The shared deployment test (R000085/F134, R000086/F135, R000087/F136) on the CPU worker's sealed twins NESTED2 (DESIGN_NESTED.md), and practice packets of my own in the same format.
twins.py make PREFIX [salt=1 histories=8 each=2 seed=9400]           -> PREFIX_past.npz, PREFIX_public.npz, PREFIX_replies.npz, PREFIX_private.npz (my kinds, my generator)
twins.py answer PAST.npz PUBLIC.npz REPLIES.npz OUT.npz [part=12 steps=100 rest=32 its=2000 price=.002 gb=8]      resumable: OUT.part.pt
twins.py read PUBLIC.npz PRIVATE.npz OUT.npz                         my own reading of a practice packet; the sealed one is judged by the CPU worker

A history has a past of 1,024 problems (24 paid labels each, places known, no operation twice), as much of mixed kinds, and a bank of words found in 16 full problems. Beyond a border one of the donor's two quantities is g(f(a, b), c), places hidden
among 9 to 15 columns; g is new, f a word's operation (recurring), new (novel), or both of a kind nobody met (strange). Which is which is not told.
Labels are counted with the 8 of the prefix: 16, 24, 32 in all. All arms get the same rows (the first ones of the exchangeable lots). A graph is written down at 16 in all, fitted afresh there and, unchanged, at 24 and 32; donor's rows off.
"before": the graph is the one of 64 candidates that agrees best with the belief before any fit; "after": the same candidates and belief, but each candidate first gets its fresh readout from the labels heard, then is judged by its agreement.
"ranking crossed": panel and belief as they are, only the ranking fit hears the twin. "crossed": every reply that chooses is the twin's. "restored": truth again, the labels that only fit shuffled. The fits that are examined always have the true labels.
Sources of an operation nobody has met: maker or covariance learned from the own past or from the mixed one, or random waves. "blind": the maker without replies. "restart32": no word, no past, everything chosen at 32. "replay": blind, fitted on
the prefix three times. "live": stops by itself before a lot whose expected gain on the questions is below ``price`` a label; its costs vary."""
import copy
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

from swm2.v3gpu import bank as BK, compose as CO, contract, episode as E, forge as FO, inventor as I, kinds as KI, maker as MK, records as RD, span as SP
import abstract as AB
import carried as CA
import evidence
import family as FA
import kinds1 as K1
import nested as NS
import ordinary as O
import parts as PA
import refined as F

WORD, PREFIX, LOTS, TOTALS = 1e6, 8, (8, 8, 8), (16, 24, 32)
WITH, WITHOUT = ((True, False), (False, False)), ((False, False),)


class Makers(nn.Module):
    """Makers of several histories side by side; problem b is served by maker ``of`` [b]"""

    def __init__(self, makers):
        super().__init__()
        m = makers[0]
        self.rest, self.z, self.layers, self.wide = m.rest, m.z, m.layers, m.wide
        assert m.turn is None and all(q.far.equal(m.far) and q.turned.equal(m.turned) for q in makers if m.rest), "other makers"
        st = lambda f: torch.stack([f(q).detach() for q in makers])
        self.S, self.A, self.o, self.c = st(lambda q: q.S), st(lambda q: q.A), st(lambda q: q.o), st(lambda q: q.c)
        self.W, self.b = [st(lambda q: q.W[i]) for i in range(m.layers)], [st(lambda q: q.b[i]) for i in range(m.layers)]
        if self.rest:
            self.far, self.turned, self.size = m.far, m.turned, st(lambda q: q.size)

    def serve(self, of):
        self.of = of
        return self

    def forward(self, z, x):
        """z [B, K, z + 1], x [B, K, n, 2] -> [B, K, n]"""
        (B, K, n, _), i = x.shape, self.of
        z, s = z[..., :-1], torch.sign(z[..., -1:])
        if self.rest:
            z, e = z[..., :-self.rest], z[..., -self.rest:]
            field = (torch.cos(x @ self.far + self.turned) @ (e * self.size[i][:, None].exp())[..., None])[..., 0] * math.sqrt(2 / self.rest)
        S, A = (torch.bmm(z, q[i]).view(B, K, self.layers, self.wide) for q in (self.S, self.A))
        h = x.reshape(B, K * n, 2)
        for j in range(self.layers):
            h = torch.bmm(h.reshape(B, K * n, -1), self.W[j][i]).view(B, K, n, -1) + self.b[j][i][:, None, None]
            h = torch.sin(h * (1 + S[:, :, None, j]) + A[:, :, None, j])
        return s * (torch.einsum("bknw,bw->bkn", h, self.o[i]) + self.c[i][:, None]) + (field if self.rest else 0.)


class Spans:
    def __init__(self, spans):
        self.W, self.b, self.D = spans[0].W, spans[0].b, spans[0].D
        assert all(q.W.equal(self.W) for q in spans)
        self.m, self.L = torch.stack([q.m for q in spans]), torch.stack([q.L for q in spans])

    def serve(self, of):
        self.of = of
        return self

    def __call__(self, z, x):
        w = torch.bmm(z, self.L[self.of].transpose(1, 2)) + self.m[self.of][:, None]
        return torch.einsum("bknd,bkd->bkn", torch.cos(x @ self.W + self.b), w) * math.sqrt(2 / self.D)


class Reader(NS.Words):
    """f a word of the bank (read as its table) or an operation nobody has met; g always one nobody has met. ``source``: Makers, Spans or None (waves)"""

    def __init__(self, lib, source, memory, steps, given, kinds, pool=16384, wide=256):
        super().__init__(lib, memory, steps, given, kinds=kinds, pool=pool, wide=wide)
        self.source, self.size = source, 40 if source is None else source.D if isinstance(source, Spans) else source.z + 1

    def lists(self, n):
        return super().lists(n) if self.source is None else torch.randn(self.B, n, self.size, device="cuda", generator=self.g)

    def slid(self, v, like, steps):
        return super().slid(v, like, steps) if self.source is None else AB.turns(v, like, steps, self.g)

    def stored(self, n, like=None):
        T, on = self.memory
        i = torch.multinomial(on.float(), n, replacement=True, generator=self.g) if like is None else like
        v = torch.ones(self.B, n, self.size, device="cuda")                                  # a harmless function where the word stands
        v[..., 0], v[..., -1] = i.float(), WORD
        return v, i

    def at(self, v, a, b):
        return CA.at(v, a, b) if self.source is None else self.source(v, torch.stack([a, b], -1)).clamp(-4, 4)

    def value(self, X, p, f, h):
        r, Xt = torch.arange(self.B, device="cuda")[:, None], X.transpose(1, 2)
        a, b, c = (Xt[r, p[..., i]] for i in (1, 2, 3))
        word = f[..., -1] == WORD
        u = self.at(torch.where(word[..., None], 1., f), a, b)
        if self.memory is not None and bool(word.any()):
            w, T = (r * self.memory[0].shape[1] + torch.where(word, f[..., 0], 0.).long())[..., None], self.memory[0].flatten(0, 1).flatten(1)
            x, y = (a.clamp(-4, 4) + 4) * 8, (b.clamp(-4, 4) + 4) * 8
            i, j = x.long().clamp(max=63), y.long().clamp(max=63)
            s, t = x - i, y - j
            t_ = (1 - s) * (1 - t) * T[w, i * 65 + j] + s * (1 - t) * T[w, (i + 1) * 65 + j] + (1 - s) * t * T[w, i * 65 + j + 1] + s * t * T[w, (i + 1) * 65 + j + 1]
            u = torch.where(word[..., None], t_.clamp(-4, 4), u)
        return self.at(h, u, c)

    def written(self, q):
        """Particle fields of one candidate a problem -> a graph as data"""
        G, r = FO.grid()[0].view(-1, 2), torch.arange(self.B, device="cuda")
        table = lambda v: self.at(v[:, None], G[:, 0].expand(self.B, 1, -1), G[:, 1].expand(self.B, 1, -1)).view(-1, 65, 65)
        p, f, h, _ = q
        word = f[:, -1] == WORD
        t = table(torch.where(word[:, None], 1., f))
        if self.memory is not None:
            t = torch.where(word[:, None, None], self.memory[0][r, torch.where(word, f[:, 0], 0.).long()], t)
        return CO.Composed(t, table(h), p, self.shop.tables, self.shop.slots)

    def artifact(self, shop):
        self.sixty, r = self.some(64), torch.arange(self.B, device="cuda")
        P = self.forecast(shop.asked, self.D["asked"], self.sixty)
        self.said = torch.logsumexp(self.forecast(shop.asked, self.D["asked"], self.some(1024)), 1) - math.log(1024)
        self.agrees = torch.einsum("bqc,bkqc->bk", self.said.exp(), P)
        self.first = self.agrees.argmax(1)
        self.both = {"one": self.written([t[r, self.first] for t in self.sixty]), "bundle": FO.Bundle(self.written([t[:, i] for t in self.sixty]) for i in range(16))}
        return self.both[self.how]

    @torch.no_grad()
    def gain(self, rows, asked=slice(None, None, 4), K=256, S=32):
        """Expected fall of the doubt about the questions, a question, if the labels of ``rows`` [B, lot] were heard: by the belief itself"""
        q, g = self.some(K), self.g
        r = torch.arange(self.B, device="cuda")[:, None]
        P, Q = self.forecast(self.shop.open[r, rows], self.D["open"].transpose(1, 2)[r, rows].transpose(1, 2), q), self.forecast(self.shop.asked[:, asked], self.D["asked"][:, :, asked], q).exp()
        y = torch.distributions.Gumbel(0., 1.).sample(P[:, :S].shape).cuda().add(P[:, :S]).argmax(-1) if g is None else (P[:, :S] - torch.rand(P[:, :S].shape, device="cuda", generator=g).clamp(min=1e-9).log().neg().log()).argmax(-1)
        w = torch.zeros(self.B, S, K, device="cuda")
        for i in range(rows.shape[1]):
            w = w + P[:, None, :, i].expand(-1, S, -1, -1).gather(3, y[:, :, None, i, None].expand(-1, -1, K, -1))[..., 0]
        H = lambda p: -(p.clamp(min=1e-9).log() * p).sum(-1).mean(-1)
        return H(Q.mean(1)) - H(torch.einsum("bsk,bkqc->bsqc", torch.softmax(w, 2), Q)).mean(1)


@torch.no_grad()
def after_fit(p, shop, fit):
    """The candidates and the belief of ``artifact``; each candidate gets a fresh readout from the labels in ``fit`` (no donor's rows) and is judged by how far it then agrees with the belief. No question's label"""
    say = p.said.exp()
    A = torch.stack([(say * E.deploy(p.written([t[:, i] for t in p.sixty]), fit, None, None, None, donor=False).clamp(min=math.log(1e-4))).sum((1, 2)) for i in range(p.sixty[0].shape[1])], 1)
    best = A.argmax(1)
    return p.written([t[torch.arange(p.B, device="cuda"), best] for t in p.sixty]), best


def fields(g):
    """Every field of a graph, one row a problem"""
    return torch.cat([g.place.float(), g.inner.flatten(1), g.outer.flatten(1)], 1)


@torch.no_grad()
def answered(z, y, idx, sources, steps, seed, price, lib, say, note):
    """One set of pairs -> {name: tensor [2 pairs, ...]}"""
    t0 = time.time()
    W, columns, count, memory, _ = NS.problems(z, y, idx)
    B, b, out = 2 * len(idx), torch.arange(2 * len(idx), device="cuda")[:, None], {}
    twin, rows = torch.arange(B, device="cuda") ^ 1, torch.arange(sum(LOTS), device="cuda").expand(B, -1)
    true_, other, bank = W["labels"], W["labels"][torch.arange(B, device="cuda") ^ 1], memory["after 16"]
    of = torch.as_tensor(z["history"][idx]).cuda().repeat_interleave(2)
    for s in sources.values():
        if s is not None:
            s.serve(of % (s.S if isinstance(s, Makers) else s.m).shape[0])

    def shop(labels=true_, heard=None):
        s = CO.Shop(**{**W, "labels": labels}, heard=heard)
        s.columns, s.count = columns, count
        return s
    host = shop()
    view = host.view()
    fit = lambda j, labels=true_: host.fitted(host.open[b, j], labels[b, j], donor_rows=512)
    ids = lambda j, n: torch.nn.functional.pad(j, (0, sum(LOTS) - j.shape[1]), value=-9).to(torch.int8) if n else None

    def put(name, total, lp, chose, fitted, spent=None):
        """``chose``, ``fitted``: how many of the rows bought were heard by the choice and by the fit (with the 8 of the prefix the cost is their union)"""
        key, both = f"{name}@{total}", torch.cat([chose, fitted], 1).long()
        out["arm:" + key] = lp.exp().half()
        out["chose:" + key], out["fitted:" + key] = ids(chose, 1), ids(fitted, 1)
        out["cost:" + key] = torch.tensor([PREFIX + len(set(q)) for q in both.tolist()], dtype=torch.float)
        out["used:" + key] = torch.zeros(B, 64, dtype=torch.bool, device="cuda").scatter(1, both, True) if both.shape[1] else torch.zeros(B, 64, dtype=torch.bool, device="cuda")      # every lot row whose label reached this arm on any way (the judge refuses one too many)
        assert bool((out["cost:" + key] <= total).all()), "a label too many"                  # the ninth purchase of a graph of 16

    def send(name, g, j, totals=TOTALS, donor=False, full=False):
        """One frozen graph, chosen from rows ``j``, fitted at every total"""
        for n in totals:
            put(name, n, E.deploy(g, fit(rows[:, :n - PREFIX]), None, None, None, donor=False), j, rows[:, :n - PREFIX])
            if donor:
                put(name + ", donor's rows", n, E.deploy(g, fit(rows[:, :n - PREFIX]), None, None, None, donor=True), j, rows[:, :n - PREFIX])
        out["graph:" + name] = fields(g) if full else torch.cat([g.place.float(), g.inner[:, ::16, ::16].flatten(1), g.outer[:, ::16, ::16].flatten(1)], 1)

    def run(name, source, kinds, heard=true_, labels=true_, rank=True, full=False, stops=(16, 24, 32)):
        t1, s, p0 = time.time(), shop(labels, heard), Reader(lib, sources[source], bank, steps, rows, kinds)
        s._view = view

        def foresee(p, n):
            """Written down before the lot is paid: what each rival population says of its rows, how much each is believed, and what the lot should be worth"""
            q, lot = copy.copy(p), rows[:, n - PREFIX:n]
            q.g = torch.Generator("cuda").manual_seed(seed * 17 + n)
            cu, X = q.D["open"].transpose(1, 2)[b, lot].transpose(1, 2), s.open[b, lot]
            pick = torch.randint(q.halves[0][0][0].shape[1], (B, 256), device="cuda", generator=q.g)
            out[f"foreseen:{name}@{n}"] = torch.stack([torch.logsumexp(q.forecast(X, cu, tuple(t[b, pick] for t in h)), 1) - math.log(256) for h, _ in q.halves], 1).exp().half()
            out[f"weights:{name}@{n}"], out[f"gain:{name}@{n}"] = q.share, q.gain(lot)

        def fork(bought, p):
            n = bought + PREFIX
            p.believe()
            if full and heard is true_ and labels is true_ and n < TOTALS[-1]:
                foresee(p, n)
            if n not in stops:
                return
            assert s.rows.shape[1] == bought and len(set(s.rows[0].tolist())) == bought, "a label too many"
            q, j, at, later = p.part(p.kinds, seed * 31 + n), s.rows, "" if n == 16 else f" at {n}", [m for m in TOTALS if m >= n]
            q.artifact(s)
            put(f"{name}{at}, belief", n, q.said, j, j[:, :0])
            put(f"{name}{at}, bundle", n, E.deploy(q.both["bundle"], fit(j), None, None, None, donor=False), j, j)
            some = {"before": q.both["one"]}
            if rank:
                some["after"], best = after_fit(q, s, fit(j, heard))
                out[f"moved:{name}{at}"] = (best != q.first).float()
                if full and n == 16 and heard is true_ and labels is true_:
                    some["after, ranking crossed"] = after_fit(q, s, fit(j, other))[0]
            for how, g in some.items():
                send(f"{name}{at}, {how}", g, j, later, donor=full and n == 16, full=full)
                if full and n == 16:                                                         # diagnosis: eight rows chose, others fit; those never touched belief or panel
                    for m in TOTALS[1:]:
                        put(f"{name}, {how}, split", m, E.deploy(g, fit(rows[:, 8:m - PREFIX]), None, None, None, donor=False), j, rows[:, 8:m - PREFIX])
        art, trace, p = E.research_episode(None, s, FO.Budget(LOTS), torch.Generator("cuda").manual_seed(seed), fork, policy=p0)
        fork(sum(LOTS), p)
        note[name] = note.get(name, 0) + time.time() - t1

    run("maker own", "maker own", WITH, full=True)
    run("maker own, crossed", "maker own", WITH, heard=other, full=True, stops=(16,))
    run("maker own, restored", "maker own", WITH, heard=true_, labels=true_.roll(7, 1), full=True, stops=(16,))
    for q in ("before", "after"):
        assert torch.equal(out[f"graph:maker own, {q}"], out[f"graph:maker own, restored, {q}"]), "not restored"
    assert torch.equal(out["arm:maker own, belief@16"], out["arm:maker own, restored, belief@16"]), "belief not restored"
    assert not torch.equal(out["graph:maker own, before"], out["graph:maker own, crossed, before"]), "the twin's replies change nothing"
    say("    own maker", round(time.time() - t0), "s")
    for name in ("maker mixed", "covariance own", "covariance mixed", "waves"):
        run(name, name, WITH, stops=(16,))
    run("no words, maker own", "maker own", WITHOUT, stops=(16,))
    run("restart32", "waves", WITHOUT, stops=(32,))
    say("    rivals", round(time.time() - t0), "s")
    # nothing heard
    for name, chance in (("blind", seed), ("replay", seed + 1)):
        s, q = shop(), Reader(lib, sources["maker own"], bank, steps, rows, WITH)
        s._view = view
        q.begin(s, torch.Generator("cuda").manual_seed(chance))
        q.artifact(s)
        if name == "blind":
            send("blind, before", q.both["one"], rows[:, :0], (PREFIX, *TOTALS))
            for n in TOTALS:
                put("blind, bundle", n, E.deploy(q.both["bundle"], fit(rows[:, :n - PREFIX]), None, None, None, donor=False), rows[:, :0], rows[:, :n - PREFIX])
        else:                                                                                # the same work, the prefix heard and fitted three times, no new label
            put("replay", PREFIX, E.deploy(q.both["one"], host.fitted(torch.cat([host.first] * 2, 1), torch.cat([host.first_y] * 2, 1), donor_rows=512), None, None, None, donor=False), rows[:, :0], rows[:, :0])
    none = CO.Composed(q.both["one"].inner, q.both["one"].outer, q.both["one"].place * 0 - 1, W["tables"], W["slots"])
    send("keep", none, rows[:, :0], (PREFIX, *TOTALS))
    for n in TOTALS:
        put("keep, donor's rows", n, E.deploy(none, fit(rows[:, :n - PREFIX]), None, None, None, donor=True), rows[:, :0], rows[:, :n - PREFIX])
    # the policy that stops by itself: the graph (after the fit) of the moment it stops, fitted on what it has paid
    stop, lp = torch.full((B,), TOTALS[-1], device="cuda"), out["arm:maker own at 32, after@32"]
    for n, arm in ((24, "maker own at 24, after@24"), (16, "maker own, after@16"), (PREFIX, "blind, before@8")):
        on = out[f"gain:maker own@{n}"] < price * 8
        stop, lp = torch.where(on, n, stop), torch.where(on[:, None, None], out["arm:" + arm], lp)
    out["arm:live"], out["cost:live"], out["used:live"] = lp, stop.float(), torch.arange(64, device="cuda")[None] < (stop - PREFIX)[:, None]
    say("    all", round(time.time() - t0), "s; stops at", {n: int((stop == n).sum()) for n in (PREFIX, *TOTALS)})
    return {k: v.cpu() for k, v in out.items()}


def packet(prefix, salt, H, each, seed, say):
    """Practice twins in the format of NESTED2: my kinds (kinds.py, ``salt``; strangers: salt + 50), my generator, readouts of the families held out from every training"""
    from swm2.investigation import episodes as EP
    r, g, own, odd = np.random.default_rng(seed), torch.Generator("cuda").manual_seed(seed), KI.draw(salt, H), KI.draw(salt + 50, H)
    P, Y, V, banks, T = [], [], [], np.zeros((H, 3, 4, 65, 65), np.float16), 256
    G = FO.grid()[0]
    for h in range(H):
        lived = own[h].operations(64, g)
        x = torch.randn(1, 4096, 2, device="cuda", generator=g).expand(64, -1, -1)
        like = torch.corrcoef(lived(x)).abs()
        two = [0, int(torch.where(lived.ok, like[0], 9.).argmin())] if bool(lived.ok[0]) else lived.ok.nonzero()[:2, 0].tolist()
        lib, few = I.Waves(4, g), lambda i: torch.tensor([i], device="cuda")
        table = lambda i: lived(G[None], few(two[i])).view(65, 65)
        for q in range(4):                                                                   # words as a learner finds them: the operation, not quite; the rest is noise
            t = BK.units((table(q % 2) if q < 3 else 0) + (.25 if q < 2 else .7 if q < 3 else 1.) * lib(G[None].expand(4, -1, -1))[q].view(65, 65))
            banks[h, 1, q], banks[h, 0, q] = t.cpu().numpy(), BK.units(t + .5 * lib(G[None].expand(4, -1, -1))[(q + 1) % 4].view(65, 65)).cpu().numpy() * (q < 2)
        for c, strange in [(c, 0) for c in range(2) for _ in range(each)] + [(0, 1)]:
            for t in range(200):
                kind, d, k = (odd if strange else own)[h], int(r.integers(8, 21)), int(r.integers(2, 5))
                n = 1024 + 2048 + 2048
                X, cols = r.normal(size=(n, d)), [int(i) for i in r.permutation(d)[:8]]
                O_ = kind.operations(3, g)
                if not bool(O_.ok.all()):
                    continue
                Xt = torch.as_tensor(X, device="cuda", dtype=torch.float32)
                do = lambda o, i, a, b: o(torch.stack([a, b], -1)[None], few(i))[0]
                unit = lambda v: (v - v[-2048:].mean()) / (v[-2048:].std() + 1e-9)
                Q = [unit(do(lived, two[i], Xt[:, cols[2 * i]], Xt[:, cols[2 * i + 1]])) for i in (0, 1)]
                node, side, e = int(r.integers(2)), int(r.choice([-1, 1])), cols[4:7]
                laws = [torch.stack(Q, 1)]
                for f in ((O_, 0) if strange else (lived, two[c]), (O_, 1)):
                    u = Q.copy()
                    u[node] = unit(do(O_, 2, unit(do(*f, Xt[:, e[0]], Xt[:, e[1]])), Xt[:, e[2]]))
                    laws.append(torch.stack(u, 1))
                s = EP._score(str(r.choice(list(EP.HELD_FAM))), r, torch.cat(laws).double().cpu().numpy()).reshape(3, n)
                edges = np.quantile(s[0][-2048:], np.arange(1, k) / k)
                L, inside, pool = [np.searchsorted(edges, v) for v in s], side * X[:, cols[7]] < 0, np.arange(1024, 3072)
                ins, off = pool[inside[pool]], pool[~inside[pool]]
                rate = [float((L[i][off] != L[j][off]).mean()) for i, j in ((0, 1), (0, 2), (1, 2))]
                if len(np.unique(L[0][ins[:8]])) < 2 or np.bincount(L[0][:1024], minlength=k).min() < 1024 / k / 3 or not all(.2 <= v <= .8 for v in rate[:2]) or not .12 <= rate[2] <= .8:
                    continue
                break
            else:
                raise SystemExit(f"no pair found for kind {h}")
            asked, turn, names = np.sort(np.r_[ins[200:328], off[200:328]]), r.permutation(2), r.permutation(k)
            zero, scale = r.normal(0, 3, (2, d)), np.exp(r.normal(0, 1, (2, d)))
            see = lambda i, x: np.concatenate([(x + zero[i]) * scale[i], np.zeros((len(x), 20 - d))], 1).astype(np.float32)
            true = [np.where(inside, L[0], L[1 + i]) for i in turn]
            P.append(dict(d=d, k=k, history=h, donor_X=see(0, X[:1024]), donor_y=names[L[0][:1024]].astype(np.uint8), first_y=names[L[0][ins[:8]]].astype(np.uint8), here=see(1, X[np.r_[ins[:8], off[:64], asked]]), binding=np.array([cols[:2], cols[2:4]])))
            Y.append(np.stack([names[v[off[:64]]] for v in true]).astype(np.uint8))
            V.append(dict(unseen=turn, node=node, place=np.array(e), strange=strange, inner=c, away=~inside[asked], yq=np.stack([names[v[asked]] for v in true]).astype(np.uint8), rate=np.array(rate)))
        say("  history", h, "tries of the last", t + 1)
    o, st = r.permutation(len(P)), lambda D: {q: np.stack([np.asarray(D[i][q]) for i in o]) for q in D[0]}
    pub = st(P)
    for q in ("donor_X", "here"):
        X = pub.pop(q)
        m, s = X.mean(1, keepdims=True), X.std(1, keepdims=True)
        s = np.where(s > 0, s, 1)
        pub |= {f"{q}_half": ((X - m) / s).astype(np.float16), f"{q}_zero": m, f"{q}_scale": s}
    banks[:, 2] = np.roll(banks[:, 1], -1, 0)
    np.savez_compressed(prefix + "_public.npz", **pub, banks=banks), np.savez_compressed(prefix + "_replies.npz", replies=np.stack([Y[i] for i in o])), np.savez_compressed(prefix + "_private.npz", **st(V))
    np.savez_compressed(prefix + "_past.npz", salt=salt, histories=H, seed=seed)             # my pasts are drawn by family.py when they are needed


def sources_of(past, H, kw, say, store):
    """What every history has learned of its kind, and what the mixed past teaches; kept on disk as soon as it is made"""
    z = dict(np.load(past, allow_pickle=False))
    have = torch.load(store, weights_only=False) if os.path.exists(store) else {}
    if "salt" in z:
        shelf = I.readouts(1024, int(z["seed"]) + 1)
        P = lambda h: FA.world(1024, f"{int(z['salt'])}.{h}", int(z["seed"]) + 700 + (99 if h == "mixed" else h), M=24, Q=1, donors=shelf)
    else:
        R = K1.readouts(z)
        P = lambda h: K1.past(z, R, h)
    for h in ["mixed", *range(H)]:
        if h in have:
            continue
        D, t = P(h), time.time()
        torch.manual_seed(0)
        M, note = MK.practise(MK.Maker(z=8, wide=96, layers=3, rest=int(kw.get("rest", 32))).cuda(), D, FA.cut, its=int(kw.get("its", 2000)), batch=int(kw.get("batch", 64)), codes=int(kw.get("codes", 2048)), K=int(kw.get("K", 32)))
        S, _ = SP.practise(SP.Span(D=192, lengths=(.5, 1., 2.)), D, FA.cut)
        have[h] = (M.cpu().state_dict(), S.m.cpu(), S.L.cpu(), {k: v for k, v in note.items() if k != "book"})
        torch.save(have, store + ".tmp"), os.replace(store + ".tmp", store)
        say("  past", h, note["kept"], note["held_out"], round(time.time() - t), "s")

    def maker(h):
        M = MK.Maker(z=8, wide=96, layers=3, rest=int(kw.get("rest", 32)))
        M.load_state_dict(have[h][0])
        return M.cuda().eval()

    def span(h):
        S = SP.Span(D=192, lengths=(.5, 1., 2.))
        S.m, S.L = have[h][1].cuda(), have[h][2].cuda()
        return S
    return {"maker own": Makers([maker(h) for h in range(H)]), "maker mixed": Makers([maker("mixed")]), "covariance own": Spans([span(h) for h in range(H)]), "covariance mixed": Spans([span("mixed")]), "waves": None}


def reading(pub, prv, z, say):
    """Losses beyond the border, by history; intervals over histories"""
    H, away, lost = sorted(set(pub["history"].tolist())), prv["away"], {}
    for a in (q for q in z.files if q.startswith("arm:")):
        p = np.maximum(np.take_along_axis(z[a].astype(np.float64), prv["yq"][..., None].astype(int), 3)[..., 0], 1e-4)
        lost[a[4:]] = -(np.log(p) * away[:, None]).sum(2) / away.sum(1)[:, None]              # [pairs, 2]
    odd = prv["strange"].astype(bool)[:, None]
    G = {"recurring": ~odd & (prv["unseen"] == 0), "novel": ~odd & (prv["unseen"] == 1), "strange": np.repeat(odd, 2, 1)}
    by = {(a, w): torch.tensor([v[pub["history"] == h][m[pub["history"] == h]].mean() for h in H]) for a, v in lost.items() for w, m in G.items()}
    for a in sorted(lost):
        say(f"{a:58s}", *(f"{w} {float(by[a, w].mean()):.4f}" for w in G))
    ask = [(f"maker own, after@{n}", b) for n in (16, 32) for b in (f"maker own, before@{n}", f"maker own, after, ranking crossed@{n}", f"covariance own, after@{n}", f"covariance mixed, after@{n}", f"maker mixed, after@{n}", f"waves, after@{n}", f"no words, maker own, after@{n}",
                                                                 f"blind, before@{n}", f"keep@{n}")]
    ask += [("maker own, after@32", "restart32 at 32, after@32"), ("maker own at 32, after@32", "restart32 at 32, after@32"), ("maker own at 32, belief@32", "restart32 at 32, belief@32"), ("maker own, belief@16", "covariance own, belief@16"), ("maker own, belief@16", "restart32 at 32, belief@32")]
    for a, b in ask:
        if a in lost and b in lost:
            say(f"{a} better than {b}:", *(f"{w} {evidence.pair(by[b, w], by[a, w], len(H))}" for w in G))
    if "arm:live" in z.files:
        say("live, labels", {w: round(float(z["cost:live"][m].mean()), 1) for w, m in G.items()})
    return by


if __name__ == "__main__":
    contract.check()
    kw, a, t0 = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q), [q for q in sys.argv[1:] if "=" not in q], time.time()
    say = lambda *q: print(*q, flush=True)
    if a[0] == "read":
        reading(dict(np.load(a[1])), dict(np.load(a[2])), np.load(a[3]), say)
        raise SystemExit
    say("card", RD.cap(float(kw.get("gb", 8))), "GB")
    if a[0] == "make":
        packet(a[1], int(kw.get("salt", 1)), int(kw.get("histories", 8)), int(kw.get("each", 2)), int(kw.get("seed", 9400)), say)
        raise SystemExit
    z, y = dict(np.load(a[2], allow_pickle=False)), np.load(a[3], allow_pickle=False)["replies"]
    H, store = len(z["banks"]), a[4].replace(".npz", "")
    src, lib = sources_of(a[1], H, kw, say, store + ".sources.pt"), O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300))
    say("sources", round(time.time() - t0), "s")
    done, note = torch.load(store + ".part.pt", weights_only=False) if os.path.exists(store + ".part.pt") else ([], {})
    parts = np.array_split(np.arange(len(z["k"])), max(1, math.ceil(len(z["k"]) / int(kw.get("part", 12)))))[:int(kw.get("parts", 1000))]
    for i, idx in enumerate(parts):
        if i < len(done):
            continue
        done.append(answered(z, y, idx, src, int(kw.get("steps", 100)), 11 + i, float(kw.get("price", .002)), lib, say, note))
        torch.save((done, note), store + ".part.tmp"), os.replace(store + ".part.tmp", store + ".part.pt")
        say("  pairs", int(idx[-1]) + 1, "of", len(z["k"]), round(time.time() - t0), "s")
    pairs = lambda v: v.view(-1, 2, *v.shape[1:]).numpy()
    np.savez_compressed(a[4], **{k: pairs(torch.cat([d[k] for d in done])) for k in done[0]}, **{"budget:" + k[4:]: np.array(int(k.split("@")[1]) if "@" in k else TOTALS[-1]) for k in done[0] if k.startswith("arm:")}, seconds=np.array([f"{k}={v:.0f}" for k, v in note.items()]))
    say("done", round(time.time() - t0), "s", {k: round(v) for k, v in note.items()}, round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
