"""Round 49: do parts get better by being USED?   python life.py NAME seed=.. [streams=64 problems=8 at=0,2,4,8 labels=8,8,16 gb=8]       No learned part.
A life: the history of round 46 and 48 (12 problems, two operations nobody has, 16 paid labels each), then composed problems u = g(f(a, b), c), one after the other, each with a new donor, place, order and rows. After each one the memory may read its paid
labels together with everything paid before: all kept parts of a life move together (one chain = one version of ALL parts), the composition as it was understood (place and parts of the likeliest structure, only if the belief in it is above one half).
At several ages the same examination problems (never kept, never learned from): loss after 8, 16, 32 labels, each memory buying its own rows.
Memories: stored (never changed after the history); reread (the same rows, moved longer by the better reader: sampling alone); used (as told above); used, crossed (hears the twin's replies in the composed problems; the structure it believes in is its own);
direct (as many further labels, each half on one of the two operations by itself: what plain practice would have given); exact (the true operations). Streams are the units, 16 blocks."""
import math
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import bank as BK, compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD
import asks as AS
import carried as CA
import evidence
import kept as KP
import ordinary as O
import parts as PA
import refined as F

TRUST = PA.TRUST


class Library:
    """All that a life has paid for, and versions of its parts that agree with it. V [S, G, K, 40]: chain k holds one version of every part"""

    def __init__(self, M, owner, G=4, K=128, seed=0):
        S = len(M.n)
        self.S, self.G, self.K, self.g = S, G, K, torch.Generator("cuda").manual_seed(seed)
        s, self.top = torch.arange(S, device="cuda")[:, None], M.n.topk(G, 1).indices                                 # the ideas that explained most problems
        self.n, self.V, self.owner = M.n[s, self.top].float(), M.V[s, self.top].clone(), owner[s, self.top]
        most = int(M.on[s, self.top].sum(2).max())
        self.rows = [getattr(M, q)[s, self.top][:, :, :most] for q in ("x", "c", "k", "y", "on")]
        self.uses, self.eps = [], torch.full((S,), .05, device="cuda")

    def copy(self):
        o = Library.__new__(Library)
        o.__dict__.update(self.__dict__)
        o.V, o.n, o.uses, o.rows = self.V.clone(), self.n.clone(), list(self.uses), list(self.rows)
        o.g = torch.Generator("cuda").manual_seed(int(torch.randint(1 << 30, (), generator=torch.Generator().manual_seed(len(self.uses) + 17))))
        return o

    def memory(self, st):
        return self.V[st], self.n[st]

    def simple(self, v):
        """v [S, K, G, 40] -> log proof of the rows bought for single operations [S, K]"""
        out = 0.
        for e in range(self.G):
            x, c, k, y, on = (q[:, e] for q in self.rows)
            out = out + (KP.score(F.values(v[:, :, e], x), c, k.clamp(min=2), y) * on[:, None]).sum(2)
        return out

    def use(self, v, U):
        """log proof of one composed problem's rows [S, K]"""
        pick = lambda i: v.gather(2, i[:, None, None, None].expand(-1, v.shape[1], 1, 40))[:, :, 0]
        wide = lambda a: a[:, None].expand(-1, v.shape[1], -1)
        u = CA.at(pick(U.g), CA.at(pick(U.f), wide(U.a), wide(U.b)), wide(U.c))
        return KP.score(u, U.curves, U.k, U.y).sum(2) * U.on[:, None]

    def read(self, new=(), steps=30):
        """New composed problems are let in by small steps, then everything moves"""
        v, S, K, g = self.V.transpose(1, 2).contiguous(), self.S, self.K, self.g
        s, step, eps, stage = torch.arange(S, device="cuda")[:, None], torch.zeros(S, device="cuda"), self.eps, 0
        fixed = lambda v: self.simple(v) + sum(self.use(v, U) for U in self.uses)
        fresh = lambda v: sum(self.use(v, U) for U in new) if new else torch.zeros(S, K, device="cuda")
        while True:
            l = TRUST * fresh(v)
            ess = lambda t: 1 / (torch.softmax((t - step)[:, None] * l, 1) ** 2).sum(1)
            lo, hi = step.clone(), torch.ones(S, device="cuda")
            for _ in range(20):
                mid = (lo + hi) / 2
                ok = ess(mid) >= .5 * K
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
            to = torch.where(ess(torch.ones_like(step)) >= .5 * K, 1., torch.maximum(lo, (step + .02).clamp(max=1.)))
            to = torch.ones_like(to) if stage >= 40 else to
            v = v[s, torch.multinomial(torch.softmax((to - step)[:, None] * l, 1), K, replacement=True, generator=g)]
            step, stage = to, stage + 1
            done = bool((step == 1).all())
            like = lambda v: TRUST * (fixed(v) + step[:, None] * fresh(v))
            for _ in range(steps if done else 1):
                v, _, eps = PA.flows(v, like, 4, g, eps)
                v, _, _ = F.slices(v, like, 2, g)
            if done:
                break
        self.V, self.eps, self.uses = v.transpose(1, 2).contiguous(), eps, self.uses + list(new)
        return self

    def learn(self, p, shop, heard, sure=.5):
        """A solved problem -> its rows under the structure the reader believes in"""
        (place, _, _, idea), w = p.believe()
        both = (idea >= 0).all(2)
        key = ((place * torch.tensor([1000, 100, 10, 1], device="cuda")).sum(2) * 100 + idea[..., 0] * 10 + idea[..., 1])
        mass = (w.exp()[:, None] * (key[:, :, None] == key[:, None])).sum(2) * both
        top, m = mass.argmax(1), mass.amax(1)
        r, b = torch.arange(len(top), device="cuda"), torch.arange(len(top), device="cuda")[:, None]
        q, a, bb, c = place[r, top].unbind(1)
        X, on = shop.open[b, shop.rows], (m > sure).float()
        col = lambda j: X.gather(2, j[:, None, None].expand(-1, X.shape[1], 1))[..., 0]
        cu = p.D["open"][r, q][b, shop.rows].float()
        f, g = (torch.where(both[r, top], idea[r, top, e], 0) for e in (0, 1))
        U = SimpleNamespace(a=col(a), b=col(bb), c=col(c), curves=cu, y=heard[b, shop.rows], k=shop.k[:, None].expand(-1, X.shape[1]), f=f, g=g, on=on)
        self.n = self.n + on[:, None] * (torch.nn.functional.one_hot(f, self.G) + torch.nn.functional.one_hot(g, self.G))
        return self.read((U,)), m, place[r, top], torch.stack([f, g], 1)


@torch.no_grad()
def direct(lib_, op, S, t, m, seed):
    """Plain practice: m further labels, half for either operation alone, rows by chance, attributed rightly (the parts' owners are told: privileged, an upper mark for plain practice)"""
    g = torch.Generator("cuda").manual_seed(seed)
    R = I.readouts(256 * math.ceil(2 * S / 256), seed + 1)
    x = torch.randn(2 * S, m // 2, 4, device="cuda", generator=g)
    which = torch.arange(2 * S, device="cuda")
    r = {k: v[which] for k, v in R.items()}
    u, v = op(which, x[..., :2]), I.Waves(2 * S, g)(x[..., 2:])
    y, cu = I.truth(r, torch.stack([u, v], 2)), I.curves(r["table"], v)
    new = []
    for e in range(2):                                                                       # beside the rows of the idea that this operation owns
        have = (lib_.owner == e) & (lib_.n > 0)
        new.append((have.any(1), (have * lib_.n).argmax(1)))
    rows, s = [], torch.arange(S, device="cuda")
    for q, val in zip(lib_.rows, (x[..., :2], cu.half() if lib_.rows[1].dtype == torch.half else cu, r["k"][:, None].expand(-1, m // 2), y, torch.ones(2 * S, m // 2, dtype=torch.bool, device="cuda"))):
        ext = torch.zeros(S, lib_.G, m // 2, *q.shape[3:], device="cuda", dtype=q.dtype)
        for e in range(2):
            ok, to = new[e]
            ext[s[ok], to[ok]] = val.view(S, 2, m // 2, *val.shape[2:])[ok, e].to(q.dtype)
        rows.append(torch.cat([q, ext], 2))
    lib_.rows = rows
    return lib_.read()


def main(name, kw):
    contract.check()
    t0, print_ = time.time(), lambda *a: print(*a, flush=True)
    print_("card", RD.cap(float(kw.get("gb", 8))), "GB")
    lib, S, T, seed, steps = O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("streams", 64)), int(kw.get("problems", 8)), int(kw["seed"]), int(kw.get("steps", 100))
    ages, lots, kind = [int(q) for q in kw.get("at", "0,2,4,8").split(",")], tuple(int(q) for q in kw.get("labels", "8,8,16").split(",")), kw.get("kind", "waves")
    stops, st, L, note = [sum(lots[:t + 1]) for t in range(len(lots))], torch.arange(S, device="cuda"), {}, {}
    ps, which, op = KP.world(S, 12, 2, kind, seed, give=True)
    M, owner = KP.stream(ps, which, "kept", lib, m=16, lots=(4, 4, 8), give=True)[3:]
    print_("history", round(time.time() - t0), "s")

    def problem(seed):
        W, H = PA.recipients(S, op, kind, seed)
        i = 2 * st
        return {k: v[i] for k, v in W.items()}, SimpleNamespace(y=H.y[i], place=H.true.place[i], ideas=H.ideas[i], twin=W["labels"][i + 1], true=CO.Composed(*(getattr(H.true, k)[i] for k in ("inner", "outer", "place", "tables", "slots"))))

    exam = problem(seed + 5)
    view = CO.Shop(**exam[0]).view()

    def examine(word, age, memory):
        s, H = CO.Shop(**exam[0]), exam[1]
        s._view, b = view, st[:, None]
        loss = lambda lp: -lp.gather(2, H.y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1)

        def fork(n, p):
            if n == 0:
                return
            p.believe()
            q = p.part(p.kinds, seed * 31 + n)
            q.artifact(s)
            fit = s.fitted(s.open[b, s.rows[:, :n]], s._true[b, s.rows[:, :n]], donor_rows=512)
            for what, a, donor in (("one", q.both["one"], False), ("bundle", q.both["bundle"], True)):
                L[word, age, what, n] = loss(E.deploy(a, fit, None, None, None, donor=donor))
            L[word, age, "belief", n] = loss(q.said)
        _, _, p = E.research_episode(None, s, FO.Budget(lots), torch.Generator("cuda").manual_seed(seed), fork, policy=PA.Parts(lib, memory, steps))
        fork(stops[-1], p)
        print_("   ", word.ljust(14), "age", age, {w: [round(float(L[word, age, w, n].mean()), 3) for n in stops] for w in ("one", "bundle", "belief")}, round(time.time() - t0), "s")

    book = Library(M, owner, seed=seed)
    books = {"stored": book.copy(), "used": book.copy().read(), "used, crossed": book.copy().read(), "direct": book.copy().read()}
    print_("reread", round(time.time() - t0), "s; ideas a life", round(float((M.n > 0).sum(1).float().mean()), 2), "right owners", round(float(((owner == 0) | (owner == 1)).float().mean()), 2))
    examine("stored", 0, books["stored"].memory(st)), examine("used", 0, books["used"].memory(st))
    if kind == "waves":
        ops = I.Waves(2 * S, torch.Generator("cuda").manual_seed(seed))
        examine("exact", 0, (F.packed(ops, torch.arange(2 * S, device="cuda").view(S, 2))[:, :, None].expand(-1, -1, 128, -1), torch.ones(S, 2, device="cuda")))
    for t in range(1, T + 1):
        fields, H = problem(seed + 1000 * t + 5)
        for word in ("used", "used, crossed"):
            s = CO.Shop(**fields, heard=H.twin if "crossed" in word else None)
            _, _, p = E.research_episode(None, s, FO.Budget(lots), torch.Generator("cuda").manual_seed(seed + t), None, policy=PA.Parts(lib, books[word].memory(st), steps))
            own = books[word].owner
            books[word], m, place, ideas = books[word].learn(p, s, s._heard)
            note[word, t] = dict(taken=round(float((m > .5).float().mean()), 3), right=round(float(((place == H.place).all(1) & (own.gather(1, ideas) == H.ideas).all(1))[m > .5].float().mean()), 3))
        books["direct"] = direct(books["direct"], op, S, t, sum(lots), seed + 1000 * t + 9)
        print_("  problem", t, note["used", t], "crossed", note["used, crossed", t], round(time.time() - t0), "s")
        if t in ages:
            for word in ("used", "direct", "used, crossed"):
                examine(word, t, books[word].memory(st))
    over, last = {}, max(a for a in ages if a <= T)
    for w in ("one", "bundle", "belief"):
        for a, b in [(("used", last), ("stored", 0)), (("used", last), ("used", 0)), (("used", 0), ("stored", 0)), (("used", last), ("used, crossed", last)), (("used", last), ("direct", last)), (("direct", last), ("used", 0)), (("exact", 0), ("used", last))] + [(("used", y), ("used", x)) for x, y in zip(ages, ages[1:]) if y <= T]:
            if (*a, w, stops[0]) in L and (*b, w, stops[0]) in L:
                over[f"{w}: {a[0]} at {a[1]} over {b[0]} at {b[1]}"] = {n: evidence.pair(L[*b, w, n], L[*a, w, n], 16) for n in stops}
    for k, v in over.items():
        print_("    ", k.ljust(48), v)
    RD.save(f"v3_life_{name}", dict(what="parts revised by use", seed=seed, streams=S, problems=T, ages=ages, lots=lots, kind=kind, loss={" / ".join(map(str, k)): round(float(v.mean()), 4) for k, v in L.items()}, over=over, notes={" / ".join(map(str, k)): v for k, v in note.items()},
                                    by_life={" / ".join(map(str, k)): [round(float(z), 5) for z in v] for k, v in L.items()}, seconds=round(time.time() - t0), complete=True))
    print_("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")


if __name__ == "__main__":
    main(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]))
