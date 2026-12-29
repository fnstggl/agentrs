"""Round 49: do parts get better by being USED?   python life.py NAME seed=.. [streams=64 problems=8 at=0,2,4,8 labels=8,8,16 gb=8]       No learned part.
A life: the history of round 46 and 48 (12 problems, two operations nobody has, 16 paid labels each), then composed problems u = g(f(a, b), c), one after the other, each with a new donor, place, order and rows. After each one the memory may read its paid
labels together with everything paid before: all kept parts of a life move together (one chain = one version of ALL parts), the composition as it was understood (place and parts of the likeliest structure, only if the belief in it is above one half).
At several ages the same examination problems (never kept, never learned from): loss after 8, 16, 32 labels, each memory buying its own rows.
Examination: the same rows (by chance) for every memory; one graph also frozen after 16 labels and refitted unchanged from 32 (R000082/F131).
Memories: stored (never changed after the history); used (as told above); reread (as many moves on the old rows alone); the two crossed with their counts n (how often an idea is proposed): "used, first counts" and "reread, later counts";
swapped (same rows, same structure, same gate as used, but the twin's replies); direct (as many further labels, each half on one of the two operations by itself, rightly attributed: what plain practice would have given);
exact (the true operations). Beside it: how far the parts are from the true operations, and the examination on compositions of parts never met. Streams are the units, 16 blocks."""
import copy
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

    def twin(self):
        """The same with the same chance ahead"""
        o = self.copy()
        o.g = torch.Generator("cuda")
        o.g.set_state(self.g.get_state())
        return o

    def memory(self, st, n=None):
        return self.V[st], (self.n if n is None else n)[st]

    def error(self, op):
        """Distance of the kept versions from the operation they stand for, root mean square over normal inputs, mean over lives [S]"""
        x, out, s = torch.randn(1, 512, 2, device="cuda", generator=torch.Generator("cuda").manual_seed(12)).expand(self.S, -1, -1), [], torch.arange(self.S, device="cuda")
        for e in range(2):
            have = (self.owner == e) & (self.n > 0)
            to = (have * self.n).argmax(1)
            d = (F.values(self.V[s, to], x) - op(2 * s + e, x)[:, None]).square().mean((1, 2)).sqrt()
            out.append(torch.where(have.any(1), d, torch.nan))
        return torch.stack(out, 1)

    def simple(self, v):
        """v [S, K, G, 40] -> log proof of the rows bought for single operations [S, K]"""
        S, K, G = v.shape[:3]
        x, c, k, y, on = (q.flatten(0, 1) for q in self.rows)                                # all parts at once
        return ((KP.score(F.values(v.transpose(1, 2).reshape(S * G, K, 40), x), c, k.clamp(min=2), y) * on[:, None]).sum(2)).view(S, G, K).sum(1)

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
        self.last = U = SimpleNamespace(a=col(a), b=col(bb), c=col(c), curves=cu, y=heard[b, shop.rows], k=shop.k[:, None].expand(-1, X.shape[1]), f=f, g=g, on=on)
        self.n = self.n + on[:, None] * (torch.nn.functional.one_hot(f, self.G) + torch.nn.functional.one_hot(g, self.G))
        if float(on.sum()) > 0:                                                              # nothing believed, nothing learned
            self.read((U,))
        return self, m, place[r, top], torch.stack([f, g], 1)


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
    quiet = kw.get("quiet") == "1"                                                           # a judged run in parts: nobody sees a loss before all parts are there
    stops, st, L, note = [sum(lots[:t + 1]) for t in range(len(lots))], torch.arange(S, device="cuda"), {}, {}
    ps, which, op = KP.world(S, 12, 2, kind, seed, give=True)
    M, owner = KP.stream(ps, which, "kept", lib, m=16, lots=(4, 4, 8), give=True)[3:]
    print_("history", round(time.time() - t0), "s")

    def problem(seed, odd=0):
        W, H = PA.recipients(S, op, kind, seed)
        i = 2 * st + odd
        return {k: v[i] for k, v in W.items()}, SimpleNamespace(y=H.y[i], place=H.true.place[i], ideas=H.ideas[i], twin=W["labels"][i ^ 1], true=CO.Composed(*(getattr(H.true, k)[i] for k in ("inner", "outer", "place", "tables", "slots"))))

    exam, foreign = problem(seed + 5), problem(seed + 5, 1)
    views = [CO.Shop(**q[0]).view() for q in (exam, foreign)]
    chance = torch.stack([torch.randperm(256, generator=torch.Generator().manual_seed(seed + i))[:stops[-1]] for i in range(S)]).cuda()

    def examine(word, age, memory, never=False):
        (fields, H), b, kept = (foreign if never else exam), st[:, None], {}
        s, tag = CO.Shop(**fields), "never met: " * never + word
        s._view = views[never]
        loss = lambda lp: -lp.gather(2, H.y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1)

        def fork(n, p):
            if n == 0:
                return
            p.believe()
            q = p.part(p.kinds, seed * 31 + n)
            q.artifact(s)
            kept[n] = q.both["one"]
            fit = s.fitted(s.open[b, s.rows[:, :n]], s._true[b, s.rows[:, :n]], donor_rows=512)
            for what, a, donor in (("one", q.both["one"], False), ("bundle", q.both["bundle"], True)):
                L[tag, age, what, n] = loss(E.deploy(a, fit, None, None, None, donor=donor))
            L[tag, age, "belief", n] = loss(q.said)
            L[tag, age, "one from 16", n] = loss(E.deploy(kept[min(n, 16)], fit, None, None, None, donor=False))
        _, _, p = E.research_episode(None, s, FO.Budget(lots), torch.Generator("cuda").manual_seed(seed), fork, policy=PA.Parts(lib, memory, steps, chance))
        fork(stops[-1], p)
        print_("   ", tag.ljust(26), "age", age, round(time.time() - t0), "s") if quiet else print_("   ", tag.ljust(26), "age", age, {w: [round(float(L[tag, age, w, n].mean()), 3) for n in stops] for w in ("one", "one from 16", "bundle", "belief")}, round(time.time() - t0), "s")

    book = Library(M, owner, seed=seed)
    books, far = {w: book.copy() for w in ("used", "reread", "swapped", "direct")}, {}
    distance = lambda w, t: far.__setitem__((w, t), books[w].error(op) if w != "stored" else book.error(op))
    distance("stored", 0)
    print_("ideas a life", round(float((M.n > 0).sum(1).float().mean()), 2), "distance of the parts", "-" if quiet else round(float(far["stored", 0].nanmean()), 3))
    examine("stored", 0, book.memory(st)), examine("stored", 0, book.memory(st), True)
    if kind == "waves":
        ops = I.Waves(2 * S, torch.Generator("cuda").manual_seed(seed))
        examine("exact", 0, (F.packed(ops, torch.arange(2 * S, device="cuda").view(S, 2))[:, :, None].expand(-1, -1, 128, -1), torch.ones(S, 2, device="cuda")))
    for t in range(1, T + 1):
        fields, H = problem(seed + 1000 * t + 5)
        s = CO.Shop(**fields)
        _, _, p = E.research_episode(None, s, FO.Budget(lots), torch.Generator("cuda").manual_seed(seed + t), None, policy=PA.Parts(lib, books["used"].memory(st), steps))
        same = books["used"].twin() if t == 1 else None
        _, m, place, ideas = books["used"].learn(p, s, s._heard)
        if same is not None:
            same.learn(p, s, s._heard)
            assert torch.equal(same.V, books["used"].V), "not restored"
        U = copy.copy(books["used"].last)
        U.y = H.twin[st[:, None], s.rows]
        books["swapped"].n = books["used"].n.clone()
        books["swapped"].read((U,)), books["reread"].read()
        direct(books["direct"], op, S, t, sum(lots), seed + 1000 * t + 9)
        own = books["used"].owner
        note["used", t] = dict(taken=round(float((m > .5).float().mean()), 3), right=round(float(((place == H.place).all(1) & (own.gather(1, ideas) == H.ideas).all(1))[m > .5].float().mean()), 3))
        for w in books:
            distance(w, t)
        print_("  problem", t, round(time.time() - t0), "s") if quiet else print_("  problem", t, note["used", t], "distance of the parts", {w: round(float(far[w, t].nanmean()), 3) for w in books}, round(time.time() - t0), "s")
        if t in ages:
            examine("used", t, books["used"].memory(st)), examine("used, first counts", t, books["used"].memory(st, book.n)), examine("direct", t, books["direct"].memory(st, book.n))
            if t == max(a for a in ages if a <= T):
                examine("reread", t, books["reread"].memory(st)), examine("reread, later counts", t, books["reread"].memory(st, books["used"].n)), examine("swapped", t, books["swapped"].memory(st, book.n)), examine("used", t, books["used"].memory(st), True)
    torch.save(dict(L={k: v.cpu() for k, v in L.items()}, far={k: v.cpu() for k, v in far.items()}, note=note, seconds=round(time.time() - t0)), f"{RD.RUNS}/v3_life_{name}_part.pt")
    if not quiet:
        table(name, [name], kw)
    print_("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")


def table(name, parts, kw):
    """All parts together, streams are the units"""
    print_, P = (lambda *a: print(*a, flush=True)), [torch.load(f"{RD.RUNS}/v3_life_{q}_part.pt", weights_only=False) for q in parts]
    L, far = ({k: torch.cat([q[n][k] for q in P]) for k in P[0][n]} for n in ("L", "far"))
    ages, stops = sorted({k[1] for k in L}), sorted({k[3] for k in L})
    for k in dict.fromkeys((k[0], k[1]) for k in L):
        print_("   ", k[0].ljust(26), "age", k[1], {w: [round(float(L[(*k, w, n)].mean()), 3) for n in stops] for w in ("one", "one from 16", "bundle", "belief")})
    print_("    distance of the parts", {w: [round(float(far[w, t].nanmean()), 3) for t in sorted(k[1] for k in far if k[0] == w)] for w in dict.fromkeys(k[0] for k in far)})
    T, V, over, last = max(ages), "used, first counts", {}, max(ages)
    for w in ("one", "one from 16", "bundle", "belief"):
        for a, b in [((V, last), ("reread", last)), ((V, last), ("swapped", last)), ((V, last), ("stored", 0)), (("used", last), ("stored", 0)), (("used", last), (V, last)), (("reread, later counts", last), ("reread", last)), (("reread", last), ("stored", 0)), ((V, last), ("direct", last)),
                     (("direct", last), ("stored", 0)), (("exact", 0), (V, last)), (("exact", 0), ("stored", 0)), (("never met: used", last), ("never met: stored", 0))] + [((V, y), (V, x)) for x, y in zip(ages[1:], ages[2:]) if y <= T]:
            if (*a, w, stops[0]) in L and (*b, w, stops[0]) in L:
                over[f"{w}: {a[0]} at {a[1]} over {b[0]} at {b[1]}"] = {n: evidence.pair(L[*b, w, n], L[*a, w, n], 16) for n in stops}
    for w in ("used", "direct", "swapped", "reread"):
        over[f"distance of the parts: {w} at {last} under stored"] = evidence.pair(torch.nan_to_num(far["stored", 0]).mean(1), torch.where(far["stored", 0].isnan(), 0., torch.nan_to_num(far[w, last])).mean(1), 16)
    for k, v in over.items():
        print_("    ", k.ljust(60), v)
    note = {f"{i}: {k[0]} / {k[1]}": v for i, q in enumerate(P) for k, v in q["note"].items()}
    RD.save(f"v3_life_{name}", dict(what="parts revised by use", settings=kw, parts=parts, ages=ages, loss={" / ".join(map(str, k)): round(float(v.mean()), 4) for k, v in L.items()}, over=over, notes=note,
                                    distance={" / ".join(map(str, k)): round(float(v.nanmean()), 4) for k, v in far.items()}, by_life={" / ".join(map(str, k)): [round(float(z), 5) for z in v] for k, v in L.items()}, seconds=[q["seconds"] for q in P], complete=True))


if __name__ == "__main__":
    if sys.argv[1] == "join":                                                                # python life.py join NAME PART PART ...
        table(sys.argv[2], sys.argv[3:], {})
    else:
        main(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]))
