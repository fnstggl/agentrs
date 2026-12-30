"""Round 47: can a reader learn from its OWN paid labels what KIND of operation occurs, and then need fewer labels for a new one? python family.py room NAME [problems=256 seed=7800 gb=5]
Operations of a family that the reader does not know. Nothing returns: every problem has an operation of its own. What can pass from problem to problem is the family alone.
  plates     the larger or the smaller of two random planes          bends    a random polynomial of degree two in turned inputs, squashed           gates   one plane where a soft half-plane is on, another where it is off
ROOM, practice: list readers (65,536 functions, one decoder), chance rows, loss of 256 questions after 8, 24, 48 labels: the generic list (waves), the list of the true family, the lists of the two other families, the truth."""
import math
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, forge as FO, inventor as I, kinds as KI, prior as PR, records as RD, tables as TB
import evidence
import ordinary as O
import refined as F

FAMILIES, N, TRUST, AT = ("plates", "bends", "gates"), 65536, .85, (8, 24, 48)


class Family:
    """n operations; call with x [n, rows, 2]; mean 0 and spread 1 on normal inputs"""

    def __init__(self, name, n, g, sample=2048):
        r = lambda *s: torch.randn(*s, device="cuda", generator=g)
        self.name, self.a, self.b, self.c, self.t, self.sign = name, r(n, 2, 2), r(n, 2) * .7, r(n, 5), torch.rand(n, 1, device="cuda", generator=g), torch.where(torch.rand(n, 1, device="cuda", generator=g) < .5, -1., 1.)
        self.m, self.s, out = 0., 1., []
        z = r(1, sample, 2)
        for i in torch.arange(n, device="cuda").split(8192):
            v = self.raw(z.expand(len(i), -1, -1), i)
            out.append(torch.stack([v.mean(1), v.std(1)], 1))
        o = torch.cat(out)
        self.m, self.s = o[:, :1], o[:, 1:].clamp(min=.05)

    def raw(self, x, i):
        p = x @ self.a[i].transpose(1, 2) + self.b[i][:, None]                               # two planes [n, rows, 2]
        c, u, v = self.c[i][:, :, None], p[..., 0], p[..., 1]
        if self.name == "plates":
            return self.sign[i] * torch.maximum(u, v)
        if self.name == "bends":
            return torch.tanh((c[:, 0] * u * v + c[:, 1] * (u ** 2 - 1) * .7 + c[:, 2] * v) * (.4 + self.t[i]))
        on = torch.sigmoid((x * self.c[i][:, None, :2]).sum(2) * 3 + self.c[i][:, 2:3])
        return on * u + (1 - on) * v

    def __call__(self, x, i=None):
        i = torch.arange(len(x), device="cuda") if i is None else i
        return ((self.raw(x, i) - self.m[i]) / self.s[i]).clamp(-4, 4)


DRAWN = {}
number = lambda f: FAMILIES.index(f) if f in FAMILIES else 10 + (99 if f.endswith("mixed") else int(f.split(".")[1]))


def drawn(name, n, g):
    """``name``: one of my three families, or "salt.number": a kind drawn as the CPU worker draws them; "salt.mixed": every operation of another one of 512 kinds"""
    if name in FAMILIES:
        return Family(name, n, g)
    salt, k = name.split(".")
    if k == "mixed":
        kinds, of = DRAWN.get((salt, k)) or DRAWN.setdefault((salt, k), KI.draw(int(salt) + 500, 128)), torch.randint(128, (n,), device="cuda", generator=g)
        parts = [((of == j).nonzero()[:, 0], kinds[j].operations(int((of == j).sum()), g)) for j in of.unique().tolist()]

        def f(x):
            u = torch.zeros(x.shape[:2], device="cuda")
            for i, o in parts:
                u[i] = o(x[i])
            return u
        return f
    if (salt, "kinds") not in DRAWN or len(DRAWN[salt, "kinds"]) <= int(k):
        DRAWN[salt, "kinds"] = KI.draw(int(salt), max(12, int(k) + 1))
    return DRAWN[salt, "kinds"][int(k)].operations(n, g)


@torch.no_grad()
def world(B, name, seed, M=48, Q=256, donors=None):
    """B problems: rows, curves of the readout over the missing value, labels, questions"""
    g, need, out, at = torch.Generator("cuda").manual_seed(seed), torch.arange(B, device="cuda"), [None] * B, 0
    R, n = I.readouts(256 * math.ceil(3 * B / 256), seed + 1) if donors is None else donors, M + Q
    while len(need):
        i = torch.arange(at, at + len(need), device="cuda") if donors is None else torch.randint(len(R["k"]), (len(need),), device="cuda", generator=g)      # a pool of donors for a long history: they come again, operations never
        assert donors is not None or at + len(need) <= len(R["k"]), "too few donors"
        at += len(need)
        d, x = {k: v[i] for k, v in R.items()}, torch.randn(len(need), n, 4, device="cuda", generator=g)
        u, v = drawn(name, len(need), g)(x[..., :2]), I.Waves(len(need), g)(x[..., 2:])
        y = I.truth(d, torch.stack([u, v], 2))
        ok = (y != I.truth(d, torch.stack([u[:, torch.randperm(n, device="cuda", generator=g)], v], 2))).float().mean(1) > .15
        cu = I.curves(d["table"], v)
        for j in ok.nonzero()[:, 0].tolist():
            out[int(need[j])] = (x[j, :, :2].clone(), cu[j].half(), y[j].clone(), d["k"][j], u[j].clone())
        need = need[~ok]
    x, cu, y, k, u = (torch.stack([o[q] for o in out]) for q in range(5))
    return SimpleNamespace(x=x[:, :M], curves=cu[:, :M].float(), y=y[:, :M], z=x[:, M:], asked=cu[:, M:].float(), asked_y=y[:, M:], k=k, u=u[:, M:])


def says(u, curves, k, y):
    """log probabilities of labels: u [B, K, n], curves [B, n, C, BINS]"""
    return I.decode(u, curves.float(), k).gather(3, y[:, None, :, None].expand(-1, u.shape[1], -1, 1))[..., 0]


def cut(D, i):
    return SimpleNamespace(**{k: v[i] for k, v in vars(D).items()})


@torch.no_grad()
def examined(prior, D, seed=0, part=64, **more):
    """The near-exact reader with a prior -> {labels: loss of every problem}"""
    out = {}
    for m in AT:
        l = []
        for i in torch.arange(len(D.k), device="cuda").split(part):
            d, g = cut(D, i), torch.Generator("cuda").manual_seed(seed + int(i[0]))
            e, _ = PR.read(prior, d, m, says, F.slices, g, **more)
            l.append(PR.forecast(prior, e, d.z, d.asked, d.k, d.asked_y, says))
        out[m] = torch.cat(l)
    return out


class Table:
    """A list of functions as tables on the grid; read between its points"""

    def __init__(self, name, seed=4400):
        g, G = torch.Generator("cuda").manual_seed(seed), FO.grid()
        if name == "waves":
            lib = O.Lib(N, torch.Generator("cuda").manual_seed(4300))
            self.t = torch.cat([lib.every(G, i)[0].half() for i in torch.arange(N, device="cuda").split(2048)])
        else:
            f = drawn(name, N, g)                                                            # my families and drawn kinds: the ceiling, somebody who knows the kind
            self.t = torch.cat([f(G.expand(len(i), -1, -1), i).half() for i in torch.arange(N, device="cuda").split(2048)])

    def at(self, h, x):
        """Functions h [m] or [B, m] at x [B, n, 2] -> [B, m, n]"""
        z = (x.clamp(-4, 4) + 4) * 8
        i = z.long().clamp(max=63)
        f, c = z - i, i[..., 0] * 65 + i[..., 1]
        h = h[None].expand(len(x), -1) if h.ndim == 1 else h
        pick = lambda c: self.t[h[:, :, None], c[:, None]].float()
        a, b = f[:, None, :, 0], f[:, None, :, 1]
        return (1 - a) * (1 - b) * pick(c) + a * (1 - b) * pick(c + 65) + (1 - a) * b * pick(c + 1) + a * b * pick(c + 66)


@torch.no_grad()
def listed(D, T, trust=TRUST, part=32, top=1024):
    """-> {labels: loss of every problem}"""
    out = {m: [] for m in AT}
    for i in torch.arange(len(D.k), device="cuda").split(part):
        x, cu, y, k, z, q, a = (getattr(D, n)[i] for n in ("x", "curves", "y", "k", "z", "asked", "asked_y"))
        l = torch.cat([I.decode(T.at(h, x), cu, k).gather(3, y[:, None, :, None].expand(-1, len(h), -1, 1))[..., 0] for h in torch.arange(N, device="cuda").split(1024)], 1)      # [b, N, 48]
        for m in AT:
            w, h = torch.log_softmax(trust * l[:, :, :m].sum(2), 1).topk(top, 1)
            w, tot = torch.log_softmax(w, 1), None
            for s in torch.arange(top, device="cuda").split(128):
                v = torch.logsumexp(I.decode(T.at(h[:, s], z), q, k).gather(3, a[:, None, :, None].expand(-1, len(s), -1, 1))[..., 0] + w[:, s, None], 1)
                tot = v if tot is None else torch.logaddexp(tot, v)
            out[m].append(-tot.mean(1))
    return {m: torch.cat(v) for m, v in out.items()}


@torch.no_grad()
def known(D, T, at=(0,) + AT, seed=0, part=32, draws=2048):
    """The kind known exactly: all 65,536 of its operations weighed by the labels as they are, 2,048 drawn by weight for the forecast. (``listed`` keeps the likeliest 1,024 and trusts labels by .85: after few labels that is a lucky tail, no ceiling)"""
    from swm2.v3gpu import span as SP
    out = {m: [] for m in at}
    for i in torch.arange(len(D.k), device="cuda").split(part):
        x, cu, y, k, z, q, a = (getattr(D, n)[i] for n in ("x", "curves", "y", "k", "z", "asked", "asked_y"))
        c, cq, g = SP.heard(cu, k, y), SP.heard(q, k, a), torch.Generator("cuda").manual_seed(seed + int(i[0]))
        l = torch.cat([SP.fits(T.at(h, x), c).clamp(min=1e-6).log() for h in torch.arange(N, device="cuda").split(1024)], 1)
        for m in at:
            h = torch.multinomial(torch.softmax(l[:, :, :m].sum(2), 1), draws, replacement=True, generator=g)
            out[m].append(-(sum(SP.fits(T.at(h[:, s], z), cq).sum(1) for s in torch.arange(draws, device="cuda").split(256)) / draws).clamp(min=1e-6).log().mean(1))
    return {m: torch.cat(v) for m, v in out.items()}


if __name__ == "__main__" and sys.argv[1] == "room":
    contract.check()
    name, kw, t0, res = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time(), {}
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    B, seed = int(kw.get("problems", 256)), int(kw.get("seed", 7800))
    lists = {n: Table(n) for n in ("waves", *FAMILIES)}
    print("lists", round(time.time() - t0), "s", flush=True)
    for f in FAMILIES:
        D = world(B, f, seed + 10 * FAMILIES.index(f))
        true = -O.true(I.decode(D.u[:, None], D.asked, D.k), D.asked_y)[:, 0].mean(1)
        L = {n: listed(D, T) for n, T in lists.items()}
        res[f] = dict(true=round(float(true.mean()), 4), loss={n: {m: round(float(v.mean()), 4) for m, v in q.items()} for n, q in L.items()}, family_over_waves={m: evidence.pair(L["waves"][m], L[f][m], 16) for m in AT},
                      wrong_families_over_waves={n: {m: evidence.pair(L["waves"][m], L[n][m], 16) for m in AT} for n in FAMILIES if n != f})
        print(f, res[f], round(time.time() - t0), "s", flush=True)
    RD.save(f"v3_family_{name}", dict(what="room for knowing the family, practice", problems=B, seed=seed, results=res, complete=True))

if __name__ == "__main__" and sys.argv[1] == "learn":                                       # practice: what does experience of H problems with 24 labels each give on new operations of the same family?
    contract.check()
    name, kw, t0, res = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time(), {}
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    seed, its = int(kw.get("seed", 7900)), int(kw.get("its", 2000))
    pool = I.readouts(int(kw.get("donors", 1024)), seed + 1)
    test = I.readouts(768, seed + 2)
    learned, worlds = {}, {}
    print("donors", round(time.time() - t0), "s", flush=True)
    for f in kw.get("families", "bends,plates").split(","):
        D = world(256, f, seed + 100 + number(f), donors=test)
        L = {"no experience": examined(PR.Prior(F.values).cuda(), D)}
        res[f] = {"no experience": {m: round(float(v.mean()), 4) for m, v in L["no experience"].items()}}
        print(f, "no experience", res[f], round(time.time() - t0), "s", flush=True)
        for H in (int(h) for h in kw.get("H", "256,1024").split(",")):
            past = world(H, f, seed + 200 + number(f), M=24, Q=1, donors=pool)
            for thin in {"1": (False, True), "0": (False,), "only": (True,)}[kw.get("thin", "1")]:
                torch.manual_seed(0)
                p = PR.Prior(F.values, thin).cuda()
                p, note = PR.practise(p, past, says, F.slices, its=its if not thin else its // 4, lr=1e-3 if not thin else 1e-2, cut=cut)
                n = f"{H} problems" + ", thin" * thin
                L[n] = examined(p, D)
                res[f][n] = dict(loss={m: round(float(v.mean()), 4) for m, v in L[n].items()}, over_none={m: evidence.pair(L["no experience"][m], L[n][m], 16) for m in AT}, **note)
                print(f, n, {k: v for k, v in res[f][n].items() if k != "book"}, note["book"][::max(1, len(note["book"]) // 8)], round(time.time() - t0), "s", flush=True)
                torch.save(p.state_dict(), f"{RD.RUNS}/v3_family_{name}_{f}_{H}{'_thin' * thin}.pt")
                learned[f, n] = p
        worlds[f] = D, L["no experience"]
    if kw.get("cross") == "1":                                                               # what was learned from one family, on the others
        for (f, n), p in learned.items():
            for q, (D, none) in worlds.items():
                if q != f:
                    l = examined(p, D)
                    res[q][f"{n} of {f}"] = dict(loss={m: round(float(v.mean()), 4) for m, v in l.items()}, over_none={m: evidence.pair(none[m], l[m], 16) for m in AT})
                    print(q, f"with {n} of {f}", res[q][f"{n} of {f}"], flush=True)
    RD.save(f"v3_family_{name}", dict(what="a family learned from own labels, practice", seed=seed, results=res, complete=True))


# ---- the trained investigator goes on practising on its OWN paid labels: every prefix forecasts labels it has not heard yet (contract, CPU 7). No value of an operation, no simulator of the family ----
def own_batch(D, i, g, heard=16):
    """Past problems i, their paid rows in random order: ``heard`` are bought by chance, the others are the questions"""
    n = D.y.shape[1]
    p, r = torch.rand(len(i), n, device="cuda", generator=g).argsort(1), i[:, None]
    a, b = p[:, :heard], p[:, heard:]
    return SimpleNamespace(x=D.x[r, a], curves=D.curves[r, a].float(), y=D.y[r, a], z=D.x[r, b], asked=D.curves[r, b].float(), asked_y=D.y[r, b], k=D.k[i])


@torch.no_grad()
def answers(net, D, m, part=64, depth=2, S=32, seed=0):
    """The net on the first rows of every problem -> log probability of the true label [problems, questions] after every m, the decoder everybody uses"""
    lots = [b - a for a, b in zip((0, 4, 8, 16, 24, 32), (4, 8, 16, 24, 32, 48)) if b <= max(m)]
    stops, out = [sum(lots[:t]) for t in range(len(lots) + 1)], {q: [] for q in m}
    for i in torch.arange(len(D.k), device="cuda").split(part):
        d, g = cut(D, i), torch.Generator("cuda").manual_seed(seed + int(i[0]))
        o, _, _, _ = I.episode(net, d, lots=lots, choose="chance", depth=depth, S=16, g=g, given=torch.arange(max(m), device="cuda").expand(len(i), -1), shared=True)
        z = I.draws(len(i), net.K, S, "cuda", g)
        for q in m:
            f, w = o[stops.index(q)]
            out[q].append(I.scores(f, w, d, z, shared=True).float())
    return {q: torch.cat(v) for q, v in out.items()}


def practised(net, past, R, steps, seed=0, B=64, lr=1e-4, simulated=.5, check=250, log=print):
    """Half of every batch is the generic simulator as before (nobody forgets), half are past problems. The net with the best forecasts on held-out past problems stays"""
    import copy
    g, H, t0, best, book = torch.Generator("cuda"), len(past.k), time.time(), None, []
    held = torch.arange(H, device="cuda") % 10 == 0
    own, off = (~held).nonzero()[:, 0], held.nonzero()[:, 0][:512]
    o = torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.dim() > 1], weight_decay=.01), dict(params=[p for p in net.parameters() if p.dim() < 2], weight_decay=0.)], lr=lr, betas=(.9, .98), fused=True)

    def look(it):
        nonlocal best
        net.eval()
        l = float(torch.stack([-answers(net, own_batch(past, off, g.manual_seed(5 + q)), (8, 16))[a].mean() for q in range(3) for a in (8, 16)]).mean())
        net.train()
        book.append((it, round(l, 4), round(time.time() - t0)))
        if best is None or l < best[0]:
            best = (l, it, copy.deepcopy(net.state_dict()))
    look(0)
    for it in range(steps):
        g.manual_seed(seed * 1000003 + it)
        for q in o.param_groups:
            q["lr"] = lr * min(1, (it + 1) / 100) * (.05 + .95 * .5 * (1 + math.cos(math.pi * it / steps)))
        D, m = own_batch(past, own[torch.randint(len(own), (B,), device="cuda", generator=g)], g), round(B * simulated)
        out, _, _, _ = I.episode(net, D, lots=(4, 4, 8), choose="chance", depth=1 + it % 3, S=4, g=g, light=False)
        z = I.draws(B, net.K, 8, "cuda", g)
        l = torch.stack([torch.stack([v.mean() for v in I.scores(a, w, D, z, values=torch.zeros_like(D.asked_y, dtype=torch.float))[:2]]) for a, w in out])
        weight = torch.tensor([.3, 1., 1., 2.], device="cuda")
        ((l * torch.tensor([.5, 1.], device="cuda")).sum(1) * weight).sum().div(weight.sum()).backward()
        if m:                                                                                # the simulator's part, with its true values as in the first practice
            D = I.practice(R, m, g)
            out, _, _, _ = I.episode(net, D, choose="chance", depth=1 + it % 3, S=4, g=g, light=False)
            z = I.draws(m, net.K, 8, "cuda", g)
            l = torch.stack([torch.stack([v.mean() for v in I.scores(a, w, D, z, values=D.value)]) for a, w in out])
            (simulated * (l * torch.tensor([.5, 1., .3], device="cuda")).sum(1).mean()).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        o.step(), o.zero_grad()
        if it % check == check - 1:
            look(it + 1)
    net.load_state_dict(best[2])
    return net.eval(), dict(kept=best[1], held_out=best[0], book=book)


if __name__ == "__main__" and sys.argv[1] == "tune":
    contract.check()
    name, kw, t0, res = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time(), {}
    print("card", RD.cap(float(kw.get("gb", 9))), "GB", flush=True)
    seed, steps = int(kw.get("seed", 7900)), int(kw.get("steps", 2000))
    pool, test = I.readouts(int(kw.get("donors", 1024)), seed + 1), I.readouts(768, seed + 2)
    first = torch.load(f"{RD.RUNS}/v3_invent_{kw.get('net', 'in43')}.pt", weights_only=False)
    print("donors", round(time.time() - t0), "s", flush=True)
    for f in kw.get("families", "bends").split(","):
        D = world(256, f, seed + 100 + number(f), donors=test)
        exact = examined(PR.Prior(F.values, thin=True).cuda(), D)
        L, res[f] = {"near-exact, generic": exact, "list of the true family": listed(D, Table(f))}, {}

        def net():
            n = I.Inventor(**first["cfg"]).cuda().eval()
            n.load_state_dict(first["m"])
            return n
        L["net before"] = {m: -v.mean(1) for m, v in answers(net(), D, AT).items()}
        for H in (int(h) for h in kw.get("H", "1024").split(",")):
            of = kw.get("past", f)                                                           # control: the experience of another family
            past = world(H, of, seed + 200 + number(of), M=24, Q=1, donors=pool)
            n, note = practised(net(), past, pool, steps, B=int(kw.get("B", 64)), lr=float(kw.get("lr", 1e-4)), simulated=float(kw.get("sim", .5)))
            L[f"net after {H}"] = {m: -v.mean(1) for m, v in answers(n, D, AT).items()}
            res[f][f"practice {H}"] = note
            print(f, H, note, round(time.time() - t0), "s", flush=True)
            torch.save(dict(m=n.state_dict(), cfg=first["cfg"]), f"{RD.RUNS}/v3_family_{name}_{f}_{H}_net.pt")
        for a, l in L.items():
            res[f][a] = dict(loss={m: round(float(v.mean()), 4) for m, v in l.items()}, over_exact={m: evidence.pair(exact[m], v, 16) for m, v in l.items()}, over_before={m: evidence.pair(L["net before"][m], v, 16) for m, v in l.items()})
            print(f, a.ljust(26), res[f][a], flush=True)
    RD.save(f"v3_family_{name}", dict(what="the trained investigator practises on its own labels", seed=seed, results=res, complete=True))


if __name__ == "__main__" and sys.argv[1] == "span":                                        # the ordinary rival: mean and full covariance learned from the same labels
    contract.check()
    from swm2.v3gpu import span as SP
    name, kw, t0, res = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time(), {}
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    seed, at_, near = int(kw.get("seed", 7900)), (0,) + AT, kw.get("near", "1") == "1"
    pool, test = I.readouts(int(kw.get("donors", 1024)), seed + 1), I.readouts(768, seed + 2)
    more = dict(rounds=int(kw.get("rounds", 200)), weight=float(kw.get("weight", 4)), over=float(kw.get("over", 1.8)))
    for f in kw.get("families", "plates,bends,gates").split(","):
        D, M = world(256, f, seed + 100 + number(f), donors=test), SP.Span(D=int(kw.get("D", 192)), lengths=tuple(float(q) for q in kw.get("len", "0.5:1:2").split(":")))
        L = {"smooth field, no experience": {m: -SP.read(M, D, m).mean(1) for m in at_}}
        if near:
            L["near-exact, generic"] = examined(PR.Prior(F.values, thin=True).cuda(), D)
        for of in (f, *([f.split(".")[0] + ".mixed"] if "." in f else [])):
            for H in (int(h) for h in kw.get("H", "64,256,1024,4096").split(",")):
                past = world(H, of, seed + 200 + number(of), M=24, Q=1, donors=pool)
                n, note = SP.practise(M, past, cut, **more)
                L[f"full covariance, {H} problems" + " of mixed kinds" * (of != f)] = {m: -SP.read(n, D, m).mean(1) for m in at_}
                if near and H == int(kw.get("H", "4096").split(",")[-1]):
                    p, _ = PR.practise(PR.Prior(F.values, True).cuda(), past, says, F.slices, its=750, lr=1e-2, cut=cut)
                    L[f"near-exact, sizes from {H} problems" + " of mixed kinds" * (of != f)] = examined(p, D)
        res[f] = {}
        for a, l in L.items():
            res[f][a] = dict(loss={m: round(float(v.mean()), 4) for m, v in l.items()}, by_problem={m: [round(float(q), 5) for q in v] for m, v in l.items()})
            print(f, a.ljust(50), res[f][a]["loss"], round(time.time() - t0), "s", flush=True)
    RD.save(f"v3_family_{name}", dict(what="ordinary empirical Bayes, practice", seed=seed, results=res, complete=True))


if __name__ == "__main__" and sys.argv[1] == "sort":                                        # one unmarked stream of several kinds: are the kinds found, and does the routing by a few labels carry the gain?
    contract.check()
    from swm2.v3gpu import kindsof as KO, span as SP
    name, kw, t0 = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    seed, salt, n, G = int(kw["seed"]), kw.get("salt", "2"), int(kw.get("n", 8)), int(kw.get("G", 12))
    H, at_ = int(kw.get("H", 4096)), (0, 8, 16, 32)
    pool, test = I.readouts(1024, seed + 1), I.readouts(768, seed + 2)
    join = lambda some: type(some[0])(**{k: torch.cat([getattr(D, k) for D in some]) for k in vars(some[0])})
    past = join([world(H // n, f"{salt}.{k}", seed + 200 + k, M=24, Q=1, donors=pool) for k in range(n)])
    mix = torch.randperm(H, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    past, truth = cut(past, mix), (torch.arange(H, device="cuda") // (H // n))[mix]           # shuffled; ``truth`` is the host's
    new = {"recurring": join([world(32, f"{salt}.{k}", seed + 300 + k, donors=test) for k in range(n)]), "absent": join([world(32, f"{salt}.{k}", seed + 300 + k, donors=test) for k in range(n, n + 4)])}
    print("worlds", round(time.time() - t0), "s", flush=True)
    base = SP.Span()
    pooled, note = SP.practise(base, past, cut)
    print("pooled", note["held_out"], note["seconds"], "s", flush=True)
    M, note2, R = KO.sorted_out(pooled if kw.get("from", "pooled") == "pooled" else base, past, cut, G=G, rounds=int(kw.get("rounds", 60)), start=kw.get("start", "founders"), over=float(kw.get("over", 1.8)), weight=float(kw.get("weight", 8)), heat=(float(kw.get("heat", .5)), 1.), say=lambda *a: print("   ", *a, flush=True))
    ari = lambda a, b: (lambda c: float(((c.float().square().sum() - c.sum()) / 2) / ((c.sum(1).square().sum() + c.sum(0).square().sum()) / 2 - c.sum()).clamp(min=1) * 2))(torch.zeros(G, n, device="cuda").index_put_((a, b), torch.ones(len(a), device="cuda"), accumulate=True))
    own = truth[(torch.arange(H, device="cuda") % 10 != 0)] if len(R) != H else truth
    print("sorted", {k: v for k, v in note2.items() if k != "book"}, "agreement of pairs with the true kinds", round(ari(R.argmax(1), own), 3), flush=True)
    told = [SP.practise(base, cut(past, (truth == k).nonzero()[:, 0]), cut)[0] for k in range(n)]
    print("told", round(time.time() - t0), "s", flush=True)
    L, T_ = {}, KO.Kinds(base, n)                                                            # the kinds learned with the host's marks; only the routing is left to the labels
    T_.m, T_.L = torch.stack([q.m for q in told]), torch.stack([q.L for q in told])
    P_ = cut(past, torch.arange(min(H, 2048), device="cuda"))
    right = {m: round(float((KO.odds(T_, base.see(P_.x[:, :m]), SP.heard(P_.curves[:, :m], P_.k, P_.y[:, :m])).argmax(1) == truth[:len(P_.k)]).float().mean()), 3) for m in (8, 16, 24)}
    print("routing of past problems to the told kinds, right after 8, 16, 24 labels", right, "chance", round(1 / n, 3), flush=True)
    for part, D in new.items():
        for m in at_:
            if part == "recurring":
                L[part, "told kinds, inferred routing", m] = -KO.read(T_, D, m).mean(1)
            F_, c = M.base.see(D.x[:, :m]), SP.heard(D.curves[:, :m], D.k, D.y[:, :m]) if m else None
            w = KO.odds(M, F_, c)
            far = torch.arange(len(w), device="cuda").roll(32 + 7)                           # the routing of a problem of another kind
            for arm, l in (("generic", SP.read(base, D, m)), ("pooled", SP.read(pooled, D, m)), ("sorted", KO.read(M, D, m, w=w)), ("sorted, crossed routing", KO.read(M, D, m, w=w[far])), ("sorted, blind routing", KO.read(M, D, m, w=M.share.expand(len(w), -1)))):
                L[part, arm, m] = -l.mean(1)
            if part == "recurring":
                L[part, "told the kind", m] = -torch.cat([SP.read(told[k], cut(D, torch.arange(32 * k, 32 * k + 32, device="cuda")), m) for k in range(n)]).mean(1)
        for arm in dict.fromkeys(k[1] for k in L if k[0] == part):
            print("  ", part, arm.ljust(26), {m: round(float(L[part, arm, m].mean()), 4) for m in at_}, flush=True)
    over = {f"{part}: {a} over {b}": {m: evidence.pair(L[part, b, m], L[part, a, m], n if part == "recurring" else 4) for m in at_} for part in new for a, b in (("sorted", "pooled"), ("sorted", "sorted, crossed routing"), ("sorted", "sorted, blind routing"), ("pooled", "generic"), ("told the kind", "sorted"), ("told kinds, inferred routing", "pooled")) if (part, a, 0) in L}
    for k, v in over.items():
        print("     ", k.ljust(50), v, flush=True)
    RD.save(f"v3_family_{name}", dict(what="kinds found in an unmarked stream, practice", seed=seed, salt=salt, kinds=n, G=G, H=H, sorted=note2, pooled=note, routed_rightly=right, loss={" / ".join(map(str, k)): round(float(v.mean()), 4) for k, v in L.items()}, over=over, by_problem={" / ".join(map(str, k)): [round(float(q), 5) for q in v] for k, v in L.items()}, complete=True))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")


if __name__ == "__main__" and sys.argv[1] == "make":                                        # round 51: a kind held as a way of making operations, against the covariance of the same past
    contract.check()
    from swm2.v3gpu import maker as MK, span as SP
    name, kw, t0, res = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time(), {}
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    seed, at_, salt, of_ = int(kw.get("seed", 7900)), (0,) + AT, kw.get("salt", "1"), kw.get("past", "own,mixed").split(",")
    pool, test = I.readouts(int(kw.get("donors", 1024)), seed + 1), I.readouts(768, seed + 2)
    made = {}                                                                                # what was learned from a past that is not the kind's own serves every kind
    how = dict(its=int(kw.get("its", 3000)), codes=int(kw.get("codes", 2048)), K=int(kw.get("K", 32)), batch=int(kw.get("batch", 64)), lr=float(kw.get("lr", 3e-3)))
    for f in kw.get("families", ",".join(f"{salt}.{k}" for k in range(4))).split(","):
        D, L, notes = world(int(kw.get("problems", 128)), f, seed + 100 + number(f), donors=test), {}, {}
        L["smooth field, no experience"] = {m: -SP.read(SP.Span(), D, m).mean(1) for m in at_}
        if kw.get("ceiling", "1") == "1":
            L["the kind known: 65,536 of its operations"] = known(D, Table(f))
        for of in of_:
            of = f if of == "own" else f"{f.split('.')[0]}.{of}"
            for H in (int(h) for h in kw.get("H", "1024").split(",")):
                word = f"{H} problems" + f" of {of}" * (of != f)
                if (of, H) not in made:
                    past = world(H, of, seed + 200 + number(of), M=24, Q=1, donors=pool)
                    n, note0 = SP.practise(SP.Span(), past, cut) if kw.get("span", "1") == "1" else (None, None)
                    torch.manual_seed(int(kw.get("init", 0)))
                    M = MK.Maker(z=int(kw.get("z", 8)), wide=int(kw.get("wide", 96)), layers=int(kw.get("layers", 3)), deep=int(kw.get("deep", 0)), rest=int(kw.get("rest", 0))).cuda()
                    M, note = MK.practise(M, past, cut, log=(lambda b: print("      ", b, flush=True)) if kw.get("say") == "1" else None, **how)
                    torch.save(dict(m=M.state_dict(), how=dict(z=M.z - M.rest, wide=M.wide, layers=M.layers, deep=int(kw.get("deep", 0)), rest=M.rest), note=note), f"{RD.RUNS}/v3_family_{name}_{f}_{H}_{of}.pt")
                    print("     covariance", note0 and note0["held_out"], "maker", {k: v for k, v in note.items() if k != "book"}, note["book"][::max(1, len(note["book"]) // 8)], flush=True)
                    if of != f:
                        made[of, H] = M, note, n
                else:
                    M, note, n = made[of, H]
                if n is not None:
                    L[f"covariance, {word}"] = {m: -SP.read(n, D, m).mean(1) for m in at_}
                L[f"maker, {word}"], notes[word] = MK.examined(M, D, at_, cut), note
                if int(kw.get("starts", 1)) > 1 and of == f:
                    some = [M]
                    for t in range(1, int(kw["starts"])):
                        torch.manual_seed(t)
                        N_, note = MK.practise(MK.Maker(z=int(kw.get("z", 8)), wide=int(kw.get("wide", 96)), layers=int(kw.get("layers", 3)), deep=int(kw.get("deep", 0)), rest=int(kw.get("rest", 0))).cuda(), past, cut, seed=t, **how)
                        some.append(N_)
                        L[f"maker, {word}, start {t}"], notes[f"{word}, start {t}"] = MK.examined(N_, D, at_, cut), note
                    L[f"makers from {len(some)} starts, {word}"] = MK.together(some, D, at_, cut)
        res[f] = dict(notes=notes)
        for a, l in L.items():
            res[f][a] = dict(loss={m: round(float(v.mean()), 4) for m, v in l.items()}, by_problem={m: [round(float(q), 5) for q in v] for m, v in l.items()})
            print(f, a.ljust(50), res[f][a]["loss"], round(time.time() - t0), "s", flush=True)
    RD.save(f"v3_family_{name}", dict(what="a kind held as a way of making operations, practice", seed=seed, settings=kw, results=res, complete=True))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
