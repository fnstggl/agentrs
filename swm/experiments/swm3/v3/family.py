"""Round 47: can a reader learn from its OWN paid labels what KIND of operation occurs, and then need fewer labels for a new one? python family.py room NAME [problems=256 seed=7800 gb=5]
Operations of a family that the reader does not know. Nothing returns: every problem has an operation of its own. What can pass from problem to problem is the family alone.
  plates     the larger or the smaller of two random planes          bends    a random polynomial of degree two in turned inputs, squashed           gates   one plane where a soft half-plane is on, another where it is off
ROOM, practice: list readers (65,536 functions, one decoder), chance rows, loss of 256 questions after 8, 24, 48 labels: the generic list (waves), the list of the true family, the lists of the two other families, the truth."""
import math
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, forge as FO, inventor as I, prior as PR, records as RD, tables as TB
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
        u, v = Family(name, len(need), g)(x[..., :2]), I.Waves(len(need), g)(x[..., 2:])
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
            f = Family(name, N, g)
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
    print("donors", round(time.time() - t0), "s", flush=True)
    for f in kw.get("families", "bends,plates").split(","):
        D = world(256, f, seed + 100 + FAMILIES.index(f), donors=test)
        L = {"no experience": examined(PR.Prior(F.values).cuda(), D)}
        res[f] = {"no experience": {m: round(float(v.mean()), 4) for m, v in L["no experience"].items()}}
        print(f, "no experience", res[f], round(time.time() - t0), "s", flush=True)
        for H in (int(h) for h in kw.get("H", "256,1024").split(",")):
            past = world(H, f, seed + 200 + FAMILIES.index(f), M=24, Q=1, donors=pool)
            for thin in ((False, True) if kw.get("thin", "1") == "1" else (False,)):
                torch.manual_seed(0)
                p = PR.Prior(F.values, thin).cuda()
                p, note = PR.practise(p, past, says, F.slices, its=its if not thin else its // 4, lr=1e-3 if not thin else 1e-2, cut=cut)
                n = f"{H} problems" + ", thin" * thin
                L[n] = examined(p, D)
                res[f][n] = dict(loss={m: round(float(v.mean()), 4) for m, v in L[n].items()}, over_none={m: evidence.pair(L["no experience"][m], L[n][m], 16) for m in AT}, **note)
                print(f, n, {k: v for k, v in res[f][n].items() if k != "book"}, note["book"][::max(1, len(note["book"]) // 8)], round(time.time() - t0), "s", flush=True)
                torch.save(p.state_dict(), f"{RD.RUNS}/v3_family_{name}_{f}_{H}{'_thin' * thin}.pt")
    RD.save(f"v3_family_{name}", dict(what="a family learned from own labels, practice", seed=seed, results=res, complete=True))
