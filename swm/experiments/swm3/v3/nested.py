"""The CPU worker's twins NESTED1 (DESIGN_NESTED.md) on the shared path, answered by ordinary inference. No learned part.   python nested.py PUBLIC.npz REPLIES.npz OUT.npz [steps=100 pairs=144 gb=7]   (make=SEED instead of the packet: practice twins of my own with a key)
A donor's law over two quantities whose columns are named; beyond a border one of them is g(f(a, b), c): f a word of the learner's own memory in one twin, a stranger's in the other. Not said: which twin, which quantity, a, b, c (any three
columns nobody read), the border, f, g. The border is read off the inputs: the one column that parts the eight first rows from all others.
The donor's law is the same for all arms (his 1024 rows over his two quantities, read with the words after 16 problems): only the composition may use the memory under test.
Reader: parts.py (labels let in by small steps, gradient and slice moves), two populations, f a word of the memory (read as its table) or anything (wave functions), g always anything; equal odds before the labels.
Arms (F124, F127, F130): memory after 4, after 16, foreign, none (scratch), blind (no reply). Replies of block A or of block B (16 rows each) or of all 64, true or the twin's. One graph, a bundle of 16; fitted on the 8 prefix rows and A, and on the prefix and B,
donor's rows off. "all 64": chosen and fitted on all 64 rows (64 labels bought). "after 16, own rows": 16 of the 64 bought by worth. OUT holds arm:NAME [pairs, 2, 256, 4], the graphs, the rows bought, the seconds."""
import copy
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import bank as BK, compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD
import carried as CA
import ordinary as O
import parts as PA
import refined as F

BANKS, WORD = ("after 4", "after 16", "foreign"), 1e6


class Words(PA.Parts):
    """``memory``: tables [B, words, 65, 65], in use [B, words]. A particle's f is a wave function or, marked in its last number, a word"""

    def begin(self, shop, rng):
        self.shop, self.g, self.B, self.D = shop, rng, shop.B, shop.view()
        self.j, self.y, self.now = torch.zeros(self.B, 0, dtype=torch.long, device="cuda"), torch.zeros(self.B, 0, dtype=torch.long, device="cuda"), None
        self.past, self.eps, self.given_new = {}, {}, getattr(self, "given_new", None)
        self.columns, self.count = shop.columns, shop.count                                  # [B, most] columns nobody read, how many

    def believe(self):
        """The population shared between arms (f anything) belongs to the labels of the block: before them every arm guesses for itself"""
        shared, self.given_new = self.given_new, self.given_new if self.y.shape[1] else None
        out = super().believe()
        self.given_new = shared
        return out

    def somewhere(self, n, now=None):
        """Half of the proposals change one of the three columns, exchange two of them, or change the quantity; the others are anywhere"""
        g, B = self.g, self.B
        order = torch.where(torch.arange(self.columns.shape[1], device="cuda") < self.count[:, None], 0., 9.)[:, None] + torch.rand(B, n, self.columns.shape[1], device="cuda", generator=g)
        three = self.columns[:, None].expand(-1, n, -1).gather(2, order.argsort(2)[..., :3])
        out = torch.cat([torch.randint(2, (B, n, 1), device="cuda", generator=g), three], 2)
        if now is None:
            return out
        how, at, near = torch.randint(6, (B, n), device="cuda", generator=g), torch.randint(3, (B, n, 1), device="cuda", generator=g), now.clone()
        fresh = three[..., :1]
        fresh = torch.where((now[..., 1:] == fresh).any(2, keepdim=True), now[..., 1:].gather(2, at), fresh)
        one = near.scatter(2, at + 1, fresh)
        a, b = at, (at + 1) % 3
        swap = near.scatter(2, a + 1, now[..., 1:].gather(2, b)).scatter(2, b + 1, now[..., 1:].gather(2, a))
        flip = torch.cat([1 - now[..., :1], now[..., 1:]], 2)
        return torch.where((how < 3)[..., None], out, torch.where((how == 3)[..., None], one, torch.where((how == 4)[..., None], swap, flip)))

    def stored(self, n, like=None):
        T, on = self.memory
        i = torch.multinomial(on.float(), n, replacement=True, generator=self.g) if like is None else like
        v = torch.ones(self.B, n, 40, device="cuda")                                         # a harmless function where the word stands
        v[..., 0], v[..., 39] = i.float(), WORD
        return v, i

    def value(self, X, p, f, h):
        r, Xt = torch.arange(self.B, device="cuda")[:, None], X.transpose(1, 2)
        a, b, c = (Xt[r, p[..., i]] for i in (1, 2, 3))
        word = f[..., 39] == WORD
        u = CA.at(torch.where(word[..., None], 1., f), a, b)
        if self.memory is not None:
            w, T = (torch.arange(self.B, device="cuda")[:, None] * self.memory[0].shape[1] + torch.where(word, f[..., 0], 0.).long())[..., None], self.memory[0].flatten(0, 1).flatten(1)
            x, y = (a.clamp(-4, 4) + 4) * 8, (b.clamp(-4, 4) + 4) * 8
            i, j = x.long().clamp(max=63), y.long().clamp(max=63)
            s, t = x - i, y - j
            t_ = (1 - s) * (1 - t) * T[w, i * 65 + j] + s * (1 - t) * T[w, (i + 1) * 65 + j] + (1 - s) * t * T[w, i * 65 + j + 1] + s * t * T[w, (i + 1) * 65 + j + 1]
            u = torch.where(word[..., None], t_.clamp(-4, 4), u)
        return CA.at(h, u, c)

    def artifact(self, shop):
        many = self.some(64)
        P, G, r = self.forecast(shop.asked, self.D["asked"], many), FO.grid(), torch.arange(self.B, device="cuda")
        self.said = torch.logsumexp(self.forecast(shop.asked, self.D["asked"], self.some(1024)), 1) - math.log(1024)
        best = torch.einsum("bqc,bkqc->bk", self.said.exp(), P).argmax(1)
        table = lambda v: F.values(v[:, None], G.expand(self.B, -1, -1)).view(-1, 65, 65)

        def inner(v):
            word = v[:, 39] == WORD
            t = table(torch.where(word[:, None], 1., v))
            return t if self.memory is None else torch.where(word[:, None, None], self.memory[0][r, torch.where(word, v[:, 0], 0.).long()], t)
        make = lambda i: CO.Composed(inner(many[1][r, i]), table(many[2][r, i]), many[0][r, i], shop.tables, shop.slots)
        self.chosen = tuple(t[r, best] for t in many)
        self.both = {"one": make(best), "bundle": FO.Bundle(make(torch.full_like(best, i)) for i in range(16))}
        return self.both[self.how]


def opened(z):
    e = {n: (z[f"{n}_half"].astype(np.float32) * z[f"{n}_scale"] + z[f"{n}_zero"]).astype(np.float32) for n in ("donor_X", "here")}
    end = 8 + (int(z["lots"][0]) if "lots" in z else 64)                                     # rows for sale; packets with rows of the learner's own design have more of them
    return e["donor_X"], e["here"][:, :8], e["here"][:, 8:end], e["here"][:, end:]


@torch.no_grad()
def problems(z, y, idx, twins=(0, 1)):
    """Fields of a shop for the pairs ``idx`` (both twins side by side), and the memories"""
    t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v)).to("cuda", dt)
    donor, first, lots, asked = (v[idx] for v in opened(z))
    n, d = len(idx), t(z["d"][idx], torch.long)
    side = np.full((n, 2), -1)
    for b in range(n):                                                                       # the border: the one column that parts the first rows from the lots
        for c in range(int(z["d"][idx[b]])):
            f, l = first[b, :, c], lots[b, :, c]
            if f.max() < l.min() or l.max() < f.min():
                assert side[b, 0] < 0, "two columns part the rows"
                side[b] = c, 1 if l.min() > f.max() else -1
    assert (side[:, 0] >= 0).all(), "no border"
    r, away, border = np.arange(n), t(side[:, 1]), t(side[:, 0], torch.long)
    m, s = asked.mean(1, keepdims=True), np.maximum(asked.std(1, keepdims=True), 1e-6)
    level = np.zeros(n)
    for b in range(n):                                                                       # half of the 256 questions lie on either side: between the 128th and the 129th value, and between the rows seen
        q, (c, up) = np.sort(asked[b, :, side[b, 0]]), side[b]
        low, high = (first[b, :, c], lots[b, :, c]) if up > 0 else (lots[b, :, c], first[b, :, c])
        level[b] = (max(low.max(), q[127]) + min(high.min(), q[128])) / 2
    flag = lambda X: torch.cat([t((X - m) / s), t(np.where((X[r[:, None], np.arange(X.shape[1])[None], side[:, :1]] > level[:, None]) == (side[:, 1:] > 0), 1., -1.))[..., None]], 2)
    D = torch.cat([t((donor - donor.mean(1, keepdims=True)) / np.maximum(donor.std(1, keepdims=True), 1e-6)), -torch.ones(n, 1024, 1, device="cuda")], 2)
    F_, L_, A_ = flag(first), flag(lots), flag(asked)
    assert bool((F_[..., -1] < 0).all()) and bool((L_[..., -1] > 0).all()), "the border misses the rows seen"
    banks = t(z["banks"][z["history"][idx]].astype(np.float32))                              # [n, 3, 4, 65, 65]
    on = banks.abs().amax((3, 4)) > 0
    banks = torch.where(on[..., None, None], BK.units(banks), 0.)
    slots, k = t(z["binding"][idx].reshape(n, 4), torch.long), t(z["k"][idx], torch.long)
    from types import SimpleNamespace
    ok = torch.arange(I.C, device="cuda")[None] < k[:, None]
    nodes, T = torch.zeros(n, 2, dtype=torch.long, device="cuda"), torch.zeros(n, 2, 65, 65, device="cuda")
    for b in range(n):                                                                       # the donor's words: only places of the bank that hold one
        have = on[b, 1].nonzero()[:, 0]
        w = BK.donors(SimpleNamespace(B=1, T=len(have), dev="cuda", donor_X=D[b:b + 1], donor_y=t(z["donor_y"][idx[b:b + 1]], torch.long), tables=banks[b:b + 1, 1, have], slots=slots[b:b + 1], classes=ok[b:b + 1]))[0]
        for q in (0, 1):
            v = banks[b, 1, have[w[q] // 2]]
            T[b, q], nodes[b, q] = (v.T if int(w[q]) % 2 else v), have[w[q] // 2] * 2 + w[q] % 2
    rest = [[c for c in range(int(d[b])) if c not in slots[b].tolist() and c != int(border[b])] for b in range(n)]
    most, two = max(map(len, rest)), lambda v: v.repeat_interleave(2, 0)
    fields = dict(first=two(F_), first_y=two(t(z["first_y"][idx], torch.long)), open_=two(L_), asked=two(A_), donor_X=two(D), donor_y=two(t(z["donor_y"][idx], torch.long)), k=two(k), slots=two(slots), tables=two(T), missing=torch.zeros(2 * n, dtype=torch.long, device="cuda"),
                  labels=t(y[idx].reshape(2 * n, -1), torch.long))
    return fields, two(torch.tensor([c + [0] * (most - len(c)) for c in rest], device="cuda")), two(torch.tensor([len(c) for c in rest], device="cuda")), {b: (two(banks[:, i]), two(on[:, i])) for i, b in enumerate(BANKS)}, nodes


@torch.no_grad()
def answers(z, y, steps, part=12, pairs=None, seed=11, say=print):
    lib, n, out, graphs, t0 = O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300)), pairs or len(z["k"]), {}, {}, time.time()
    A = {"A": torch.arange(16, device="cuda"), "B": torch.arange(16, 32, device="cuda"), "all 64": torch.arange(64, device="cuda")}
    seconds = {}
    for i0 in range(0, n, part):
        idx = np.arange(i0, min(n, i0 + part))
        fields, columns, count, memory, nodes = problems(z, y, idx)
        B, b = 2 * len(idx), torch.arange(2 * len(idx), device="cuda")[:, None]
        twin = torch.arange(B, device="cuda") ^ 1

        def shop(heard=None):
            s = CO.Shop(**fields, heard=heard)
            s.columns, s.count = columns, count
            return s
        host = shop()
        view, fits = host.view(), {q: host.fitted(host.open[b, j.expand(B, -1)], host._true[b, j.expand(B, -1)], donor_rows=512) for q, j in A.items()}

        def put(name, lp):
            out.setdefault(name, []).append(lp.exp().view(len(idx), 2, 256, 4).half().cpu())

        def send(name, p):
            for how in ("one", "bundle"):
                for f in (("all 64",) if "all 64" in name else ("A", "B")):
                    put(f"{name}, {how}, fitted on {f}", E.deploy(p.both[how], fits[f], None, None, None, donor=False))
            put(f"{name}, belief", p.said)
            g = p.both["one"]
            graphs.setdefault(name, []).append((g.place.cpu(), g.inner.half().cpu(), g.outer.half().cpu(), p.share.cpu(), p.chosen[3][:, 0].cpu()))
        ALL = ((True, False), (False, False))

        def read(name, bank, given, crossed, new=None):
            t1, s = time.time(), shop(fields["labels"][twin] if crossed else None)
            s._view = view
            p = Words(lib, memory[bank or "after 16"], steps, None if given is None else given.expand(B, -1), kinds=ALL if bank else ((False, False),), pool=32768)
            p.given_new = new
            _, _, p = E.research_episode(None, s, FO.Budget((8, 8) if given is None else (len(given),)), torch.Generator("cuda").manual_seed(seed + i0), policy=p)
            seconds[name] = seconds.get(name, 0) + time.time() - t1
            return s, p
        for q, j in A.items():
            for crossed in (False, True):
                word = f"chosen on {q}" + ", crossed" * crossed
                _, p = read(f"scratch, {word}", None, j, crossed)
                new = p.halves[0]
                send(f"scratch, {word}", p)
                for bank in BANKS:
                    if crossed and bank == "after 4":
                        continue
                    _, p = read(f"{bank}, {word}", bank, j, crossed, new)
                    send(f"{bank}, {word}", p)
        s, p = read("after 16, own rows", "after 16", None, False)
        put("after 16, own rows, one", E.deploy(p.both["one"], s, None, None, None, donor=False)), put("after 16, own rows, bundle", E.deploy(p.both["bundle"], s, None, None, None, donor=False)), put("after 16, own rows, belief", p.said)
        graphs.setdefault("rows bought", []).append((s.rows.cpu(),))
        p = Words(lib, memory["after 16"], steps, kinds=ALL)
        p.begin(host, torch.Generator("cuda").manual_seed(seed))
        p.artifact(host)
        send("blind", p)
        none = CO.Composed(p.both["one"].inner, p.both["one"].outer, p.both["one"].place * 0 - 1, fields["tables"], fields["slots"])
        for f in A:
            put(f"keep, fitted on {f}", E.deploy(none, fits[f], None, None, None, donor=False))
        put("keep, donor's rows too", E.deploy(none, fits["A"], None, None, None, donor=True))
        say("   pairs", int(idx[-1]) + 1, "of", n, round(time.time() - t0), "s", flush=True)
    return {k: torch.cat(v).numpy() for k, v in out.items()}, {k: [torch.cat([a[i] for a in v]).numpy() for i in range(len(v[0]))] for k, v in graphs.items()}, seconds


if __name__ == "__main__":
    contract.check()
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    files = [a for a in sys.argv[1:] if "=" not in a]
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    z = dict(np.load(files[0], allow_pickle=False))
    y = np.load(files[1], allow_pickle=False)["replies"]
    out, graphs, seconds = answers(z, y, int(kw.get("steps", 100)), pairs=int(kw["pairs"]) if "pairs" in kw else None)
    save = {f"arm:{k}": v for k, v in out.items()}
    for k, v in graphs.items():
        for name, a in zip(("place", "inner", "outer", "share", "word") if k != "rows bought" else ("rows",), v):
            save[f"{name}:{k}"] = a
    np.savez_compressed(files[2], **save, seconds=np.array([f"{k}={v:.0f}" for k, v in seconds.items()]))
    print("done", {k: round(v) for k, v in seconds.items()}, round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
