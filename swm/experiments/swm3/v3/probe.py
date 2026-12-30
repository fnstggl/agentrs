"""Round 54: does it matter WHAT is observed? The same reader, maker, bank and price of a label; the rows for sale differ: natural rows by chance, natural rows chosen by what they would tell, and rows of the learner's own design (two natural rows with
some columns exchanged, answered by the host's law like any row). One label at a time; between two full readings (every 8 labels) the particles are weighed by each reply.

probe.py run PREFIX SOURCES OUT [part=16 pool=448 guesses=8192 chains=128 moves=50 arms=..]      practice packet of twins.py make .. pool=448"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch

import evidence
import nested as NS
import ordinary as O
import parts as PA
import twins as TW
from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD

FIRST, NATURAL = 8, 64
LOOKS = (8, 24, 56)                                                                          # bought; with the 8 of the prefix 16, 32, 64
ARMS = {                                                                                     # which rows are for sale, how the next one is chosen
    "natural, chance": ("few", "chance"), "natural, tells most": ("natural", "all"), "natural, tells most about the questions": ("natural", "asked"),
    "designed, chance": ("designed", "chance"), "designed, tells most": ("designed", "all"), "designed, tells most about the questions": ("designed", "asked"), "either, tells most": ("either", "all"),
    "natural, chance, places told": ("few", "chance"),
}


class Prober(TW.Reader):
    single, every = True, 8

    def setting(self, sale, how, told=None):
        self.sale, self.how_, self.told = sale, how, told
        return self

    def somewhere(self, n, now=None):
        return super().somewhere(n, now) if self.told is None else self.told[:, None].expand(-1, n, -1)

    def forecast(self, X, curves, parts, chunk=64):
        return super().forecast(X, curves, parts, max(4, min(chunk, 64 * 256 // X.shape[1])))      # many rows for sale: fewer particles at a time

    def proofs(self, p, f, h):
        """With many labels fewer particles at a time (memory), the same numbers"""
        most = max(64, 1024 * 56 // max(self.y.shape[1], 56))
        return super().proofs(p, f, h) if p.shape[1] <= most else torch.cat([super(Prober, self).proofs(*(t[:, i:i + most] for t in (p, f, h))) for i in range(0, p.shape[1], most)], 1)

    def ask(self, lot):
        """One row: by chance, by what its reply would say about everything still in doubt (places and operations together), or about the questions alone"""
        assert lot == 1
        r, free = torch.arange(self.B, device="cuda")[:, None], self.sale & ~self.shop.taken
        if self.how_ == "chance":
            u = torch.rand(self.B // 2, free.shape[1], device="cuda", generator=self.g).repeat_interleave(2, 0)      # twins meet the same chance
            j = u.masked_fill(~free, -1.).argmax(1)[:, None]
            return j, torch.zeros(self.B, 1, I.C, device="cuda")                             # chance needs no reading; nothing is foretold of the row
        q = self.some(256)
        P = self.forecast(self.shop.open, self.D["open"], q)                                 # [B, 256, rows, C]
        p = P.exp()
        H = lambda v: -(v.clamp(min=1e-9).log() * v).sum(-1)
        if self.how_ == "all":
            worth = H(p.mean(1)) - H(p).mean(1)
        else:
            a = self.forecast(self.shop.asked[:, ::4], self.D["asked"][:, :, ::4], q).exp().flatten(2)
            both = torch.einsum("bnmc,bnj->bmcj", p, a).view(self.B, p.shape[2], p.shape[3], -1, p.shape[3]) / p.shape[1]
            alone = p.mean(1)[..., None, None] * a.mean(1).view(self.B, 1, 1, -1, p.shape[3])
            worth = (both * (both.clamp(min=1e-9) / alone.clamp(min=1e-9)).log()).sum((2, 4)).mean(2)
        j = worth.masked_fill(~free, -1e9).argmax(1)[:, None]
        return j, torch.logsumexp(P[r, :, j], 2) - math.log(256)

    def listen(self, j, y):
        old, r = self.now, torch.arange(self.B, device="cuda")[:, None]
        super().listen(j, y)
        if self.y.shape[1] % self.every and old is not None:
            parts, w = old
            l = self.forecast(self.shop.open[r, j], self.D["open"].transpose(1, 2)[r, j].transpose(1, 2), parts)[:, :, 0].gather(2, y[:, None].expand(-1, w.shape[1], -1))[..., 0]
            self.now = parts, torch.log_softmax(w + l, 1)


@torch.no_grad()
def run(z, y, prv, some, source, lib, arms, part, say, pool, sizes, seed=300):
    out = {}
    for i0 in range(0, len(some), part):
        idx = some[i0:i0 + part]
        W, columns, count, memory, _ = NS.problems(z, y, idx)
        B, M = 2 * len(idx), W["open_"].shape[1] if "open_" in W else W["open"].shape[1]
        source.serve(torch.as_tensor(z["history"][idx]).cuda().repeat_interleave(2) % (source.S if isinstance(source, TW.Makers) else source.m).shape[0])
        yq, away = torch.as_tensor(prv["yq"][idx]).cuda().long().flatten(0, 1), torch.as_tensor(prv["away"][idx]).cuda().repeat_interleave(2, 0).float()
        place = torch.cat([torch.as_tensor(prv["node"][idx])[:, None], torch.as_tensor(prv["place"][idx])], 1).cuda().repeat_interleave(2, 0)
        at, view, b = torch.arange(M, device="cuda"), None, torch.arange(B, device="cuda")[:, None]
        sale = {"few": at < NATURAL, "natural": at < NATURAL + pool, "designed": at >= NATURAL + pool, "either": at >= 0}
        lost = lambda lp: (-(lp.gather(2, yq[..., None])[..., 0].clamp(min=math.log(1e-4)) * away).sum(1) / away.sum(1)).cpu()
        for name in arms:
            rows, how = ARMS[name]
            s, t0 = CO.Shop(**W), time.time()
            s.columns, s.count, s._view = columns, count, view
            p = Prober(lib, source, memory["after 16"], sizes[2], None, TW.WITH, sizes[0], sizes[1]).setting(sale[rows][None].expand(B, -1), how, place if "told" in name else None)

            def look(bought, p):
                if bought not in LOOKS or (name, bought) in seen:
                    return
                seen.add((name, bought))
                (q, _, _, _), w = p.believe()
                r = p.part(p.kinds, seed + bought)
                r.artifact(s)
                f = s.fitted(s.open[b, p.j], W["labels"][b, p.j], donor_rows=512)
                g, _ = TW.after_fit(r, s, f)
                three = lambda v: v[..., 1:].sort(-1).values
                same = lambda v: (v.float() * w.exp()).sum(1).cpu()
                out.setdefault((name, bought + FIRST), []).append(dict(belief=lost(r.said), one=lost(E.deploy(g, f, None, None, None, donor=False)), quantity=same(q[..., 0] == place[:, None, 0]),
                                                                       columns=same((three(q) == three(place)[:, None]).all(2) & (q[..., 0] == place[:, None, 0])),
                                                                       place=same((q == place[:, None]).all(2) | (q == place[:, None, [0, 2, 1, 3]]).all(2)), work=p.meter.cpu().clone(), pairs=torch.as_tensor(idx).repeat_interleave(2)))
            seen = set()
            _, _, p = E.research_episode(None, s, FO.Budget((LOOKS[-1],)), torch.Generator("cuda").manual_seed(seed + i0), look, policy=p)
            look(LOOKS[-1], p)
            view = s._view
            got = lambda k, n: round(float(out[name, n][-1][k].mean()), 3)
            say(f"  {name:44s} pairs from {i0} {time.time() - t0:.0f} s", {n + FIRST: {k: got(k, n + FIRST) for k in ("belief", "one", "columns", "place")} for n in LOOKS})
    return {k: {q: torch.cat([d[q] for d in v]) for q in v[0]} for k, v in out.items()}


@torch.no_grad()
def labour(z, y, prv, some, source, lib, sizes, totals, say, seed=700):
    """Round 55, first question: with MANY labels, is the search short of work? Natural rows in their order, one cold reading at every total and size of the search: loss of the belief, of one graph after its own fit, belief in the true places, and the
    evidence the search itself claims (when a larger search finds much better evidence, the smaller one has missed the answer)"""
    W, columns, count, memory, _ = NS.problems(z, y, some)
    B = 2 * len(some)
    source.serve(torch.as_tensor(z["history"][some]).cuda().repeat_interleave(2) % (source.S if isinstance(source, TW.Makers) else source.m).shape[0])
    yq, away = torch.as_tensor(prv["yq"][some]).cuda().long().flatten(0, 1), torch.as_tensor(prv["away"][some]).cuda().repeat_interleave(2, 0).float()
    place = torch.cat([torch.as_tensor(prv["node"][some])[:, None], torch.as_tensor(prv["place"][some])], 1).cuda().repeat_interleave(2, 0)
    lost = lambda lp: (-(lp.gather(2, yq[..., None])[..., 0].clamp(min=math.log(1e-4)) * away).sum(1) / away.sum(1)).cpu()
    b, out, view = torch.arange(B, device="cuda")[:, None], {}, None
    for n in totals:
        rows = torch.arange(n - FIRST, device="cuda").expand(B, -1)
        for name, (pool, wide, steps, told) in sizes.items():
            s, t0 = CO.Shop(**W), time.time()
            s.columns, s.count, s._view = columns, count, view
            p = Prober(lib, source, memory["after 16"], steps, rows, TW.WITH, pool, wide).setting(None, "given", place if told else None)
            p.begin(s, torch.Generator("cuda").manual_seed(seed + n))
            view = s._view
            TW.Reader.listen(p, rows, s.buy(rows))
            (q, _, _, _), w = p.believe()
            r = p.part(p.kinds, seed + n)
            r.artifact(s)
            f = s.fitted(s.open[b, rows], W["labels"][b, rows], donor_rows=512)
            g, _ = TW.after_fit(r, s, f)
            right = (((q == place[:, None]).all(2) | (q == place[:, None, [0, 2, 1, 3]]).all(2)).float() * w.exp()).sum(1).cpu()
            out[name, n] = dict(belief=lost(r.said), one=lost(E.deploy(g, f, None, None, None, donor=False)), place=right, evidence=torch.logsumexp(torch.stack([e for _, e in p.halves], 1), 1).cpu(), work=p.meter.cpu().clone())
            say(f"  {n} labels, {name:34s} {time.time() - t0:.0f} s", {k: round(float(v.mean()), 3) for k, v in out[name, n].items()}, "problems solved", round(float((right > .5).float().mean()), 3))
    return out


def reading(R, history, say):
    """By history: losses and what the belief knows of the places; every arm against natural rows by chance, and designed against natural rows chosen by the same rule"""
    h, H = torch.as_tensor(history), int(max(history)) + 1
    what = ("belief", "one", "quantity", "columns", "place")
    by = {(k, q): torch.tensor([float(v[q][h[v["pairs"]] == g].mean()) for g in range(H)]) for k, v in R.items() for q in what}
    arms = [w for w in ARMS if any(k[0] == w for k in R)]
    for n in (q + FIRST for q in LOOKS):
        for w in arms:
            say(f"{n} labels, {w:44s}", *(f"{q} {float(by[(w, n), q].mean()):.3f}" for q in what))
        for w, base in [(w, "natural, chance") for w in arms if w != "natural, chance"] + [("designed, tells most", "natural, tells most"), ("designed, tells most", "designed, chance")]:
            if w in arms and base in arms:
                say(f"   {n} labels, {w} better than {base}: belief {evidence.pair(by[(base, n), 'belief'], by[(w, n), 'belief'], H)} one {evidence.pair(by[(base, n), 'one'], by[(w, n), 'one'], H)}")


if __name__ == "__main__":
    contract.check()
    kw, a, t0 = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q), [q for q in sys.argv[1:] if "=" not in q], time.time()
    say = lambda *q: print(*q, flush=True)
    if a[0] == "read":                                                                       # probe.py read OUT [OUT ..]: arms made side by side, together
        parts = [torch.load(q, weights_only=False) for q in a[1:]]
        assert all((q["history"] == parts[0]["history"]).all() for q in parts)
        reading({k: v for q in parts for k, v in q["R"].items()}, parts[0]["history"], say)
        raise SystemExit
    say("card", RD.cap(float(kw.get("gb", 8))), "GB")
    z, y, prv = dict(np.load(a[1] + "_public.npz")), np.load(a[1] + "_replies.npz")["replies"], dict(np.load(a[1] + "_private.npz"))
    H, pool = len(z["banks"]), int(kw.get("pool", 448))
    assert os.path.exists(a[2]), "the makers of these kinds are not there"
    src, lib = TW.sources_of(a[1] + "_past.npz", H, kw, say, a[2])["maker own"], O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300))
    some = np.where(~prv["strange"].astype(bool))[0][:int(kw.get("pairs", 1000))]
    if a[0] == "work":                                                                       # probe.py work PREFIX SOURCES OUT [each=2 totals=64,128,256]
        some = np.array([i for h in range(H) for i in some[z["history"][some] == h][:int(kw.get("each", 2))]])
        sizes = {"small (4096, 64, 40)": (4096, 64, 40, False), "middle (16384, 256, 100)": (16384, 256, 100, False), "large (32768, 512, 200)": (32768, 512, 200, False), "small, places told": (4096, 64, 40, True)}
        sizes = {k: v for i, (k, v) in enumerate(sizes.items()) if not kw.get("sizes") or str(i) in kw["sizes"].split(",")}
        R = labour(z, y, prv, some, src, lib, sizes, [int(q) for q in kw.get("totals", "64,128,256").split(",")], say)
        torch.save(dict(R=R, pairs=some, history=z["history"]), a[3])
        h = torch.as_tensor(z["history"][some]).repeat_interleave(2)
        by = {(k, q): torch.tensor([float(v[q][h == g].mean()) for g in range(H)]) for k, v in R.items() for q in ("belief", "one", "place")}
        for n in sorted({n for _, n in R}):
            for x, c in (("middle (16384, 256, 100)", "small (4096, 64, 40)"), ("large (32768, 512, 200)", "middle (16384, 256, 100)"), ("small, places told", "large (32768, 512, 200)"), ("small, places told", "small (4096, 64, 40)"), ("small, places told", "middle (16384, 256, 100)")):
                if (x, n) not in R or (c, n) not in R:
                    continue
                say(f"{n} labels, {x} better than {c}: belief {evidence.pair(by[(c, n), 'belief'], by[(x, n), 'belief'], H)} one {evidence.pair(by[(c, n), 'one'], by[(x, n), 'one'], H)} place {evidence.pair(by[(x, n), 'place'], by[(c, n), 'place'], H)}")
        say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
        raise SystemExit
    arms = [q for q in ARMS if not kw.get("arms") or str(list(ARMS).index(q)) in kw["arms"].split(",")]
    R = run(z, y, prv, some, src, lib, arms, int(kw.get("part", 16)), say, pool, (int(kw.get("guesses", 8192)), int(kw.get("chains", 128)), int(kw.get("moves", 50))))
    torch.save(dict(R=R, history=z["history"]), a[3])
    reading(R, z["history"], say)
    say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
