"""Which question changes a useful single graph? (R000079/F128, first the ordinary answers.)   python asks.py NAME seed=.. [streams=64 kind=waves gb=7]       No learned part. Practice streams only.
Problems of round 48 (both parts known, composition never met), the reader of parts.py, the same purchases 8, 8, 16, 32; only the rule that picks the rows differs:
worth: information between replies and the labels of the questions (what every buyer used so far, one row after the other); graph: expected score of the ONE graph that would be written down after the replies (value of sample information: replies drawn from
the belief, every particle reweighed, its best graph taken, no particle judged by its own replies); which: information about place and ideas; chance. ``graph`` and ``which`` choose among the same 96 lots, worth's own among them.
Told after every purchase: the one graph refitted without the donor's rows, the bundle with them, the belief; share of graphs with place and both ideas right."""
import math
import sys
import time

import torch

from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD
import carried as CA
import evidence
import kept as KP
import ordinary as O
import parts as PA
import refined as F

RULES = ("worth", "graph", "which", "chance")
# what holds the reader back (told things, never a method): all with worth's rule. "sure": it is told that both parts are old; "exact": and gets the true operations as its ideas; "placed": and is told quantity, columns and order
ROOM = ("sure", "sure exact", "sure placed", "sure exact placed")


def replies(P, lots, truth, g):
    """P [B, K, M, C] log, lots [B, L, m], truth [B, R] particles that answer -> log weights of all particles [B, R, L, K], the answering one left out"""
    B, L, m = lots.shape
    K, R, r = P.shape[1], truth.shape[1], torch.arange(B, device=P.device)
    out = torch.zeros(B, R, L, K, device=P.device)
    for t in range(m):
        p = P.gather(2, lots[:, None, :, t, None].expand(-1, K, -1, P.shape[3]))             # [B, K, L, C]
        q = p[r[:, None], truth].exp()                                                       # [B, R, L, C]
        y = torch.multinomial(q.flatten(0, 2).clamp(min=1e-9), 1, generator=g).view(B, R, L)
        out += p.permute(0, 2, 3, 1)[r[:, None, None], torch.arange(L, device=P.device)[None, None], y]      # [B, R, L, K]
    return out.scatter(3, truth[:, :, None, None].expand(-1, -1, L, 1), -1e9)


class Asker(PA.Parts):
    def __init__(self, *a, rule="worth", trust=PA.TRUST, **k):
        super().__init__(*a, trust=trust, **k)
        self.rule, self.told = rule, None

    def begin(self, shop, rng):
        super().begin(shop, rng)
        if self.told is not None:
            self.places = self.told[:, None].expand(-1, 24, -1)

    def ask(self, lot):
        q, free, B, g = self.some(256), ~self.shop.taken, self.B, self.g
        r = torch.arange(B, device="cuda")[:, None]
        P, A = self.forecast(self.shop.open, self.D["open"], q), self.forecast(self.shop.asked, self.D["asked"], q)
        if self.rule == "chance":
            j = torch.rand(free.shape, device="cuda", generator=g).masked_fill(~free, -1).topk(lot, 1).indices
        else:
            j = I.worth(P, torch.zeros(B, 256, device="cuda"), A, free, lot, g)
        if self.rule in ("graph", "which"):
            p = P.exp()
            m = p.mean(1)
            info = (p * (P - m.clamp(min=1e-9).log()[:, None])).sum(3).mean(1).masked_fill(~free, -1e9)      # what one label says about the particles
            near = [j[:, None]]
            for heat, n in ((.02, 16), (.1, 16), (.5, 15)):                                  # lots of telling rows, from greedy to loose
                near.append((info[:, None] / heat / info.amax(1).clamp(min=1e-3)[:, None, None] - torch.log(-torch.log(torch.rand(B, n, free.shape[1], device="cuda", generator=g).clamp(1e-9, 1 - 1e-7)))).masked_fill(~free[:, None], -1e9).topk(lot, 2).indices)
            lots = torch.cat(near, 1)
            if self.rule == "graph":
                U = torch.einsum("bjqc,bkqc->bkj", A.exp(), A) / A.shape[2]                  # score of graph k when particle j is the truth
            else:
                key = (q[0] * torch.tensor([1000, 100, 10, 1], device="cuda")).sum(2) * 10000 + (q[3][..., 0] + 1) * 100 + q[3][..., 1] + 1
                Z = (key[:, :, None] == key[:, None]).float()                                # which particles share place and ideas

            def value(lots, seed):
                h = torch.Generator("cuda").manual_seed(seed)                                # common replies for all rounds
                w = torch.softmax(self.trust * replies(P, lots, torch.randint(256, (B, 48), device="cuda", generator=h), h), 3)
                if self.rule == "graph":
                    return torch.einsum("brlj,bkj->brlk", w, U).amax(3).mean(1)
                return (w * torch.einsum("brlj,bkj->brlk", w, Z).clamp(min=1e-9).log()).sum(3).mean(1)      # minus the entropy that is left
            v = value(lots, 1)
            best = lots[r, v.topk(8, 1).indices]                                             # one round of change: half of the rows of the best eight are drawn anew
            for _ in range(1):
                new = best.repeat_interleave(6, 1)
                other = (info[:, None] / .1 / info.amax(1).clamp(min=1e-3)[:, None, None] - torch.log(-torch.log(torch.rand(B, 48, free.shape[1], device="cuda", generator=g).clamp(1e-9, 1 - 1e-7)))).masked_fill(~free[:, None], -1e9)
                stay = torch.rand(new.shape, device="cuda", generator=g).argsort(2) < (lot + 1) // 2
                kept_ = torch.zeros_like(other, dtype=torch.bool).scatter(2, new, stay)
                new = other.masked_fill(kept_, 1e9).topk(lot, 2).indices
                lots = torch.cat([best, new], 1)
            v = value(lots, 2)
            j = lots[r[:, 0], v.argmax(1)]
        return j, torch.logsumexp(P[r, :, j], 2) - math.log(256)


@torch.no_grad()
def play(S, kind, seed, lib, steps, rules, part=64, length=12, labels=16, lots=PA.LOTS):
    L, note, t0 = {}, {}, time.time()
    ps, which, op = KP.world(S, length, 2, kind, seed, give=True)
    W, H = PA.recipients(S, op, kind, seed + 5)
    M, owner = KP.stream(ps, which, "kept", lib, m=labels, lots=(4, 4, 8), give=True)[3:]
    if any("exact" in q for q in rules):                                                     # the same draw as the first of kept.world
        assert kind == "waves"
        ops = I.Waves(2 * S, torch.Generator("cuda").manual_seed(seed))
        exact = F.packed(ops, torch.arange(2 * S, device="cuda").view(S, 2))
        x = torch.randn(1, 512, 2, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
        print("    true operations written as numbers and back: mean difference", round(float((F.values(exact.flatten(0, 1)[None], x)[0] - torch.stack([op(torch.tensor([k], device="cuda"), x)[0] for k in range(2 * S)])).abs().mean()), 4))
    print("    history", round(time.time() - t0), "s", flush=True)
    stops = [sum(lots[:t + 1]) for t in range(len(lots))]
    for st in torch.arange(S, device="cuda").split(part):
        i = 2 * st                                                                           # the twins whose parts are both known
        fields, y = {k: v[i] for k, v in W.items()}, H.y[i]
        true, view, b = CO.Composed(*(getattr(H.true, k)[i] for k in ("inner", "outer", "place", "tables", "slots"))), CO.Shop(**fields).view(), torch.arange(len(i), device="cuda")[:, None]
        loss = lambda lp: -lp.gather(2, y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1)
        for rule in rules:
            s = CO.Shop(**fields)
            s._view = view

            def fork(n, p):
                if n == 0:
                    return
                p.believe()
                q = p.part(p.kinds, seed * 31 + int(i[0]) + n)
                q.artifact(s)
                fit = s.fitted(s.open[b, s.rows[:, :n]], s._true[b, s.rows[:, :n]], donor_rows=512)
                for what, a, donor in (("one", q.both["one"], False), ("bundle", q.both["bundle"], True)):
                    L.setdefault((rule, what, n), []).append(loss(E.deploy(a, fit, None, None, None, donor=donor)))
                L.setdefault((rule, "belief", n), []).append(loss(q.said))
                ok = (q.chosen[0] == true.place).all(1)
                for e in (0, 1):
                    ok &= (q.chosen[3][:, e] >= 0) & (owner[st].gather(1, q.chosen[3][:, e:e + 1].clamp(min=0))[:, 0] == H.ideas[i, e])
                L.setdefault((rule, "all three right", n), []).append(1 - ok.float())
            ideas = (exact[st][:, :, None].expand(-1, -1, 128, -1), torch.ones(len(st), 2, device="cuda")) if "exact" in rule else (M.V[st], M.n[st])
            policy = Asker(lib, ideas, steps, rule="worth" if rule in ROOM else rule, **(dict(kinds=((True, True),)) if rule in ROOM else {}))
            policy.told = true.place if "placed" in rule else None
            _, _, p = E.research_episode(None, s, FO.Budget(tuple(lots)), torch.Generator("cuda").manual_seed(seed + int(i[0])), fork, policy=policy)
            fork(stops[-1], p)
            print("   ", rule, int(st[-1]) + 1, "of", S, round(time.time() - t0), "s", {w: [round(float(torch.cat(L[rule, w, n]).mean()), 3) for n in stops] for w in ("one", "bundle", "belief", "all three right")}, flush=True)
    return {k: torch.cat(v) for k, v in L.items()}


if __name__ == "__main__":
    contract.check()
    name, kw, t0 = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    lib, S, seed, kind = O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("streams", 64)), int(kw["seed"]), kw.get("kind", "waves")
    L = play(S, kind, seed, lib, int(kw.get("steps", 100)), tuple(kw.get("rules", ",".join(RULES)).split(",")))
    over = {}
    for w in ("one", "bundle", "belief", "all three right"):
        base = "worth" if ("worth", w, PA.STOPS[0]) in L else ROOM[0]
        for a in dict.fromkeys(k[0] for k in L if k[0] != base):
            over[f"{w}: {a} over {base}"] = {n: evidence.pair(L[base, w, n], L[a, w, n], 16) for n in PA.STOPS}
            print("    ", f"{w}: {a} over {base}".ljust(44), over[f"{w}: {a} over {base}"], flush=True)
    RD.save(f"v3_asks_{name}", dict(what="ordinary rules of buying, practice", seed=seed, streams=S, kind=kind, loss={" / ".join(map(str, k)): round(float(v.mean()), 4) for k, v in L.items()}, over=over, seconds=round(time.time() - t0), complete=True))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
