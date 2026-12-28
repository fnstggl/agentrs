"""Do the outcomes of many cheap trials, read together, say more than every graph's own score?
python panel.py NAME SEED CHOICE [rows=32 practice=16384 steps=3000 d=128 hold=0]
All graphs of the library (choice.py) are solved on every practice problem; kept are the log probability of the truth for every bought row by the others (leave-one-out) and for private rows. Then ways to weight the graphs:
  score      exp(half the rows x mean leave-one-out score), as everywhere
  constant   the same plus one learned number a graph (blind: practice alone)
  stacking   weights that maximise the leave-one-out probability of the mixture, by EM from the constant prior; steps chosen on practice (the usual strong way)
  learned    the same plus what a small transformer over the 154 outcomes adds; "swapped": it hears the outcomes of another problem, the scores stay the own
``hold``: so many known mechanisms are kept out of practice and judged apart."""
import json
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn as nn

from swm2.v3gpu import contract, keyed as KE, records as RD, solve as SO, teach as T, workspace as WS, worlds as W
from evidence import donors, pair
from read import Library


@torch.no_grad()
def outcomes(lib, n, name, count, fams, q, block=16, B=128, E=4):
    """-> own [N, L, n] and said [N, L, q] log probabilities of the truth (16 bits), family, classes"""
    out, L = [], len(lib.graphs)
    for b in range((count + B - 1) // B):
        key, w, env, _ = T.problems(f"{name} {b}", B, fams)
        J = W.Judge(w, q)
        X, y, on = env.rows(torch.full((B,), n, device="cuda"))
        o, a = [], []
        for p in range(0, B, block):
            for g in torch.arange(L, device="cuda").split(max(1, (2560 if block > 8 else 1280) * 160 // max(160, n + q) // block // 2)):
                pr = torch.arange(p, p + block, device="cuda").repeat_interleave(len(g))
                f = SO.Fit(lib.graphs.pick(g.repeat(block)), pr, X, y, on, env.classes, KE.sub(KE.mix(key[p:p + block] + KE.phase(("panel", int(g[0])))), len(g)), "panel", J.X, E=E)
                o.append(f.own.gather(2, y[pr][..., None])[..., 0].view(block, len(g), -1).half())
                a.append(f.said.gather(2, J.y[pr][..., None])[..., 0].view(block, len(g), -1).half())
        k = len(o) // (B // block)
        join = lambda v: torch.cat([torch.cat(v[x:x + k], 1) for x in range(0, len(v), k)])
        out.append((join(o), join(a), w.fam, env.k))
        if b % 16 == 15:
            print(name, (b + 1) * B, "problems", flush=True)
    return SimpleNamespace(own=torch.cat([x[0] for x in out]), said=torch.cat([x[1] for x in out]), fam=torch.cat([x[2] for x in out]), k=torch.cat([x[3] for x in out]))


def stats(own, k):
    """What the outcomes of all graphs on one problem look like: [B, L, 7]"""
    o = own.float()
    s, e = o.mean(2), torch.log(k.float())[:, None]
    best = o.max(1, keepdim=True).values
    n = o.shape[2]
    z = s - s.mean(1, keepdim=True)
    return torch.stack([s + e, z * n ** 0.5, z / z.std(1, keepdim=True).clamp(min=1e-4), o.std(2), o.min(2).values / 7, (o - best).mean(2), e.expand_as(s)], 2)


class Panel(nn.Module):
    """One token a graph: which graph, how it did, and which rows it got (rows are read through their likeness among graphs, so their order does not matter)."""

    def __init__(self, L, d=128, layers=3):
        super().__init__()
        self.id, self.x, self.r = nn.Embedding(L, d), nn.Linear(7, d), nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32))
        self.up, self.net, self.out, self.prior = nn.Linear(32, d), nn.ModuleList(WS.Block(d, 4) for _ in range(layers)), nn.Linear(d, 1), nn.Parameter(torch.zeros(L))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, own, k):
        o = own.float()
        c = o - o.mean(1, keepdim=True)                                                      # better or worse than the other graphs on this row
        row = o.mean(1, keepdim=True).expand_as(o)
        t = self.id.weight[None] + self.x(stats(own, k)) + self.up(self.r(torch.stack([c, row, o], -1)).mean(2))
        for b in self.net:
            t = b(t)
        return self.prior + self.out(WS.norm(t))[..., 0].float()


def loss(w, said):
    return -torch.logsumexp(torch.log_softmax(w.float(), 1)[..., None] + said.float(), 1).mean(1)


def stack(own, prior, steps, damp):
    """EM for the weights of a mixture on the leave-one-out probabilities; ``damp``: pseudo rows of the prior."""
    lp = torch.log_softmax(prior, 1)
    w, o, n = lp, own.float(), own.shape[2]
    for _ in range(steps):
        r = torch.logsumexp(torch.log_softmax(w[..., None] + o, 1), 2)
        w = torch.log((r.exp() + damp * lp.exp()) / (n + damp))
    return w


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}
    n, N, steps, d, hold = (kw.get(k, v) for k, v in (("rows", 32), ("practice", 16384), ("steps", 3000), ("d", 128), ("hold", 0)))
    print("card", RD.cap(7), "GB", flush=True)
    torch.manual_seed(seed)
    fams, out_ = W.TRAIN[:len(W.TRAIN) - hold], W.TRAIN[len(W.TRAIN) - hold:]
    f = f"{RD.RUNS}/v3_panel_data_{sys.argv[3]}_{n}_{N}_{hold}.pt"
    if os.path.exists(f):
        P = SimpleNamespace(**torch.load(f, map_location="cuda", weights_only=True))
    else:
        P = outcomes(lib, n, f"panel practice {seed} {n} {hold}", N, fams, 64)
        torch.save(P.__dict__, f)
    tests = {"known": outcomes(lib, n, "evidence 1", 512, W.TRAIN, 256), "new": outcomes(lib, n, "evidence 1", 512, W.DEVELOP, 256)}
    val, L, base = slice(0, 1024), len(lib.graphs), lambda own: SO.SURE * n * own.float().mean(2)
    net = Panel(L, d).cuda()
    res = {}
    for kind in ("constant", "learned"):
        if kind == "learned":
            net.prior.data.copy_(const)
        par = [net.prior] if kind == "constant" else list(net.parameters())
        o, best, keep, t0 = torch.optim.AdamW(par, lr=0.02 if kind == "constant" else 5e-4, weight_decay=0.0 if kind == "constant" else 0.02), 9.0, None, time.time()
        m = 400 if kind == "constant" else steps
        for s in range(m):
            for g in o.param_groups:
                g["lr"] = (0.02 if kind == "constant" else 5e-4) * min(1, (s + 1) / 50) * (1 - s / m)
            i = torch.randint(1024, len(P.own), (128,), device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                a = net(P.own[i], P.k[i]) if kind == "learned" else net.prior
            l = loss(base(P.own[i]) + a, P.said[i]).mean()
            o.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(par, 1.0)
            o.step()
            if s % 100 == 99:
                with torch.no_grad():
                    v = float(torch.cat([loss(base(P.own[j]) + (net(P.own[j], P.k[j]) if kind == "learned" else net.prior), P.said[j]) for j in torch.arange(1024, device="cuda").split(128)]).mean())
                if v < best:
                    best, keep = v, {k: x.clone() for k, x in net.state_dict().items()}
                if s % 500 == 499 or kind == "constant" and s == m - 1:
                    print(kind, s + 1, "practice", round(float(l), 4), "kept back", round(v, 4), "score alone", round(float(loss(base(P.own[val]), P.said[val]).mean()), 4), round(time.time() - t0), "s", flush=True)
        net.load_state_dict(keep)
        if kind == "constant":
            const = net.prior.detach().clone()
    with torch.no_grad():
        grid = {(t, c, p): float(loss(stack(P.own[val], (const if p else const * 0)[None].expand(1024, -1), t, c), P.said[val]).mean()) for t in (3, 10, 30, 100) for c in (0.0, 4.0, 16.0, 64.0) for p in (0, 1)}
        best = min(grid, key=grid.get)
        print("stacking (steps, damping, prior)", best, round(grid[best], 4), flush=True)
        for part, D in tests.items():
            b, away = base(D.own), donors(D.k)
            r = {"score": loss(b, D.said), "constant": loss(b + const, D.said), "stacking": loss(stack(D.own, (const if best[2] else const * 0)[None].expand(len(b), -1), *best[:2]), D.said),
                 "learned": loss(b + net(D.own, D.k), D.said), "learned, swapped outcomes": loss(b + net(D.own[away], D.k), D.said), "even": loss(b * 0, D.said), "limit, best single": -D.said.float().mean(2).max(1).values}
            res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain_over_score={k: pair(r["score"], v) for k, v in r.items() if k != "score"}, learned_over={k: pair(r[k], r["learned"]) for k in ("constant", "stacking", "learned, swapped outcomes")},
                             by_family={f: [round(float((r["score"] - r["learned"])[D.fam == j].mean()), 4) for _ in (0,)][0] for j, f in enumerate(W.TRAIN if part == "known" else W.DEVELOP)})
            print(part, json.dumps(res[part]), flush=True)
    RD.save(f"v3_panel_{name}", dict(choice=sys.argv[3], rows=n, practice=N, steps=steps, hold=out_, stacking=best, results=res, complete=True))
    RD.keep(f"v3_panel_{name}", dict(net=net.state_dict(), const=const))
