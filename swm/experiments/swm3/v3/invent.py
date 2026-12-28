"""The investigator learns to write the change itself. python invent.py NAME SEED SCOUT FIELD [steps=1500 B=24 m=16 beta=1.0 lr=3e-4 every=250]
On practice histories: it reads the rows and the trained graphs, its editor writes ``m`` children a problem, its own forecast (taught by outcomes that were paid for, scout.py; frozen here) says what each is worth. Better than the other
m - 1 children of the same problem is a reward, distance to chance costs ``beta`` (in units of the forecast, a tenth of a nat of loss): so it learns chance tilted by the forecast, not one favourite child.
Nothing private is used. Whether the children are really better is decided by training them (arena.py)."""
import json
import math
import os
import random
import sys
import time

import torch
from types import SimpleNamespace

from swm2.v3gpu import contract, graph as G, keyed as KE, records as RD, workspace as WS
from scout import HEAR, Field, seen_at


def state(agent, x, hear):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        w = agent.writer.encode(x["notes"].g)[1]
        x["notes"].whole = w.view(len(x["y"]), -1, w.shape[1])
        Z, N = agent.study(x["X"], x["y"], x["k"], x["notes"], **HEAR[hear])
    return Z.float(), N.float()


@torch.no_grad()
def worth(agent, x, c, hear):
    """Forecast for the children c (``propose``): how much better than the present best, in units of ``GAIN`` [B, m]"""
    B, m = c.parent.shape
    fl = G.Plan(c.graphs, torch.arange(B, device="cuda").repeat_interleave(m), B, check=False).flops.view(B, m)
    with torch.autocast("cuda", torch.bfloat16):
        f = agent.study(x["X"], x["y"], x["k"], x["notes"], SimpleNamespace(whole=agent.writer.encode(c.graphs)[1].view(B, m, -1), parent=c.parent, cut=c.cut, flops=fl), **HEAR[hear])
    return -f[..., 0]


@torch.no_grad()
def look(agent, F, hear, n, kids, M=96, top=12, B=32):
    """Forecast worth of children by chance and by the editor on histories that were never practised: mean, and mean of the best ``top`` of M"""
    out = {k: [] for k in ("chance", "editor", "kl", "same")}
    for t in range(1, (F.N - F.first) // kids + 1):
        for a in range(0, F.B, B):
            b = torch.arange(a, min(a + B, F.B), device="cuda")
            j = (F.first + (t - 1) * kids + torch.arange(2, device="cuda")).expand(len(b), -1)
            x = F.batch(b, seen_at(F, len(b), t, kids), j, torch.arange(n, device="cuda").expand(len(b), -1))
            Z, N = state(agent, x, hear)
            for k, heat in (("chance", 1e9), ("editor", 1.0)):
                c = WS.propose(agent, Z, N, x["notes"].g, x["notes"], KE.keys(f"look {t} {a}", len(b)), M, heat=heat)
                r = worth(agent, x, c, hear)
                out[k].append(torch.stack([r.mean(1), r.topk(top, 1).values.mean(1)], 1))
            out["kl"].append(c.kl.mean(1))
            p = G.Graphs(**{f: getattr(x["notes"].g, f)[(torch.arange(len(b), device="cuda")[:, None] * x["notes"].held.shape[1] + c.parent).flatten()] for f in G.Graphs.F})
            out["same"].append(torch.stack([(getattr(p, f) == getattr(c.graphs, f)).view(len(p), -1).all(1) for f in G.Graphs.F]).all(0).float())
    v = {k: torch.cat(x) for k, x in out.items()}
    return {k: [round(float(z), 3) for z in v[k].mean(0)] for k in ("chance", "editor")} | {k: round(float(v[k].mean()), 3) for k in ("kl", "same")}


if __name__ == "__main__":
    contract.check()
    name, seed, src, field, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], dict(a.split("=", 1) for a in sys.argv[5:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    steps, B, m, beta, lr, every, kids = num("steps", 1500), num("B", 24), num("m", 16), num("beta", 1.0), num("lr", 3e-4), num("every", 250), num("kids", 96)
    print("card", RD.cap(8), "GB", flush=True)
    d = RD.load(src)
    hear, n = d["hear"], d["n"]
    torch.manual_seed(seed)
    agent = WS.Investigator(**{**d["cfg"], "edit": True}).cuda()
    miss = agent.load_state_dict(d["m"], strict=False)
    assert not miss.unexpected_keys and all(k.startswith("editor.") for k in miss.missing_keys)
    agent.requires_grad_(False)
    agent.editor.requires_grad_(True)
    o = torch.optim.AdamW(agent.editor.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    F, test, log, hist, t0 = Field(field, "practice"), {p: Field(field, p) for p in ("known", "new")}, [], [], time.time()
    pools = (F.N - F.first) // kids
    print("before", {p: look(agent, x, hear, n, kids) for p, x in test.items()}, flush=True)
    for s in range(steps):
        r, gen = random.Random(f"invent {name} {seed} {s}"), torch.Generator("cuda").manual_seed(seed * 10 ** 7 + s + 5)
        rnd = lambda *z: torch.rand(*z, device="cuda", generator=gen)
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.1 + 0.9 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        b, t = rnd(F.B).argsort()[:B], r.randint(1, pools + 1)
        seen = seen_at(F, B, t, kids) & (rnd(B, F.N) > rnd(B, 1) * 0.6)
        x = F.batch(b, seen, torch.zeros(B, 2, dtype=torch.long, device="cuda") + F.first, rnd(B, F.d["y"].shape[1]).argsort(1)[:, :n])
        Z, N = state(agent, x, hear)
        c = WS.propose(agent, Z, N, x["notes"].g, x["notes"], KE.keys(f"invent {name} {seed} {s}", B), m)
        w = worth(agent, x, c, hear).clamp(-1.5, 6)
        adv = (w - (w.sum(1, keepdim=True) - w) / (m - 1)).detach()
        l = -(adv * c.logp).mean() + beta * c.kl.mean()
        o.zero_grad()
        l.backward()
        gn = torch.nn.utils.clip_grad_norm_(agent.editor.parameters(), 1.0)
        if torch.isfinite(gn):
            o.step()
        hist.append(torch.stack([w.mean(), c.kl.detach().mean(), gn]))
        if s % 50 == 49:
            print(s + 1, "worth, kl, norm", [round(float(v), 3) for v in torch.stack(hist).mean(0)], round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            hist = []
        if s % every == every - 1 or s == steps - 1:
            log.append(dict(step=s + 1, **{p: look(agent, x, hear, n, kids) for p, x in test.items()}))
            print(json.dumps(log[-1]), flush=True)
    RD.save(f"v3_invent_{name}", dict(source=src, field=field, steps=steps, B=B, m=m, beta=beta, lr=lr, log=log, seconds=round(time.time() - t0), complete=True))
    RD.keep(f"v3_invent_{name}", dict(m={k: v.cpu() for k, v in agent.state_dict().items()}, cfg=agent.cfg, hear=hear, n=n))
