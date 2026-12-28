"""What the state of an investigator adds to graphs that are all paid. python mixes.py NAME SEED STATE CHOICE [batches=4]
The library of choice.py is solved on the problems of the looks and answers as a mixture weighted by leave-one-out scores (``solve.blend``). The investigator only adds: a prior exp(-beta x its forecast of a graph's loss),
the choice of the graphs that are paid, or its own direct answers beside the mixture. The same with the state of a donor. beta and the share of the direct answers are fixed on practice problems. Costs in millions of operations."""
import json
import sys
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, episode as E, keyed as KE, records as RD, solve as SO, teach as T, workspace as WS, worlds as W
from evidence import donors, pair
from read import BUD, Library, stages

BETA, SHARE = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0), (0.0, 0.25, 0.5, 0.75, 1.0)


@torch.no_grad()
def cell(agent, lib, orders, n, name, batches, fams, B=128, q=256):
    """Everything that is needed for one number of rows: answers and scores of all graphs, forecasts from the own and a donor's state, direct answers."""
    out = []
    for i in range(batches):
        key, w, env, _ = T.problems(f"{name} {i}", B, fams)
        J, away, L = W.Judge(w, q), donors(env.k), len(lib.graphs)
        with torch.autocast("cuda", torch.bfloat16):
            a, qs = agent.card(agent.writer.encode(lib.graphs)[1])[None].expand(B, -1, -1), agent.rows(J.X)
        _, s = stages(agent, env, key, [8 * 2 ** j for j in range(int(n).bit_length() - 3) if 8 * 2 ** j <= n], qs)
        f = {}
        for k, j in (("own", torch.arange(B, device="cuda")), ("donor", away)):
            z = s.pick(j)
            z.n, z.work, z.alive = s.n, s.work, torch.ones_like(s.alive)
            o = E.think(agent, env, BUD, z, E.Intervention(), torch.cat([qs, a.to(qs.dtype)], 1) if k == "own" else a, L)
            f[k] = o.cards[..., 0]
            if k == "own":
                d, think = o.direct.gather(2, J.y[..., None])[..., 0], z.work
        X, y, on = env.rows(torch.full((B,), n, device="cuda"))
        ans, sc, wk = [], [], []
        for p in range(0, B, 16):
            e = [p, p + 16]
            for g in torch.arange(L, device="cuda").split(48):
                pr = torch.arange(*e, device="cuda").repeat_interleave(len(g))
                fit = SO.Fit(lib.graphs.pick(g.repeat(16)), pr, X, y, on, env.classes, KE.sub(KE.mix(key[p:p + 16] + KE.phase(("mix", int(g[0])))), len(g)), "mix", J.X)
                ans.append(fit.said.gather(2, J.y[pr][..., None])[..., 0].view(16, len(g), -1).half())
                sc.append(fit.score.view(16, -1))
                wk.append(fit.work.view(16, -1) / E.M)
        parts = (L + 47) // 48
        join = lambda v: torch.cat([torch.cat(v[x:x + parts], 1) for x in range(0, len(v), parts)])
        out.append(dict(ans=join(ans), score=join(sc), work=join(wk), direct=d, think=think, asked=E.Memory(lib.graphs).flops(agent, s.n) / E.M, **f))
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def mix(c, n, keep=None, prior=None):
    """Loss [B] and log answers [B, q] of the mixture; ``keep`` [B, m] entries that are paid"""
    w = SO.SURE * n * c["score"] + (0 if prior is None else prior)
    if keep is not None:
        w = w + torch.full_like(w, -1e9).scatter(1, keep, 0.0)
    a = torch.logsumexp(torch.log_softmax(w, 1)[..., None] + c["ans"].float(), 1)
    return -a.mean(1), a


def every(c, n, sets, beta, share):
    B, L = c["score"].shape
    r, fix = {}, lambda j: torch.tensor(j, device="cuda").expand(B, -1)
    r["direct answers"] = -c["direct"].mean(1)
    for m in (8, 64):
        r[f"fixed set of {m}"] = mix(c, n, fix(sets[:m]))[0]
    r["whole library"], whole = mix(c, n)
    for k in ("own", "donor"):
        r[f"whole library, prior of {k}"], a = mix(c, n, None, -beta * c[k])
        for m in (8, 32):
            r[f"{m} chosen by {k}"] = mix(c, n, c[k].topk(m, largest=False).indices)[0]
    m = lambda s, a: -torch.logaddexp(torch.log(torch.tensor(max(s, 1e-9))) + c["direct"], torch.log(torch.tensor(max(1 - s, 1e-9))) + a).mean(1)
    r["whole library and direct answers"], r["the same with the own prior"] = m(share, whole), m(share, mix(c, n, None, -beta * c["own"])[1])
    return r


if __name__ == "__main__":
    contract.check()
    name, seed, src, lib, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], Library(sys.argv[4]), {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[5:])}
    print("card", RD.cap(6), "GB", flush=True)
    d = RD.load(src)
    agent = WS.Investigator(**(d["conf"]["model"] if "conf" in d else d["cfg"])).cuda()
    agent.load_state_dict(d["m"])
    from swm2.v3gpu import graph as G
    texts = [G.canon(lib.graphs.text(i)) for i in range(len(lib.graphs))]
    sets = [texts.index(G.canon(t)) for t in json.load(open(f"{RD.RUNS}/v3_portfolio_port0b.json"))["sets"]["one for all"]["graphs"] if G.canon(t) in texts]
    res = {}
    for n in (8, 32, 128):
        c = cell(agent, lib, sets, n, f"mixes practice {seed}", 2, W.TRAIN)
        b = {x: float(mix(c, n, None, -x * c["own"])[0].mean()) for x in BETA}
        beta = min(b, key=b.get)
        a = mix(c, n)[1]
        h = {s: float(-torch.logaddexp(torch.log(torch.tensor(max(s, 1e-9))) + c["direct"], torch.log(torch.tensor(max(1 - s, 1e-9))) + a).mean()) for s in SHARE}
        share = min(h, key=h.get)
        print(n, "rows: beta", beta, {k: round(v, 4) for k, v in b.items()}, "share", share, {k: round(v, 4) for k, v in h.items()}, flush=True)
        for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
            c = cell(agent, lib, sets, n, "evidence 1", kw.get("batches", 4), fams)
            r = every(c, n, sets, beta, share)
            fixed = c["work"][:, torch.tensor(sets[:64], device="cuda")].sum(1)
            res[f"{part} {n}"] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain_over_64={k: pair(r["fixed set of 64"], v) for k, v in r.items() if k != "fixed set of 64"}, foreign={k: pair(r[f"{k} donor"], r[f"{k} own"]) for k in ("whole library, prior of", "8 chosen by", "32 chosen by")},
                                      cost=dict(thinking=round(float(c["think"].mean())), rating=round(float(c["asked"].mean())), library=round(float(c["work"].sum(1).mean())), set_of_64=round(float(fixed.mean()))), beta=beta, share=share)
            print(part, n, json.dumps(res[f"{part} {n}"]), flush=True)
    RD.save(f"v3_mixes_{name}", dict(state=src, choice=sys.argv[4], results=res, complete=True))
