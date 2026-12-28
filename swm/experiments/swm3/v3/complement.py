"""What could ONE NEW graph add to the paid ensemble (R000037/F84)? python complement.py NAME CHOICE [rows=32 M=384 count=512]
lim0 could only give more weight to a member; here the ensemble (library, leave-one-out weights) is offered ``M`` graphs a problem that are in no library: half are children of the twelve members that did best on THIS problem, half chance.
Each is solved like a member. One of them gets a share h of the mixture. Who picks:
  known      128 private rows; judged on 128 others: the limit of any proposer over these candidates (the best member is picked the same way next to it)
  own rows   leave-one-out probability of the mixture with the candidate in it, no private label
  score      the candidate's own leave-one-out score
"all in"     candidates simply join the library with leave-one-out weights."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, records as RD, solve as SO, teach as T, worlds as W
from evidence import pair
from panel import outcomes, stack
from read import Library


@torch.no_grad()
def offered(lib, D, n, name, count, fams, M, q=256, B=128, block=8, best=12):
    """New graphs for the problems of ``panel.outcomes`` with the same name -> own [N, M, n], said [N, M, q]; the first half of M are children"""
    own, said, h = [], [], M // 2
    for b in range(count // B):
        key, w, env, _ = T.problems(f"{name} {b}", B, fams)
        J = W.Judge(w, q)
        X, y, on = env.rows(torch.full((B,), n, device="cuda"))
        k = KE.sub(KE.mix(key + KE.phase("offered")), h)
        top = D.own[b * B:(b + 1) * B].float().mean(2).topk(best, 1).indices
        pick = top.gather(1, (KE.uniform(k, "parent").view(B, h) ** 2 * best).long().clamp(max=best - 1))
        kids = G.randomly(k, name="child", base=lib.graphs.pick(pick.flatten()), cut=1 + KE.integers(k, "cut", G.N - 1))
        g = G.Graphs.cat([kids, G.randomly(k, name="search")])
        i = torch.arange(B * h, device="cuda").view(B, h)
        i = torch.cat([i, i + B * h], 1)                                                     # [B, M] positions in g
        o, a = [], []
        for p in range(0, B, block):
            for c in torch.arange(M, device="cuda").split(max(1, 1280 * 160 // max(160, n + q) // block // 2)):
                pr = torch.arange(p, p + block, device="cuda").repeat_interleave(len(c))
                f = SO.Fit(g.pick(i[p:p + block][:, c].flatten()), pr, X, y, on, env.classes, KE.sub(KE.mix(key[p:p + block] + KE.phase(("offered", int(c[0])))), len(c)), "panel", J.X, E=4)
                o.append(f.own.gather(2, y[pr][..., None])[..., 0].view(block, len(c), -1).half())
                a.append(f.said.gather(2, J.y[pr][..., None])[..., 0].view(block, len(c), -1).half())
        s = len(o) // (B // block)
        join = lambda v: torch.cat([torch.cat(v[x:x + s], 1) for x in range(0, len(v), s)])
        own.append(join(o))
        said.append(join(a))
    return torch.cat(own), torch.cat(said)


if __name__ == "__main__":
    contract.check()
    name, lib, kw, res, t0 = sys.argv[1], Library(sys.argv[2]), {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[3:])}, {}, time.time()
    n, M, count = kw.get("rows", 32), kw.get("M", 384), kw.get("count", 512)
    print("card", RD.cap(5), "GB", flush=True)
    for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
        D = outcomes(lib, n, "evidence 1", count, fams, 256, block=8)
        no, ns = offered(lib, D, n, "evidence 1", count, fams, M)
        own, a, b = D.own.float(), D.said[..., :128].float(), D.said[..., 128:].float()
        no, na, nb = no.float(), ns[..., :128].float(), ns[..., 128:].float()
        w = torch.log_softmax(SO.SURE * n * own.mean(2), 1)
        mix = lambda x: torch.logsumexp(w[..., None] + x, 1)
        r = {"ensemble": -mix(b).mean(1)}
        al = lambda x, z: torch.cat([x, z], 1)
        r["all in"] = -torch.logsumexp(torch.log_softmax(SO.SURE * n * al(own, no).mean(2), 1)[..., None] + al(b, nb), 1).mean(1)
        r["free weights, members"] = -torch.logsumexp(stack(a, w, 100, 0.0)[..., None] + b, 1).mean(1)
        r["free weights, members and new"] = -torch.logsumexp(stack(al(a, na), torch.log_softmax(al(w, w.mean(1, keepdim=True).expand(-1, M)), 1), 100, 0.0)[..., None] + al(b, nb), 1).mean(1)
        for h in (0.1, 0.25, 0.5):
            t = torch.tensor(h).log(), torch.tensor(1 - h).log()
            gain = lambda e, x: torch.logaddexp(t[1] + e[:, None], t[0] + x).mean(2)         # [problems, graphs]
            mg, ng = gain(mix(b), b), gain(mix(b), nb)
            half = slice(0, M // 2)
            for k, g, i in (("member, known", mg, gain(mix(a), a)), ("new, known", ng, gain(mix(a), na)), ("new children, known", ng[:, half], gain(mix(a), na)[:, half]), ("new chance, known", ng[:, M // 2:], gain(mix(a), na)[:, M // 2:]),
                            ("new, own rows", ng, gain(mix(own), no)), ("new, score", ng, no.mean(2)), ("new, any", ng, None)):
                r[f"{h} {k}"] = -(g.mean(1) if i is None else g.gather(1, i.argmax(1)[:, None])[:, 0])
        res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain={k: pair(r["ensemble"], v) for k, v in r.items() if k != "ensemble"},
                         new_over_member={h: pair(r[f"{h} member, known"], r[f"{h} new, known"]) for h in (0.1, 0.25, 0.5)}, free_new_over_members=pair(r["free weights, members"], r["free weights, members and new"]))
        print(part, round(time.time() - t0), "s", json.dumps(res[part]), flush=True)
    RD.save(f"v3_complement_{name}", dict(choice=sys.argv[2], rows=n, M=M, count=count, results=res, complete=True))
