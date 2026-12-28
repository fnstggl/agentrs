"""Is there anything to discover when many problems share a mechanism? python domain.py NAME SEED CHOICE [past=64 rows=32 generations=24 children=192 judged=128 families=all|new]
A domain is one mechanism; its problems differ in everything else (weights, thresholds, places, styles, classes). An investigator has met ``past`` problems of it, each with ``rows`` labelled rows. Nothing private of them is
used. Then ``judged`` other problems of the domain come, each with ``rows`` rows, and are answered by mixtures of solved graphs with leave-one-out weights. What is carried from the past:
  nothing     the whole library, weights by the problem's own scores (the rival of round 5)
  weights     the library with a prior on its graphs, fitted to the pooled leave-one-out probabilities of the past
  found       the same with graphs that an evolutionary search (rewriting from some node on) found by their pooled leave-one-out score on the past; "random": as many graphs by chance instead of the search
"best one": the single graph with the best pooled score."""
import json
import sys
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, records as RD, solve as SO, teach as T, worlds as W
from evidence import pair
from read import Library


@torch.no_grad()
def run(g, dom, name, E=4, chunk=1024, q=False):
    """Every graph on every problem of a domain -> own [M, P, n] log probability of the truth by the others; with ``q`` also said [M, P, questions]"""
    P, n, o, a = len(dom.key), dom.X.shape[1], [], []
    Q = dom.J.X if q else dom.X[:, :0]
    per = max(1, chunk // P * 160 // max(160, n + Q.shape[1]))
    pr = torch.arange(P, device="cuda")
    for j in torch.arange(len(g), device="cuda").split(per):
        p = pr.repeat_interleave(len(j))
        f = SO.Fit(g.pick(j.repeat(P)), p, dom.X, dom.y, dom.on, dom.classes, KE.sub(KE.mix(dom.key + KE.phase((name, int(j[0])))), len(j)), name, Q, E=E)
        o.append(f.own.gather(2, dom.y[p][..., None])[..., 0].view(P, len(j), n).transpose(0, 1).half())
        if q:
            a.append(f.said.gather(2, dom.J.y[p][..., None])[..., 0].view(P, len(j), -1).transpose(0, 1).half())
    return torch.cat(o), torch.cat(a) if q else None


def domain(fam, name, P, n, q=256):
    key, w, env, _ = T.problems(f"{name} {fam}", P, (fam,))
    X, y, on = env.rows(torch.full((P,), n, device="cuda"))
    return SimpleNamespace(key=key, X=X, y=y, on=on, classes=env.classes, J=W.Judge(w, q))


def prior(own, damp=0.002):
    """Every problem weights the graphs by prior x exp(half its rows x score): the prior makes these mixtures best on the pooled leave-one-out probabilities, a little entropy added. own [M, P, n] -> log prior [M]"""
    o = own.float()
    s = SO.SURE * o.sum(2)                                                                   # [M, P]
    lp = torch.full((len(o),), 0.0, device=o.device).requires_grad_()
    opt = torch.optim.Adam([lp], lr=0.1)
    for _ in range(120):
        w = torch.log_softmax(s + lp[:, None], 0)
        l = -torch.logsumexp(w[..., None] + o, 0).mean() + damp * (torch.log_softmax(lp, 0).exp() * torch.log_softmax(lp, 0)).sum()
        opt.zero_grad()
        l.backward()
        opt.step()
    return lp.detach()


def answer(own, said, lp):
    """[P] private losses of the mixtures"""
    w = torch.log_softmax(SO.SURE * own.float().sum(2) + lp[:, None], 0)
    return -torch.logsumexp(w[..., None] + said.float(), 0).mean(1)


@torch.no_grad()
def evolve(start, own, dom, key, gens, kids, keep=64, chance=False):
    """-> graphs, own of the ``keep`` best by pooled score after every generation's children were tried; curve of the best score"""
    g, o = start, own
    curve, tried = [], len(g)
    for t in range(gens):
        s = o.float().mean((1, 2))
        i = s.topk(min(keep, len(s))).indices
        g, o = g.pick(i), o[i]
        curve.append(round(float(s.max()), 4))
        k = KE.sub(KE.mix(key + KE.phase(("generation", t))), kids)
        if chance:
            c = G.randomly(k, name="search")
        else:
            rank = (KE.uniform(k, "parent") ** 2 * len(g)).long().clamp(max=len(g) - 1)      # better ones have more children
            c = G.randomly(k, name="child", base=g.pick(rank), cut=1 + KE.integers(k, "cut", G.N - 1))
        seen, new = {G.canon(g.text(j)) for j in range(len(g))}, []
        for j in range(len(c)):
            x = G.canon(c.text(j))
            if x not in seen:
                seen.add(x)
                new.append(j)
        c = c.pick(torch.tensor(new, device="cuda"))
        x, _ = run(c, dom, f"child {t}", E=4)
        g, o, tried = G.Graphs.cat([g, c]), torch.cat([o, x]), tried + len(c)
    s = o.float().mean((1, 2))
    i = s.topk(keep).indices
    return g.pick(i), o[i], curve + [round(float(s.max()), 4)], tried


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    past, n, gens, kids, judged = (int(kw.get(k, v)) for k, v in (("past", 64), ("rows", 32), ("generations", 24), ("children", 192), ("judged", 128)))
    fams = W.DEVELOP if kw.get("families", "all") == "new" else W.DEVELOP + W.TRAIN
    print("card", RD.cap(6), "GB", flush=True)
    res, L = {}, len(lib.graphs)
    for fam in fams:
        A, B = domain(fam, f"domain {seed} past", past, n), domain(fam, f"domain {seed} judged", judged, n)
        own, _ = run(lib.graphs, A, "library")
        ob, sb = run(lib.graphs, B, "library", q=True)
        r = {"nothing": answer(ob, sb, torch.zeros(L, device="cuda"))}
        lp = prior(own)
        r["weights"] = answer(ob, sb, lp)
        r["best one by the past"] = -sb[own.float().mean((1, 2)).argmax()].float().mean(1)
        info = {}
        for arm in ("found", "random"):
            g, o, curve, tried = evolve(lib.graphs, own, A, KE.keys(f"domain {seed} {fam}", 1), gens, kids, chance=arm == "random")
            of, sf = run(g, B, arm, q=True)
            r[f"{arm}, best one"] = -sf[0].float().mean(1)
            r[f"{arm}, set"] = answer(of, sf, prior(o))
            r[f"{arm} and library"] = answer(torch.cat([of, ob]), torch.cat([sf, sb]), prior(torch.cat([o, own])))
            info[arm] = dict(curve=curve[::4] + curve[-1:], tried=tried, best=g.text(0))
        res[fam] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain={k: pair(r["nothing"], v) for k, v in r.items() if k != "nothing"}, search=info)
        print(fam, json.dumps(res[fam]), flush=True)
    for part, fs in (("new", W.DEVELOP), ("known", W.TRAIN)):
        fs = [f for f in fs if f in res]
        if fs:
            res[f"mean of {part}"] = {k: round(sum(res[f]["loss"][k] for f in fs) / len(fs), 4) for k in res[fs[0]]["loss"]}
            print(part, res[f"mean of {part}"], flush=True)
    RD.save(f"v3_domain_{name}", dict(choice=sys.argv[3], past=past, rows=n, generations=gens, children=kids, results=res, complete=True))
