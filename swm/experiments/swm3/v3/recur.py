"""The researcher improves the part of itself that chooses its next experiment, and the improved one does it again.
python recur.py NAME SEED CHOICE FIELD [owners=8 per=64 purse=100000 kids=48 times=8 generations=3 see=all|blind search=1|0]
R   the research loop (lab.py): chance changes the best graphs, a decider D (a graph of the same language with its weights; at first nobody: chance) says which children are trained.
T   for the improver: the mirror problem (mirror.py), "which child will do well?", made from histories of research on practice problems. Every owner (lineage) has histories of problems nobody else sees, new ones in every generation.
I_g R with the decider D_g does research on T with a fixed purse and deploys the four best graphs with new weights: that is a new decider. I_0 = R with chance.
Generation g + 1: the SAME fresh T is given to I_0, I_1, .., I_g, all frozen, with the same purse, the same first graphs and the same random keys. If improvement compounds, the decider made by I_g is better than the one made by
I_(g-1) and by I_0. J of a decider: on pools of 96 trained children of 128 known and 128 new problems (never in any T), private loss after training the 24 it picks; chance and the limit are known."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, lab as LAB, mirror as MI, records as RD
from evidence import pair
from fidelity import order
from read import Library
from scout import Field, seen_at


@torch.no_grad()
def prepared(F, kids=96, blind=False):
    """[(X [B, kids, 8, 16], class [B, kids])] of every pool of a field, from public numbers alone"""
    B, N = F.B, F.N
    every = torch.arange(B, device="cuda")
    h, s = [], []
    for b in every.split(64):
        x = MI.look(F.graphs(b, torch.arange(N, device="cuda").expand(len(b), -1)), F.d["flops"][b].flatten())
        h.append(x[0].view(len(b), N, -1))
        s.append(x[1].view(len(b), N, -1))
    h, s, held, par = torch.cat(h), torch.cat(s), F.d["held"], F.d["parent"].long()
    gain = torch.where(par >= 0, held - held.gather(1, par.clamp(min=0)), 0.0)
    out = []
    for t in range(1, (N - F.first) // kids + 1):
        m = F.first + (t - 1) * kids
        j = torch.arange(m, m + kids, device="cuda")
        X = torch.cat([MI.rows(held[b, :m], torch.ones(len(b), m, dtype=torch.bool, device="cuda"), h[b, :m], s[b, :m], gain[b, :m], h[b][:, j], s[b][:, j], par[b][:, j], F.d["cut"][b][:, j].long(), F.d["k"][b]) for b in every.split(32)])
        out.append((MI.blind(X) if blind else X, MI.labels(held[:, j])))
    return out


def problem(P, groups, key, back=16):
    """Mirror problems for the owners from their groups of research problems [O, per]: rows in random order, the last ``back`` research problems of every group score the trials"""
    X, y = torch.stack([x for x, _ in P], 1), torch.stack([v for _, v in P], 1)             # [B, pools, kids, 8, 16]
    O, per = groups.shape
    mix = KE.uniform(key, "rows", (per - back) * y[0].numel()).argsort(1)
    a, b = groups[:, :per - back], groups[:, per - back:]
    f = lambda v, i: v[i].flatten(1, 3)
    at = torch.arange(O, device="cuda")[:, None]
    return MI.Mirror(torch.cat([f(X, a)[at, mix], f(X, b)], 1), torch.cat([f(y, a)[at, mix], f(y, b)], 1), back * y[0].numel())


@torch.no_grad()
def J(D, tests, O, ms=(6, 12, 24)):
    """Private loss after the picks of every owner's decider: {part: [O, problems]}, mean over the pools and over picks of 6, 12 and 24 of 96; without a decider: chance"""
    out = {}
    for part, (F, P) in tests.items():
        v = []
        for t, (X, _) in enumerate(P, 1):
            kids = X.shape[1]
            pool = F.first + (t - 1) * kids + torch.arange(kids, device="cuda")
            old = F.d["held"].masked_fill(~seen_at(F, F.B, t, kids), -1e9)
            r = []
            for o in range(O):
                s = torch.stack([KE.uniform(KE.keys(f"J {o} {t}", F.B), "chance", kids)]) if D is None else torch.stack([MI.Decide(D.learners, None, D.each.shape[0], torch.full((F.B,), o, device="cuda")).scores(X)[0]])
                q = []
                for m in ms:
                    j = pool[s[0].topk(m, 1).indices]
                    h = old.scatter(1, j, F.d["held"].gather(1, j))
                    q.append(F.d["loss"].gather(1, h.argmax(1)[:, None])[:, 0])
                r.append(torch.stack(q).mean(0))
            v.append(torch.stack(r))
        out[part] = torch.stack(v).mean(0)
    return out


def limits(tests, m=24):
    out = {}
    for part, (F, P) in tests.items():
        kids, r = P[0][0].shape[1], []
        for t in range(1, len(P) + 1):
            m0 = F.first + (t - 1) * kids
            l, h = F.d["loss"], F.d["held"]
            r.append(torch.stack([l[:, :m0].gather(1, h[:, :m0].argmax(1)[:, None])[:, 0], l[:, :m0 + kids].gather(1, h[:, :m0 + kids].argmax(1)[:, None])[:, 0]]))
        s, a = torch.stack(r).mean(0)
        out[part] = dict(start=round(float(s.mean()), 4), all=round(float(a.mean()), 4))
    return out


if __name__ == "__main__":
    contract.check()
    name, seed, lib, field, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), sys.argv[4], dict(a.split("=", 1) for a in sys.argv[5:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    O, per, kids, times, gens, S = num("owners", 8), num("per", 64), num("kids", 48), num("times", 8), num("generations", 3), num("first", 64)
    plan = LAB.Plan(updates=num("updates", 150), batch=num("batch", 128), purse=num("purse", 100000.0), chunk=num("chunk", 1536), final=num("final", 1500))
    print("card", RD.cap(num("gb", 8)), "GB", flush=True)
    F = Field(field, "practice")
    dark = kw.get("see", "all") == "blind"                                                   # see=blind: improvers and deciders never learn what came out of a training; their gain is a habit, not research
    P = prepared(F, blind=dark)
    tests = {p: (f, prepared(f, blind=dark)) for p, f in ((p, Field(field, p)) for p in ("known", "new"))}
    first = lib.graphs.pick(torch.tensor(order(lib)[:S], device="cuda").repeat(O))
    print("research problems", F.B, "rows an owner", per * P[0][1].numel() // F.B * len(P), "limits", limits(tests), flush=True)
    base, t0 = J(None, tests, O), time.time()
    show = lambda j: {p: round(float(v.mean()), 4) for p, v in j.items()}
    print("chance", show(base), flush=True)
    kept = {}
    line, res, deciders = torch.randperm(F.B, generator=torch.Generator().manual_seed(seed)).cuda(), [], [None]
    for g in range(gens):
        if (g + 1) * O * per > F.B:
            print("no fresh histories left", flush=True)
            break
        key = KE.keys(f"recur {seed} {g}", O)
        env = problem(P, line[g * O * per:(g + 1) * O * per].view(O, per), key)
        far = tests["known"][1]
        q = MI.judge(torch.cat([x.flatten(0, 1) for x, _ in far])[:2048].expand(O, -1, -1, -1), torch.cat([y.flatten() for _, y in far])[:2048].expand(O, -1))
        made = {}
        for i, D in enumerate([None] if num("search", 1) == 0 else deciders):
            prop = LAB.evolution() if D is None else LAB.guided(MI.Decide(D.learners, env.k, O, torch.arange(O, device="cuda"), blind=dark), times)
            art, _, N = E.research_episode(None, env, plan, key, policy=prop, memory=first, kids=kids, J=q, rounds=99 if num("search", 1) else 0)      # search=0: nobody improves anything, the best of the first graphs are deployed
            d = LAB.fresh(art, env, env.most, plan, key, q)
            made[i] = (d, J(d, tests, O))
            r = dict(generation=g + 1, improver=i, J=show(made[i][1]), rows_loss=round(float(d.mix.mean()), 4), held=round(float(N.held.max(1).values.mean()), 4), tried=round(float((N.held > LAB.NEVER / 2).sum(1).float().mean())), spent=round(float((N.spent - N.start).mean())),
                     by_owner={p: [round(float(x), 4) for x in v.mean(1)] for p, v in made[i][1].items()}, over_chance={p: pair(base[p].mean(0), v.mean(0)) for p, v in made[i][1].items()},
                     over_ancestor={} if i == 0 else {p: pair(made[0][1][p].mean(1), v.mean(1)) for p, v in made[i][1].items()}, best=[N.graphs.text(int(N.at(d.chosen)[o, 0])) for o in range(min(O, 4))])
            res.append(r)
            kept[f"{g + 1} {i}"] = MI.pack(d)
            print(json.dumps({k: v for k, v in r.items() if k not in ("best", "by_owner")}), round(time.time() - t0), "s", flush=True)
        deciders.append(made[max(made)][0])                                                  # the line goes on with what the newest improver made
    RD.keep(f"v3_recur_{name}", dict(kept, blind=dark))
    RD.save(f"v3_recur_{name}", dict(field=field, see=kw.get("see", "all"), owners=O, per=per, purse=plan.purse, kids=kids, times=times, chance=show(base), limits=limits(tests), results=res, seconds=round(time.time() - t0), complete=True))
