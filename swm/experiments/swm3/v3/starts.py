"""Does it help a graph on a new problem to start from what it had learned on another one? python starts.py NAME SEED MEMORY.SET [donors=32 problems=64 each=2 learn=1.3.1.1.1.1 parts=new,known]
The 64 graphs of a memory are trained on ``donors`` practice problems each (1000 updates). On a target every graph is tried ``each`` times (150 updates), the four best by held score are deployed (1000 updates, all rows) from the SAME
kind of start: fresh random weights; carried: the weights of that graph from a donor drawn by chance (no knowledge of mechanisms is used); scrambled: the same numbers in another order within every tensor (their size without their content).
The reader (O, Ob) is always fresh: names of classes mean nothing elsewhere. The donors' training is reported apart: it is paid once for all later problems."""
import json
import os
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, lab as LAB, learn as LE, records as RD, teach as T, worlds as W
from evidence import pair

BODY = ("W", "Wb", "F", "Fb", "P", "C")


def begin(g, prob, problems, classes, key, genes, own=None):
    """Fresh learners; with ``own`` {tensor: [n, ...]} their body starts from these numbers"""
    c = LE.start(g, prob, problems, classes, key, LAB.ruled(genes), "lab")
    for k in BODY if own else ():
        c.P[k].copy_(own[k])
    return c


def scramble(P, key):
    out = {}
    for k in BODY:
        x = P[k].flatten(2)
        out[k] = x.gather(2, KE.uniform(key, ("scramble", k), *x.shape[1:]).argsort(2)).view_as(P[k])
    return out


def answers(c, X, y):
    return LAB.said_by(c, X).gather(2, y[..., None])[..., 0].nan_to_num(-30.0, 30.0, -30.0)


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[4:])
    mem, which = sys.argv[3].split(".")
    D, problems, each, P, n, chunk = int(kw.get("donors", 32)), int(kw.get("problems", 64)), int(kw.get("each", 2)), 16, 2048, int(kw.get("chunk", 2048))
    genes, t0 = tuple(int(x) for x in kw.get("learn", "1.3.1.1.1.1").split(".")), time.time()
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    g64 = G.parse(json.load(open(f"{RD.RUNS}/{mem}.json"))["sets"][which]).to("cuda")
    m, rule = len(g64), lambda k: torch.tensor(genes, device="cuda").expand(k, -1)
    f = f"v3_starts_{name}_bank"
    if os.path.exists(f"{RD.RUNS}/{f}.pt"):
        bank, cost = (lambda d: ({k: v.cuda() for k, v in d["bank"].items()}, d["cost"]))(RD.load(f))
    else:
        got, cost = [], 0.0
        for q in range(D // P):
            key, w, env, _ = T.problems(f"starts {seed} donors {q}", P, W.TRAIN, most=n)
            X, y, _ = env.rows(torch.full((P,), n, device="cuda"))
            prob = torch.arange(P, device="cuda").repeat_interleave(m)
            c = begin(g64.pick(torch.arange(m, device="cuda").repeat(P)), prob, P, env.classes, KE.mix(key[prob] + 7919 * torch.arange(m, device="cuda").repeat(P)), rule(P * m))
            c.learn(X, y, torch.ones_like(y, dtype=torch.float32), LAB.ruled(rule(P * m)), 1000, batch=128, key=key)
            got.append({k: c.P[k].view(P, m, *c.P[k].shape[1:]).nan_to_num(0.0, 0.0, 0.0).clone() for k in BODY})
            cost += float(c.work.sum()) / 1e6
        bank = {k: torch.cat([x[k] for x in got]) for k in BODY}                             # [D, m, ...]
        RD.keep(f, dict(bank={k: v.cpu() for k, v in bank.items()}, cost=cost))
    print("donors", D, "trained", round(time.time() - t0), "s", round(cost), "million operations", flush=True)
    arms, res = ("fresh", "carried", "scrambled"), {}
    for part in kw.get("parts", "new,known").split(","):
        L, fam = {a: dict(mix=[], one=[], held=[], typical=[]) for a in arms}, []
        for q in range(problems // P):
            key, w, env, _ = T.problems(f"starts {seed} {part} {q}", P, W.DEVELOP if part == "new" else W.TRAIN, most=n)
            J, N = W.Judge(w, 1024), LAB.Notes(env, n, key, LAB.Plan(updates=150, batch=128))
            fam += [w.name(b) for b in range(P)]
            M = m * each
            prob, j = torch.arange(P, device="cuda").repeat_interleave(M), torch.arange(m, device="cuda").repeat(each).repeat(P)
            own_key = KE.mix(key[prob] + 7919 * torch.arange(M, device="cuda").repeat(P))
            donor = KE.integers(key, "donor", D, M).flatten()
            X, y, _ = env.rows(torch.full((P,), n, device="cuda"))
            for a in arms:
                def start(i, pr, kk):
                    if a == "fresh":
                        own = None
                    else:
                        own = {k: bank[k][donor[i], j[i]] for k in BODY}
                        own = scramble(own, own_key[i]) if a == "scrambled" else own
                    return begin(g64.pick(j[i]), pr, P, env.classes, kk, rule(len(i)), own)
                held, loss = torch.zeros(P * M, device="cuda"), torch.zeros(P * M, device="cuda")
                for i in torch.arange(P * M, device="cuda").split(chunk):
                    c = start(i, prob[i], own_key[i])
                    c.learn(N.X, N.y, N.w, LAB.ruled(rule(len(i))), 150, batch=128, key=key)
                    held[i], loss[i] = answers(c, N.Xh, N.yh[prob[i]]).mean(1), -answers(c, J.X, J.y[prob[i]]).mean(1)
                top = held.view(P, M).topk(4, 1).indices
                i = (top + torch.arange(P, device="cuda")[:, None] * M).flatten()
                c = start(i, prob[i], KE.mix(own_key[i] + 11))                                # a new learner: only its kind of start is the same
                c.learn(X, y, torch.ones_like(y, dtype=torch.float32), LAB.ruled(rule(len(i))), 1000, batch=128, key=KE.mix(key + 13))
                z = answers(c, J.X, J.y[prob[i]]).view(P, 4, -1)
                for k, v in (("mix", -(torch.logsumexp(z, 1) - torch.log(torch.tensor(4.0))).mean(1)), ("one", -z[:, 0].mean(1)), ("held", -held.view(P, M).max(1).values), ("typical", loss.view(P, M).median(1).values)):
                    L[a][k].append(v.cpu())
            print(part, q, {a: round(float(L[a]["mix"][-1].mean()), 4) for a in arms}, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        V = {a: {k: torch.cat(v) for k, v in x.items()} for a, x in L.items()}
        res[part] = dict(loss={a: {k: round(float(v.mean()), 4) for k, v in x.items()} for a, x in V.items()}, gain={f"carried over {b}": pair(V[b]["mix"], V["carried"]["mix"], 8) for b in ("fresh", "scrambled")} | {"scrambled over fresh": pair(V["fresh"]["mix"], V["scrambled"]["mix"], 8)},
                         typical={f"carried over {b}": pair(V[b]["typical"], V["carried"]["typical"], 8) for b in ("fresh", "scrambled")},
                         by_family={x: {a: round(float(V[a]["mix"][[i for i, y_ in enumerate(fam) if y_ == x]].mean()), 4) for a in arms} for x in sorted(set(fam))}, by_problem={a: [round(float(v), 4) for v in V[a]["mix"]] for a in arms}, families=fam)
        print(part, json.dumps({k: v for k, v in res[part].items() if k not in ("by_problem", "families")}), flush=True)
    RD.save(f"v3_starts_{name}", dict(memory=mem, set=which, donors=D, each=each, learn=list(genes), donors_cost=round(cost), problems=problems, results=res, complete=True))
