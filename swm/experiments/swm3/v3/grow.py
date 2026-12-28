"""Does inventing go on paying when evidence is plentiful and trainings are what is scarce? python grow.py NAME SEED CHOICE [rows=2048 problems=16 generations=4 kids=48 updates=300 batch=128 parts=known,new]
Every problem starts from the 64 fixed graphs, trained (minibatches) on three quarters of the rows and scored on the rest. Then, for the same number of further trainings:
  evolution   children of the graphs with the best held scores of THIS problem, rewritten from some node on
  library     the graphs of the library that were not tried yet, then chance
  chance      graphs by chance
After every generation: the graph with the best held score and the mixture weighted by held scores, on 1024 private rows. "again": the best graph's work is repeated by a fresh learner."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, learn as LE, records as RD, rivals as RV, teach as T, worlds as W
from evidence import pair
from read import Library


def train(g, prob, env, X, y, w, J, key, ups, b, tag, chunk=1536, rule=None):
    """-> held score [N], private log probabilities [N, q], operations [N]; w [B, n]: 1 for rows to train on, 0 for held rows"""
    h, a, k, B = [], [], [], env.B
    for i in torch.arange(len(g), device="cuda").split(chunk):
        r = LE.rule(len(i), "cuda", **{**RV.RULE, "lr": 0.01, "wd": 0.5, **(rule or {})})
        c = LE.start(g.pick(i), prob[i], B, env.classes, KE.mix(key[prob[i]] + KE.phase(tag) + 7919 * i), r, "grow")
        c.learn(X, y, w, r, ups, batch=b, key=KE.mix(key + KE.phase(tag)))
        k.append(c.work.clone())
        h.append(-(c.nll(X, y) * (1 - w)[prob[i]]).sum(1) / (1 - w)[prob[i]].sum(1).clamp(min=1))
        a.append(-c.nll(J.X, J.y).half())
    return torch.cat(h), torch.cat(a), torch.cat(k)


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    n, P, gens, kids, ups, b = (int(kw.get(k, v)) for k, v in (("rows", 2048), ("problems", 16), ("generations", 4), ("kids", 48), ("updates", 300), ("batch", 128)))
    print("card", RD.cap(7), "GB", flush=True)
    texts = [G.canon(lib.graphs.text(i)) for i in range(len(lib.graphs))]
    order = [texts.index(G.canon(t)) for t in json.load(open(f"{RD.RUNS}/v3_portfolio_port0b.json"))["sets"]["one for all"]["graphs"] if G.canon(t) in texts]
    first, rest = order[:64], [i for i in range(len(texts)) if i not in order[:64]]
    ix, res = lambda v: torch.tensor(v, device="cuda"), {}
    for part in kw.get("parts", "known,new").split(","):
        key, w_, env, _ = T.problems(f"grow {seed} {part}", P, W.TRAIN if part == "known" else W.DEVELOP, most=n)
        J = W.Judge(w_, 1024)
        X, y, on = env.rows(torch.full((P,), n, device="cuda"))
        w = (KE.uniform(key, "held back", n).argsort(1).argsort(1) >= n // 4).float()
        t0, S = time.time(), len(first)
        pr = torch.arange(P, device="cuda").repeat_interleave(S)
        g0 = lib.graphs.pick(ix(first).repeat(P))
        h0, a0, k0 = train(g0, pr, env, X, y, w, J, key, ups, b, "first")
        print(part, "first", round(time.time() - t0), "s", round(float(k0.mean()) / 1e6), "million operations each", flush=True)
        arms, out = {a: dict(g=[g0], h=[h0.view(P, S)], a=[a0.view(P, S, -1)]) for a in ("evolution", "library", "chance")}, {}

        def see(arm, t):
            D = arms[arm]
            h, a = torch.cat(D["h"], 1), torch.cat(D["a"], 1).float()
            r = dict(chosen=-a.mean(2).gather(1, h.argmax(1)[:, None])[:, 0], mixture=-torch.logsumexp(torch.log_softmax(h * (n // 4), 1)[..., None] + a, 1).mean(1), soft=-torch.logsumexp(torch.log_softmax(h * 100, 1)[..., None] + a, 1).mean(1),
                     limit=-a[..., :512].mean(2).max(1).values * 0 - a[..., 512:].mean(2).gather(1, a[..., :512].mean(2).argmax(1)[:, None])[:, 0])
            out[f"{arm} {t}"] = {k: v.cpu() for k, v in r.items()}
        see("evolution", 0)
        for t in range(1, gens + 1):
            for arm, D in arms.items():
                k = KE.sub(KE.mix(key + KE.phase((arm, t))), kids)
                if arm == "chance":
                    c = G.randomly(k, name="search")
                elif arm == "library":
                    j = [rest[(t - 1) * kids + x] if (t - 1) * kids + x < len(rest) else -1 for x in range(kids)]
                    c = G.Graphs.cat([lib.graphs, G.randomly(k, name="search")]).pick(torch.stack([ix([v if v >= 0 else len(texts) + p * kids + x for x, v in enumerate(j)]) for p in range(P)]).flatten())
                else:
                    h = torch.cat(D["h"], 1)
                    m = h.shape[1]
                    top = h.topk(12, 1).indices                                              # the twelve best parents, better ones more often
                    pick = top.gather(1, (KE.uniform(k, "parent").view(P, kids) ** 2 * 12).long().clamp(max=11))
                    allg, sizes = G.Graphs.cat(D["g"]), [x.shape[1] for x in D["h"]]
                    base, at = torch.zeros_like(pick), 0
                    for s, off in zip(sizes, torch.tensor([0] + sizes[:-1]).cumsum(0).tolist()):
                        inside = (pick >= off) & (pick < off + s)
                        base = torch.where(inside, at + torch.arange(P, device="cuda")[:, None] * s + pick - off, base)
                        at += P * s
                    c = G.randomly(k, name="child", base=allg.pick(base.flatten()), cut=1 + KE.integers(k, "cut", G.N - 1))
                h, a, _ = train(c, torch.arange(P, device="cuda").repeat_interleave(kids), env, X, y, w, J, key, ups, b, f"{arm} {t}")
                D["g"].append(c)
                D["h"].append(h.view(P, kids))
                D["a"].append(a.view(P, kids, -1))
                see(arm, t)
            print(part, t, {a: {k: round(float(v.mean()), 4) for k, v in out[f"{a} {t}"].items()} for a in arms}, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        res[part] = dict(loss={k: {x: round(float(v.mean()), 4) for x, v in r.items()} for k, r in out.items()},
                         gain={f"{a}, {k}": pair(out["evolution 0"][k], out[f"{a} {gens}"][k], 8) for a in arms for k in ("chosen", "mixture", "soft", "limit")},
                         evolution_over={f"{a}, {k}": pair(out[f"{a} {gens}"][k], out[f"evolution {gens}"][k], 8) for a in ("library", "chance") for k in ("chosen", "mixture", "soft", "limit")}, by_problem={k: [round(float(x), 4) for x in r["chosen"]] for k, r in out.items()},
                         families=[w_.name(i) for i in range(P)], operations=float(k0.mean()) / 1e6)
        print(part, json.dumps({k: res[part][k] for k in ("gain", "evolution_over")}), flush=True)
    RD.save(f"v3_grow_{name}", dict(choice=sys.argv[3], rows=n, problems=P, generations=gens, kids=kids, updates=ups, batch=b, results=res, complete=True))
