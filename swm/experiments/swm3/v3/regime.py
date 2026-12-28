"""From how many rows on is a graph something worth discovering? python regime.py NAME SEED CHOICE [problems=24 rows=128,512,2048 updates=400 chance=32 parts=known,new]
The same graphs for every problem: 9 usual shapes, the fixed set, and graphs by chance. Each is trained by descent (ordinary rule) on seven eighths of the rows, and solved with random inner weights on all of them.
Private rows are split: one half finds what is best (the limit), the other judges everything. "fixed": best mean over the other half of the problems."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, learn as LE, records as RD, rivals as RV, solve as SO, teach as T, worlds as W
from evidence import pair
from read import Library

if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    P, ns, ups, ch = int(kw.get("problems", 24)), [int(x) for x in kw.get("rows", "128,512,2048").split(",")], int(kw.get("updates", 400)), int(kw.get("chance", 32))
    print("card", RD.cap(7), "GB", flush=True)
    texts = [G.canon(lib.graphs.text(i)) for i in range(len(lib.graphs))]
    order = [texts.index(G.canon(t)) for t in json.load(open(f"{RD.RUNS}/v3_portfolio_port0b.json"))["sets"]["one for all"]["graphs"] if G.canon(t) in texts][:55]
    us = RV.usual().to("cuda")
    g = G.Graphs.cat([us, lib.graphs.pick(torch.tensor(order, device="cuda")), G.randomly(KE.keys(f"regime {seed}", ch), name="search")])
    M, U, res = len(g), len(us), {}
    kind = ["usual"] * U + ["fixed set"] * len(order) + ["chance"] * ch
    for part, fams in [x for x in (("known", W.TRAIN), ("new", W.DEVELOP)) if x[0] in kw.get("parts", "known,new").split(",")]:
        key, w, env, _ = T.problems(f"regime {seed} {part}", P, fams, most=max(ns))
        J = W.Judge(w, 1024, "regime judge")
        for n in ns:
            t0, A, S, H, sc = time.time(), [], [], [], []
            for b in range(P):
                e = env.pick(torch.tensor([b], device="cuda"))
                X, y, on = e.rows(torch.tensor([n], device="cuda"))
                back = torch.zeros(1, n, device="cuda")
                back[:, KE.uniform(key[b:b + 1], "held back", n)[0].argsort()[:n // 8]] = 1.0
                a, h = [], []
                for i in torch.arange(M, device="cuda").split(24 if n > 512 else 96):
                    r = LE.rule(len(i), "cuda", **{**RV.RULE, "wd": RV.RULE["wd"] * 128 / n})                # the pull towards zero is worth as many rows everywhere
                    c = LE.start(g.pick(i), torch.zeros(len(i), dtype=torch.long, device="cuda"), 1, e.classes, KE.sub(key[b:b + 1], M)[i], r, f"regime {n}")
                    c.learn(X, y, 1.0 - back, r, ups)
                    h.append((-c.nll(X, y) * back).sum(1))
                    a.append(-c.nll(J.X[b:b + 1], J.y[b:b + 1]))
                A.append(torch.cat(a))
                H.append(torch.cat(h))
                s, q = [], []
                for i in torch.arange(M, device="cuda").split(8 if n > 512 else 48):
                    f = SO.Fit(g.pick(i), torch.zeros(len(i), dtype=torch.long, device="cuda"), X, y, on, e.classes, KE.sub(key[b:b + 1], M)[i], "regime", J.X[b:b + 1], chunk=8 if n > 512 else 48)
                    q.append(f.said.gather(2, J.y[b][None, :, None].expand(len(i), -1, 1))[..., 0])
                    s.append(f.score)
                S.append(torch.cat(q))
                sc.append(torch.cat(s))
            A, S, H, sc = torch.stack(A), torch.stack(S), torch.stack(H), torch.stack(sc)      # [P, M, rows] log probabilities of the truth; [P, M] summed over the held rows; scores
            a1, a2, s2 = -A[..., :512].mean(2), -A[..., 512:].mean(2), -S[..., 512:].mean(2)
            even, at = torch.arange(P, device="cuda") % 2 == 0, lambda v, j: v.gather(1, j[:, None])[:, 0]
            other = lambda v, m=M: torch.where(even, v[~even][:, :m].mean(0).argmin(), v[even][:, :m].mean(0).argmin())
            mix = lambda lw, x: -torch.logsumexp(torch.log_softmax(lw, 1)[..., None] + x[..., 512:], 1).mean(1)
            r = {"trained: best usual shape": at(a2, other(a2, U)), "trained: best fixed graph": at(a2, other(a2)), "trained: chosen by held rows": at(a2, H.argmax(1)), "trained: usual, chosen by held rows": at(a2, H[:, :U].argmax(1)), "trained: limit": at(a2, a1.argmin(1)),
                 "trained: mixture": mix(H, A), "trained: mixture of usual shapes": mix(H[:, :U], A[:, :U]), "solved: mixture": mix(SO.SURE * n * sc, S), "solved: chosen by score": at(s2, sc.argmax(1)), "both mixtures, half each": -(torch.logaddexp(
                     torch.logsumexp(torch.log_softmax(H, 1)[..., None] + A[..., 512:], 1), torch.logsumexp(torch.log_softmax(SO.SURE * n * sc, 1)[..., None] + S[..., 512:], 1)) - 0.6931472).mean(1), "even odds": torch.log(env.k.float())}
            res[f"{part} {n}"] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain_over_solved_mixture={k: pair(r["solved: mixture"], v) for k, v in r.items() if k.startswith(("trained", "both"))},
                                      spread_within=dict(trained=round(float(a2.std(1).mean()), 4), solved=round(float(s2.std(1).mean()), 4)), limit_over_fixed=pair(r["trained: best fixed graph"], r["trained: limit"]), chosen_over_fixed=pair(r["trained: best fixed graph"], r["trained: chosen by held rows"]),
                                      best_kind={k: sum(kind[int(j)] == k for j in a1.argmin(1)) for k in ("usual", "fixed set", "chance")}, seconds=round(time.time() - t0))
            print(part, n, json.dumps(res[f"{part} {n}"]), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_regime_{name}", dict(choice=sys.argv[3], problems=P, updates=ups, graphs=[g.text(i) for i in range(M)], kinds=kind, results=res, complete=True))
