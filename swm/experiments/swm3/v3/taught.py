"""What is a graph worth when its weights are learned on past problems of the same mechanism? python taught.py NAME SEED CHOICE [past=64 held=16 rows=32 steps=300 E=4 judged=128 graphs=64 lr=0.005 families=new|all|a,b]
Past problems give only their public rows. Every graph learns one set of weights for the mechanism (pooled.py), stopped by the past problems that were held back. New problems are then solved on these features.
Judged by private rows of ``judged`` other problems: mixtures weighted by each problem's own leave-one-out scores. Compared with the same graphs with random weights and a prior fitted to the past (round 6), and with the usual shapes."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, pooled as PO, records as RD, rivals as RV, solve as SO, worlds as W
from domain import answer, domain, prior, run
from evidence import pair
from read import Library

if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    past, held, n, steps, Es, judged, most = (int(kw.get(k, v)) for k, v in (("past", 64), ("held", 16), ("rows", 32), ("steps", 300), ("E", 4), ("judged", 128), ("graphs", 64)))
    lr, f = float(kw.get("lr", 0.005)), kw.get("families", "new")
    fams = W.DEVELOP if f == "new" else W.DEVELOP + W.TRAIN if f == "all" else tuple(f.split(","))
    print("card", RD.cap(7), "GB", flush=True)
    texts = [G.canon(lib.graphs.text(i)) for i in range(len(lib.graphs))]
    order = [texts.index(G.canon(t)) for t in json.load(open(f"{RD.RUNS}/v3_portfolio_port0b.json"))["sets"]["one for all"]["graphs"] if G.canon(t) in texts][:most]
    usual = RV.usual().to("cuda")
    U = len(usual)
    g = G.Graphs.cat([usual, lib.graphs.pick(torch.tensor([i for i in order if texts[i] not in {G.canon(usual.text(j)) for j in range(U)}], device="cuda"))])
    M, res = len(g), {}
    names = [g.text(i) for i in range(M)]
    print(M, "graphs, of them usual shapes", U, flush=True)
    for fam in fams:
        t0 = time.time()
        A, B = domain(fam, f"domain {seed} past", past, n), domain(fam, f"domain {seed} judged", judged, n)
        tr, he, jd = torch.arange(past - held, device="cuda"), torch.arange(past - held, past, device="cuda"), torch.arange(judged, device="cuda")
        o0, _ = run(g, A, "untaught")
        ob, sb = run(g, B, "untaught", q=True)
        own, said, hold, first, work = [], [], [], [], 0.0
        for i in torch.arange(M, device="cuda").split(24):
            s = PO.Shared(g.pick(i), KE.keys(f"taught {name} {seed} {fam} {int(i[0])}", len(i)), Es)
            c = s.learn(A, tr, he, KE.keys(f"taught {name} {seed} {fam} batches", 1), steps, lr)
            own.append(s.rows(A, he)[0])
            o, a = s.rows(B, jd, B.J.X, B.J.y)
            said.append((o.half(), a.half()))
            hold.append(s.judge(A, he))
            first.append(c[0])
            work += float(s.cost(n, held * (steps // 25), steps).sum()) / 1e6
        own, hold, first = torch.cat(own), torch.cat(hold), torch.cat(first)
        ot, st = torch.cat([x[0] for x in said]), torch.cat([x[1] for x in said])
        z, one = torch.zeros(M, device="cuda"), lambda a, i: -a[i].float().mean(1)
        each, each0 = -st.float().mean((1, 2)), -sb.float().mean((1, 2))
        r = {"random weights": answer(ob, sb, z), "random weights, prior of the past": answer(ob, sb, prior(o0)), "taught, all": answer(ot, st, z), "taught, prior of the held": answer(ot, st, prior(own)), "taught, best one by the held": one(st, hold.argmin()),
             "taught usual shapes": answer(ot[:U], st[:U], z[:U]), "taught usual, best one by the held": one(st, hold[:U].argmin()), "taught, eight best by the held": answer(*(x[hold.topk(8, largest=False).indices] for x in (ot, st)), z[:8]),
             "taught and random": answer(torch.cat([ot, ob]), torch.cat([st, sb]), torch.zeros(2 * M, device="cuda")), "best taught, known to the judge": one(st, each.argmin())}
        rk = lambda v: v.argsort().argsort().float()
        res[fam] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain={k: pair(r["random weights, prior of the past"], v) for k, v in r.items()},
                        graphs=dict(spread_taught=round(float(each.std()), 4), spread_random=round(float(each0.std()), 4), lowered=round(float((each0 - each).mean()), 4), held_before=round(float(first.mean()), 4), held_after=round(float(hold.mean()), 4),
                                    order_held_judged=round(float(torch.corrcoef(torch.stack([rk(hold), rk(each)]))[0, 1]), 3), order_random_taught=round(float(torch.corrcoef(torch.stack([rk(each0), rk(each)]))[0, 1]), 3)),
                        best=[names[int(i)] for i in each.topk(3, largest=False).indices], each=[round(float(x), 4) for x in each], each_random=[round(float(x), 4) for x in each0], work=round(work), seconds=round(time.time() - t0))
        print(fam, json.dumps({k: v for k, v in res[fam].items() if k not in ("each", "each_random")}), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_taught_{name}", dict(choice=sys.argv[3], past=past, held=held, rows=n, steps=steps, E=Es, lr=lr, graphs=names, results=res, complete=True))
