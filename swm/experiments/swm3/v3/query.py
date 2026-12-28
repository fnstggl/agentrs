"""Is a chosen label worth more than a label by chance? python query.py NAME SEED MEMORY [problems=64 P=16 parts=new steps=256,512,1024,2048 further=4096,8192 learn=2.0.1.1.0.1]
No learned part: the usual ordinary ways of choosing, to see whether this regime has anything to learn. Everybody starts with the same 256 rows by chance; at each step the 64 first graphs are tried on what was bought, the four best are
trained on all of it (1000 updates) and judged privately, and the same four answer the pool of unlabelled inputs.
  chance   the next rows are taken blindly (and on to ``further``: what labels are worth at all)
  split    rows about which the four disagree (shop.disagreement), drawn in proportion
  half     half of the new rows blindly, half by disagreement"""
import copy
import json
import sys
import time

import torch

from swm2.v3gpu import contract, keyed as KE, lab as LAB, records as RD, shop as SH, teach as T, worlds as W
from arena import remembered
from evidence import pair

if __name__ == "__main__":
    contract.check()
    name, seed, memory, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    problems, P, S, pool = num("problems", 64), num("P", 16), num("first", 64), num("pool", 16384)
    steps, further = ([int(x) for x in kw.get(k, v).split(",") if x] for k, v in (("steps", "256,512,1024,2048"), ("further", "4096,8192")))
    plan = LAB.Plan(updates=num("updates", 150), batch=num("batch", 128), purse=1e12, chunk=num("chunk", 1536), whole=True, learn=LAB.learning(kw.get("learn", "2.0.1.1.0.1")))
    print("card", RD.cap(num("gb", 5)), "GB", flush=True)
    nets, res, t0 = {}, {}, time.time()
    for part in kw.get("parts", "new").split(","):
        L, fam = {}, []
        for q in range(problems // P):
            key = KE.keys(f"query {seed} {part} {q}", P)
            w = W.World(key, W.TRAIN if part == "known" else W.DEVELOP, (0.0, 0.05, 0.1))
            J, first = W.Judge(w, 1024), remembered(memory, nets).pick(torch.arange(S, device="cuda").repeat(P))
            fam += [w.name(i) for i in range(P)]
            begun = SH.Shop(w, pool)
            begun.buy(torch.arange(steps[0], device="cuda").expand(P, -1), blind=True)
            common = None                                                                    # the first step is the same for all: done once
            for arm in ("chance", "split", "half"):
                shop = copy.copy(begun)
                for n in steps + (further if arm == "chance" else []):
                    if n == steps[0] and common:
                        L.setdefault(arm, {}).setdefault(n, []).append(common[0])
                        score = common[1]
                        continue
                    if n > shop.most:
                        m = n - shop.most
                        blind = m if arm == "chance" else m // 2 if arm == "half" else 0
                        if blind:
                            u = KE.uniform(key, ("blind", n), pool).masked_fill(~shop.free(), 2.0)
                            shop.buy(u.argsort(1)[:, :blind], blind=True)
                        if m > blind:
                            shop.buy(SH.drawn(score, shop.free(), m - blind, key, ("chosen", n)))
                    shop.hold(plan.held, key)
                    N = LAB.run(shop, n, key, plan, first, None, rounds=0, J=J)
                    d = LAB.fresh(LAB.export(N), shop, n, plan, key, J)
                    a = torch.cat([LAB.said_by(c, shop.X) for c in d.learners])
                    score = SH.disagreement(a.view(P, plan.top, pool, -1))
                    L.setdefault(arm, {}).setdefault(n, []).append(d.mix.cpu())
                    common = common or (d.mix.cpu(), score)
                    print(part, q, arm, n, "loss", round(float(d.mix.mean()), 4), "rows held", int(shop.back.sum(1)[0]), "disagreement in the pool", round(float(score.mean()), 4), round(time.time() - t0), "s", flush=True)
                    del a, d, N
            torch.save(dict(L=L, fam=fam, part=part), f"{RD.RUNS}/v3_query_{name}_part.pt")
        A = {a: {n: torch.cat(v) for n, v in r.items()} for a, r in L.items()}
        res[part] = dict(loss={a: {n: round(float(v.mean()), 4) for n, v in r.items()} for a, r in A.items()}, families=fam,
                         over_chance={a: {n: pair(A["chance"][n], A[a][n], 8) for n in steps[1:]} for a in ("split", "half")},
                         labels={f"{b} over {a}": pair(A["chance"][a], A["chance"][b], 8) for a, b in zip(steps + further, (steps + further)[1:])},
                         by_family={f: {a: {n: round(float(v[[i for i, x in enumerate(fam) if x == f]].mean()), 4) for n, v in r.items()} for a, r in A.items()} for f in sorted(set(fam))},
                         by_problem={a: {n: [round(float(x), 4) for x in v] for n, v in r.items()} for a, r in A.items()})
        print(part, json.dumps({k: res[part][k] for k in ("loss", "over_chance", "labels", "by_family")}), flush=True)
    RD.save(f"v3_query_{name}", dict(seed=seed, memory=memory, problems=problems, pool=pool, steps=steps, further=further, learn=list(plan.learn), results=res, complete=True))
