"""Is it the edited graphs, or the mixture? (R000044/F91) python edits.py NAME SEEDS MEMORY [problems=64 a seed, P=16 parts=new,known learn=2.0.1.1.0.1 purse=230000 kids=24 ties=1]
One inherited pool of 64 graphs, one learning rule for all, one path: research_episode -> lab.export -> lab.fresh; the same rows, the same order of rows, the same weight keys slot by slot.
  edited      evolution from the pool; the four best by held rows
  repeated    the first of these four in all four slots, each slot with its own weights: a mixture without different structures
  pool        no graph is ever changed; the whole purse goes into further trainings of the 64 (lab.again); the four best by their mean held score
  pool, repeated   the first of these four in all four slots
  pool, once  the four best of the 64 after their first training, nothing more spent
Private labels are read by the judge after deployment only."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, graph as G, lab as LAB, records as RD, teach as T, worlds as W
from arena import remembered
from evidence import pair

if __name__ == "__main__":
    contract.check()
    name, seeds, memory, kw = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    n, problems, P, S, kids = num("rows", 2048), num("problems", 64), num("P", 16), num("first", 64), num("kids", 24)
    plan = LAB.Plan(updates=num("updates", 150), batch=num("batch", 128), purse=num("purse", 230000.0), chunk=num("chunk", 1536), whole=True, learn=LAB.learning(kw.get("learn", "2.0.1.1.0.1")))
    print("card", RD.cap(num("gb", 5)), "GB", flush=True)
    nets, res, t0 = {}, {}, time.time()
    for part in kw.get("parts", "new,known").split(","):
        L, fam = {}, []
        for seed in seeds:
            for q in range(problems // P):
                key, w, env, _ = T.problems(f"edits {seed} {part} {q}", P, W.TRAIN if part == "known" else W.DEVELOP, most=n, ties=bool(num("ties", 1)))
                J = W.Judge(w, 1024)
                fam += [w.name(i) for i in range(P)]

                def deployed(arm, art, spent, tried):
                    d, r = LAB.fresh(art, env, n, plan, key, J), L.setdefault(arm, {})
                    kinds = torch.tensor([float(len({G.canon(t) for t in art.texts[b * art.top:(b + 1) * art.top]})) for b in range(P)])
                    for k, v in (("mixture", d.mix), ("first", d.one), ("mean member", d.each.mean(1)), ("structures", kinds), ("search", spent), ("deployment", d.work), ("all in", spent + d.work), ("tried", tried)):
                        r.setdefault(k, []).append(v.float().cpu())
                    print(part, seed, q, arm, {k: round(float(v[-1].mean()), 4) for k, v in r.items()}, round(time.time() - t0), "s", flush=True)
                pool = lambda: remembered(memory, nets).pick(torch.arange(S, device="cuda").repeat(P))
                start = None
                for arm, policy in (("edited", LAB.evolution()), ("pool", LAB.again())):
                    art, _, N = E.research_episode(None, env, plan, key, policy=policy, memory=pool(), kids=kids, n=n, read=0, J=J)
                    j, tried = art.chosen, (N.held > LAB.NEVER / 2).sum(1)
                    if arm == "pool":
                        j = LAB.averaged(N, S)[0].topk(plan.top, 1).indices
                        assert bool((torch.where(N.parent >= 0, N.parent, 0) < S).all())       # no graph but the 64
                        deployed("pool, once", LAB.export(N, j=N.held[:, :S].topk(plan.top, 1).indices), N.start, torch.full((P,), S))
                    deployed(arm, LAB.export(N, j=j), N.spent, tried)
                    deployed("repeated" if arm == "edited" else "pool, repeated", LAB.export(N, j=j[:, :1].expand(-1, plan.top)), N.spent, tried)
                torch.save(dict(L=L, fam=fam, part=part), f"{RD.RUNS}/v3_edits_{name}_part.pt")
        A = {a: {k: torch.cat(v) for k, v in r.items()} for a, r in L.items()}
        d = {f"edited over {a}": pair(A[a]["mixture"], A["edited"]["mixture"], 8) for a in A if a != "edited"}
        d.update({f"edited over {a}, first member": pair(A[a]["first"], A["edited"]["first"], 8) for a in ("pool", "pool, once")}, **{"four structures over one, pool": pair(A["pool, repeated"]["mixture"], A["pool"]["mixture"], 8)})
        res[part] = dict(mean={a: {k: round(float(v.mean()), 4) for k, v in r.items()} for a, r in A.items()}, results=d, families=fam,
                         by_family={f: {a: round(float(r["mixture"][[i for i, x in enumerate(fam) if x == f]].mean()), 4) for a, r in A.items()} for f in sorted(set(fam))},
                         by_seed={s: {a: round(float(r["mixture"].chunk(len(seeds))[i].mean()), 4) for a, r in A.items()} for i, s in enumerate(seeds)},
                         by_problem={a: {k: [round(float(x), 4) for x in v] for k, v in r.items()} for a, r in A.items()})
        print(part, json.dumps({k: res[part][k] for k in ("mean", "results", "by_family", "by_seed")}), flush=True)
    RD.save(f"v3_edits_{name}", dict(seeds=seeds, memory=memory, problems=problems, learn=list(plan.learn), ties=bool(num("ties", 1)), purse=plan.purse, updates=plan.updates, final=plan.final, kids=kids, results=res, complete=True))
