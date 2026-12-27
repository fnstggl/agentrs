"""The strongest rules without eyes for the job of the lineages: training a prepared improver for M more steps on the mixed practice, so that it becomes a better improver.

Every candidate edits the same development improvers (seeds from 100, never those of a lineage) on the same practice; the descendants edit recipients of the development bench, judged
on ``near``. Successive halving: 40 candidates on 2 improvers, the best 10 and 10 variations of them on 4 others, the best 8 on 10 others. The rule is chosen by the mean gain over the
unedited improver, over all improvers it met, shrunk for their number; AdamW is chosen among its own step sizes (with and without warm-up and decay) in the same way.
The result belongs to one recipe (match.py) and is stored under it; lineages of another recipe refuse it (R000013/F40).
python opponents_line.py FAMILY PREPARED[,PREPARED ..] ROW_LR DEEP M        several preparations of one recipe together give the 16 different editors"""
import hashlib
import json
import sys
import time

import numpy as np
import torch

import match as MA
from prepare import Bench, editor, recipients, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, sources as S

if __name__ == "__main__":
    fam, prepared, lr, deep, M = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    prepared = prepared.split(",")
    infos = [json.load(open(f"{RD.RUNS}/{p}.json")) for p in prepared]
    recipes, chosen = [MA.recipe(i, lr, M, deep, RD.SOURCE) for i in infos], MA.rows(infos, lr)
    if any(x != recipes[0] for x in recipes):
        raise SystemExit("preparations of different recipes")
    F.FAST.update(on=True, unroll=8, again=True)                                            # again: half the memory, the same numbers
    t0, r = time.time(), S.rng("opponents line", fam)
    c, pool = editor(), PO.Pool("practice")
    ds, info = [RD.load(p) for p in prepared], infos[0]
    if any(d["a"] != i["planned"] for d, i in zip(ds, infos)):
        raise SystemExit("only finished development improvers")
    imp = torch.stack([ds[n]["P"][k] for n, k in chosen]).cuda()
    sub, bench = recipients(fam, info["untrained"]), Bench(fam, pool, PO.Pool("near"))
    x = bench(lambda lo, hi: c.bind(imp[lo:hi]), len(imp))
    base = np.array([x["young"], x["mature"]]).mean(0)                                       # the improvers before the edit, number i with set i mod 16
    print("improvers", len(imp), "before", round(float(base.mean()), 4), round(time.time() - t0), "s", flush=True)
    grid = [(l, w) for w in (False, True) for l in (1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2)]
    Z = [R.inverse(lr=l, wd=1e-4, **(dict(warmup=0.05, cool=1.0) if w else {})).numpy() for l, w in grid]
    Z += [np.array(RD.load(f"opponents_{fam}")["universal"]), np.array(RD.load(f"opponents3_{fam}")["searched"])]
    Z += [np.clip(Z[k] + r.normal(0, s, R.D), -1.25, 1.25) for k in (9, 10, 12, 16, 17) for s in (0.15, 0.3)]
    Z += [r.uniform(-1, 1, R.D) for _ in range(40 - len(Z))]
    gain, cost, start = [[] for _ in Z], [0 for _ in Z], bench.practice + bench.judging[0]    # cost: updates behind everything that was ever learned about a candidate

    def meet(who, which):
        """Candidates ``who`` edit the improvers ``which``; 80 rows at a time."""
        pair = [(k, i) for k in who for i in which]
        for lo in range(0, len(pair), 80):
            p = pair[lo:lo + 80]
            q = RC.Pupils(c, imp[[i for _, i in p]], [("line", i) for _, i in p], world(fam, deep=deep, end=info["end"], curved=info["curved"], sub_Q=info["each"], sub_steps=info["length"], broad=tuple(map(tuple, info.get("broad", ()))), slice=1), pool, M, sub, tag="opponents line")
            was = bench.practice + bench.judging[0]
            D = RC.course(F.fixed(torch.as_tensor(np.stack([Z[k] for k, _ in p]), dtype=torch.float32, device="cuda")), q, M)["P"]
            y = bench(lambda a, b: c.bind(torch.nan_to_num(D[a:b])), len(p), sets=[i % 16 for _, i in p])
            for (k, i), g in zip(p, base[[i for _, i in p]] - np.array([y["young"], y["mature"]]).mean(0)):
                gain[k].append(float(g))
                cost[k] += (q.spent + bench.practice + bench.judging[0] - was) // len(p)

    def rank(ks):
        """Mean gain, shrunk towards 0 as if two more improvers without gain had been met."""
        return sorted(ks, key=lambda k: -sum(gain[k]) / (len(gain[k]) + 2))

    def say(what, ks):
        print(what, [(k, round(float(np.mean(gain[k])), 4), len(gain[k])) for k in ks], round(time.time() - t0), "s", flush=True)
    meet(range(40), [0, 1])
    top = rank(range(40))
    say("first", top[:12])
    for k in top[:10]:
        Z.append(np.clip(Z[k] + r.normal(0, 0.15, R.D), -1.25, 1.25))
        gain.append([])
        cost.append(0)
    meet([*top[:10], *range(40, 50)], [2, 3, 4, 5])
    new = rank(range(50))
    say("second", new[:12])
    best_adam = [k for k in rank(range(16))][:3]
    last = list(dict.fromkeys(best_adam + new))[:8]
    meet(last, list(range(6, 16)))
    say("third", rank(last))
    if start + sum(cost) != F.MADE[0]:
        raise SystemExit(f"the bill {start + sum(cost)} is not what was made {F.MADE[0]}")
    a, b = rank([k for k in last if k < 16])[0], rank(last)[0]
    RD.save(MA.name(recipes[0]), dict(recipe=recipes[0], pairs=sum(map(len, gain)), editors=[[prepared[n], infos[n]["rows"][k][1]] for n, k in chosen], preparations={p: hashlib.sha256(d["P"].cpu().numpy().tobytes()).hexdigest()[:16] for p, d in zip(prepared, ds)}, adamw=Z[a].tolist(), adamw_is=grid[a], searched=np.asarray(Z[b], float).tolist(), searched_number=b, tries=len(Z), M=M, deep=deep, prepared=prepared, lr=lr, gains=gain, rules=[np.asarray(z, float).tolist() for z in Z], before=base.tolist(), target_steps=start + sum(cost), updates_before=start, updates_of_each=cost, wall_s=round(time.time() - t0)))
    print("adamw", grid[a], "searched", b, round(time.time() - t0), "s", flush=True)
