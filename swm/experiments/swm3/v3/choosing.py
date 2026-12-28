"""Round 14: does listening to a few paid trainings choose the next ones better than one good order for all? python choosing.py NAME 0 ATLAS
Exact replay (swm2/v3gpu/replay.py) on a table of atlas.py. Everything is fitted and tuned on practice problems (three quarters fit, one quarter tunes, then all fit); known and new problems only judge.
fixed: greedy order from practice, per operation or not, whichever tunes better. conditional: Gaussian over the scores of all graphs, conditioned on what was paid. foreign: the same, told the outcomes of another problem with as many classes.
mean: best average first. chance. limit: the graph with the best held score of all."""
import itertools
import json
import sys

import torch

from swm2.v3gpu import contract, keyed as KE, records as RD, replay as RP
from evidence import donors, pair


def load(name, part):
    ds = [RD.load(p) for p in json.load(open(f"{RD.RUNS}/v3_atlas_{name}.json"))["pieces"][part]]
    d = {k: torch.cat([x[k] for x in ds]).cuda() for k in ("held", "loss", "work", "k", "fam")}
    return RP.table(d["held"], d["loss"], d["work"], d["k"]), d


if __name__ == "__main__":
    contract.check()
    name, atlas = sys.argv[1], sys.argv[3]
    print("card", RD.cap(3), "GB", flush=True)
    T, D = {}, {}
    for p in ("practice", "known", "new"):
        T[p], D[p] = load(atlas, p)
    P = T["practice"].P
    mix = torch.randperm(P, generator=torch.Generator().manual_seed(0)).cuda()
    fit, tune, STEPS, SIZES = RP.pick(T["practice"], mix[:P * 3 // 4]), RP.pick(T["practice"], mix[P * 3 // 4:]), 96, (16, 32, 64)
    first = RP.order(fit, STEPS)
    purses = [float(T["practice"].work[:, first[:m]].sum(1).mean()) for m in SIZES]          # what 16, 32 and 64 graphs of the fixed order cost
    score = lambda t, took: float(RP.worth(t, took, purses).mean())
    F = {c: score(tune, RP.order(fit, STEPS, c).expand(tune.P, -1)) for c in (False, True)}
    G = {a: score(tune, RP.play(tune, RP.Gauss(fit, *a), STEPS)) for a in itertools.product((0.05, 0.15, 0.3, 0.5, 0.7), (0.02, 0.05, 0.1), (False, True))}
    c, a = min(F, key=F.get), min(G, key=G.get)
    print("tuned: fixed per operation", c, F, "conditional (shrink, noise, per operation)", a, round(G[a], 4), "worst", round(max(G.values()), 4), flush=True)
    all_, res = T["practice"], {}
    best, gauss, mean = RP.order(all_, STEPS, c), RP.Gauss(all_, *a), all_.s.mean(0).argsort(descending=True)[:STEPS]
    for part in ("known", "new"):
        t, d = T[part], D[part]
        u = KE.uniform(KE.keys("choosing", t.P), "chance", t.G).argsort(1)[:, :STEPS]
        took = {"fixed": best.expand(t.P, -1), "conditional": RP.play(t, gauss, STEPS), "foreign": RP.play(t, gauss, STEPS, told=donors(d["k"])), "mean": mean.expand(t.P, -1), "chance": u}
        w = {k: RP.worth(t, v, purses) for k, v in took.items()}
        w["limit"] = t.loss.gather(1, t.held.argmax(1)[:, None]).expand(-1, len(purses))
        res[part] = dict(loss={k: [round(float(x), 4) for x in v.mean(0)] for k, v in w.items()}, mean={k: round(float(v.mean()), 4) for k, v in w.items()},
                         gain={f"conditional over {k}": pair(w[k].mean(1), w["conditional"].mean(1)) for k in ("fixed", "foreign", "mean", "chance")} | {f"conditional over fixed, {m} graphs": pair(w["fixed"][:, i], w["conditional"][:, i]) for i, m in enumerate(SIZES)},
                         room=pair(w["fixed"].mean(1), w["limit"].mean(1)), by_problem={k: [round(float(x), 4) for x in w[k].mean(1)] for k in ("fixed", "conditional", "foreign")}, families=d["fam"].tolist())
        print(part, json.dumps({k: v for k, v in res[part].items() if k not in ("by_problem", "families")}), flush=True)
    RD.save(f"v3_choosing_{name}", dict(atlas=atlas, graphs=all_.G, purses=purses, sizes=SIZES, tuned=dict(fixed=c, conditional=a), results=res, complete=True))
