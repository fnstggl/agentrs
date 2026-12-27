"""The strongest rules without eyes for the job of the lineages: training a prepared improver for M more steps on the mixed practice, so that it becomes (a) a better improver of
researchers, (b) a better trainer of networks itself. The two are searched together and win separately.

Every candidate edits the same development improvers (seeds from 100, never those of a lineage) on the same practice; the descendants edit recipients of the development bench and train
networks of the pool ``near``. Successive halving (match.select): 40 candidates on 2 improvers, the best 10 and 10 variations of them on 4 others, the best 8 on 10 others; gains over the
unedited improver, shrunk for the number of improvers met. The result belongs to one recipe (match.py), is stored under it, and is checked by running the selection again on the stored gains.
python opponents_line.py FAMILY PREPARED[,PREPARED ..] ROW_LR DEEP M        several preparations of one recipe together give the 16 different editors"""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

import match as MA
from prepare import Bench, editor, networks, recipients, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, sources as S

AT_ONCE = 80
stream = lambda fam: S.rng("opponents line", fam)                                            # the generator of a search; its check gets a fresh copy


def given(fam):
    grid = [(l, w) for w in (False, True) for l in (1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2)]
    return grid, [R.inverse(lr=l, wd=1e-4, **(dict(warmup=0.05, cool=1.0) if w else {})).tolist() for l, w in grid] + [list(RD.load(f"opponents_{fam}")["universal"]), list(RD.load(f"opponents3_{fam}")["searched"])]


def facts(fam, search):
    """What a stored search is compared with, from other files than its own (R000015/F46)."""
    prep = {}
    for p in {p for p, _ in search["editors"]}:
        try:
            prep[p] = (json.load(open(f"{RD.RUNS}/{p}.json"))["rows"], weights(RD.load(p)))
        except FileNotFoundError:
            pass
    return {"given": given(fam)[1], "preparations": prep, "receipts": [json.load(open(x)) for x in sorted(glob.glob(f"{RD.RUNS}/attempt_search_{MA.name(search['recipe'])}_*.json"))]}


def weights(d):
    return hashlib.sha256(d["P"].cpu().numpy().tobytes()).hexdigest()[:16]


class Receipt:
    """A file of its own for every try at a search: written before its first update, closed with the counter of the process whatever happens."""

    def __init__(self, recipe):
        self.x = {"kind": "search", "name": MA.name(recipe), "generation": 0, "attempt": os.urandom(6).hex(), "finished": False, "updates_made": None, "pairs": 0, "content": None, "begun": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.file, self.made = "attempt_{kind}_{name}_{generation}_{attempt}".format(**self.x), F.MADE[0]
        RD.save(self.file, self.x)

    def __enter__(self):
        return self.x

    def __exit__(self, kind, *_):
        self.x.update(finished=kind is None, updates_made=F.MADE[0] - self.made, ended=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        RD.save(self.file, self.x)


def main():
    fam, prepared, lr, deep, M, t0 = sys.argv[1], sys.argv[2].split(","), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), time.time()
    infos = [json.load(open(f"{RD.RUNS}/{p}.json")) for p in prepared]
    recipes, chosen = [MA.recipe(i, lr, M, deep, RD.SOURCE) for i in infos], MA.rows(infos, lr)
    if any(x != recipes[0] for x in recipes) or recipes[0]["family"] != fam:
        raise SystemExit("preparations of different recipes, or of another family")
    F.FAST.update(on=True, unroll=8, again=True)                                            # again: half the memory, the same numbers
    c, pool, near = editor(), PO.Pool("practice"), PO.Pool("near")
    ds, info = [RD.load(p) for p in prepared], infos[0]
    with Receipt(recipes[0]) as receipt:
        search(fam, prepared, infos, ds, chosen, recipes[0], M, deep, lr, c, pool, near, receipt, t0)
    stored = json.load(open(f"{RD.RUNS}/{MA.name(recipes[0])}.json"))                        # from disk, as the lineages will read it, against receipts and preparations
    print("checked against receipts, preparations and the initial grid; all tries together made", MA.matches(stored, facts(fam, stored)), "updates", flush=True)


def search(fam, prepared, infos, ds, chosen, recipe, M, deep, lr, c, pool, near, receipt, t0):
    info = infos[0]
    if any(d["a"] != i["planned"] for d, i in zip(ds, infos)):
        raise SystemExit("only finished development improvers")
    imp = torch.stack([ds[n]["P"][k] for n, k in chosen]).cuda()
    sub, bench = recipients(fam, info["untrained"]), Bench(fam, pool, near)

    def judge(P, sets):
        """[improvers] by what they make of researchers, and by the loss of networks they train."""
        y = bench(lambda a, b: c.bind(torch.nan_to_num(P[a:b])), len(P), sets=sets)
        net = [networks(c.bind(torch.nan_to_num(x)), len(x), near, fam, bench.judging) for x in P.split(16)]
        return {"worth": np.array([y["young"], y["mature"]]).mean(0), "networks": np.concatenate(net)}
    base, cost, before = judge(imp, list(range(len(imp)))), {}, None
    before = bench.practice + bench.judging[0]                                               # updates behind everything that was ever learned about a candidate start here
    print("improvers", len(imp), "before", {k: round(float(v.mean()), 4) for k, v in base.items()}, round(time.time() - t0), "s", flush=True)

    def meet(Z, who, which):
        """Candidates ``who`` edit the improvers ``which``; AT_ONCE rows at a time."""
        pair, out = [(k, i) for k in who for i in which], {w: [] for w in MA.WANTED}
        for lo in range(0, len(pair), AT_ONCE):
            p = pair[lo:lo + AT_ONCE]
            e, was = [i for _, i in p], bench.practice + bench.judging[0]
            q = RC.Pupils(c, imp[e], [("line", i) for i in e], world(fam, deep=deep, end=info["end"], curved=info["curved"], sub_Q=info["each"], sub_steps=info["length"], broad=tuple(map(tuple, info.get("broad", ()))), slice=1), pool, M, sub, tag="opponents line")
            y = judge(RC.course(F.fixed(torch.as_tensor(np.stack([Z[k] for k, _ in p]), dtype=torch.float32, device="cuda")), q, M)["P"], e)
            for w in out:
                out[w] += (base[w][e] - y[w]).tolist()
            for k, _ in p:
                cost[k] = cost.get(k, 0) + (q.spent + bench.practice + bench.judging[0] - was) // len(p)
        return {w: np.reshape(v, (len(who), len(which))) for w, v in out.items()}

    def say(what, ks, gain):
        print(what, [(k, len(gain["worth"][k]), *(round(float(np.mean(gain[w][k])), 4) for w in MA.WANTED)) for k in ks], round(time.time() - t0), "s", flush=True)
    grid, base_rules = given(fam)
    Z, met, gain, win = MA.select(stream(fam), base_rules, meet, say)
    if before + sum(cost.values()) != F.MADE[0]:
        raise SystemExit(f"the bill {before + sum(cost.values())} is not what was made {F.MADE[0]}")
    at = {w: [0] * len(Z) for w in MA.WANTED}
    flat = {w: [] for w in MA.WANTED}
    for k, _ in met:                                                                         # gains in the order of the pairs
        for w in MA.WANTED:
            flat[w].append(gain[w][k][at[w][k]])
            at[w][k] += 1
    out = dict(recipe=recipe, given=base_rules, rules=[np.asarray(z, float).tolist() for z in Z], met=met, gains=flat, winners=win, editors=[[prepared[n], infos[n]["rows"][k][1]] for n, k in chosen], before={k: v.tolist() for k, v in base.items()},
               preparations={p: weights(d) for p, d in zip(prepared, ds)}, adamw_is={w: grid[x["adamw"]] for w, x in win.items()}, tries=len(Z), cost=[cost.get(k, 0) for k in range(len(Z))], updates_before=before,
               target_steps=before + sum(cost.values()), wall_s=round(time.time() - t0))
    MA.fits(json.loads(json.dumps(out)), recipe, stream(fam))                            # what is stored passes the check that lineages will make
    RD.save(MA.name(recipe), out)
    receipt.update(pairs=len(met), content=MA.content(out))
    print(MA.name(recipe), {w: (x, out["adamw_is"][w]) for w, x in win.items()}, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
