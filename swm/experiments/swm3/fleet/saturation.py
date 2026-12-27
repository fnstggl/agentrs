"""Does it matter WHO improves an improver, and for how long? In the first lineages from weak ancestors one generation of 64 steps brought every improver to the same worth and the next two
added nothing, whoever edited. If the job is saturated at 64 steps, no lineage can show recursion there. Here the same improvers are edited for 4 to 64 steps by different editors: the
weak ancestor itself, its first descendant (0.010 better as improver of researchers), prepared editors, and AdamW with four step sizes. Development: trial lineages, bench, pool ``near``.
python saturation.py FAMILY LINEAGES PREPARED ROW_LR"""
import json
import sys
import time

import numpy as np
import torch
from scipy import stats

from prepare import Bench, editor, recipients, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

LENGTHS, LRS, N = (4, 8, 16, 32, 64), (1e-3, 3e-3, 1e-2, 3e-2), 8


def test(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return [round(float(x), 5) for x in (d.mean(), d.mean() - h, d.mean() + h)] + [int((d > 0).sum())]


if __name__ == "__main__":
    fam, name, prepared, lr, t0 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), time.time()
    F.FAST.update(on=True, unroll=8, again=True)
    c, pool, info = editor(), PO.Pool("practice"), json.load(open(f"{RD.RUNS}/{prepared}.json"))
    use = [i for i, (l, _) in enumerate(info["rows"]) if abs(l - lr) < 1e-9][:N]
    I0, I1 = (RD.load(f"lineages_{name}_{g}")["S"]["cur"].cuda() for g in (0, 1))
    good = RD.load(prepared)["P"][use].cuda()
    assert len(I0) == len(I1) == len(good) == N
    sub, bench = recipients(fam, 0.5), Bench(fam, pool, PO.Pool("near"))
    before = {k: np.array([x["young"], x["mature"]]).mean(0) for k, x in (("I0", bench(lambda a, b: c.bind(I0[a:b]), N)), ("I1", bench(lambda a, b: c.bind(I1[a:b]), N)))}
    learned = {"I0": I0, "I1": I1, "prepared": good}
    out = {"before": {k: v.tolist() for k, v in before.items()}, "after": {}, "about": dict(lineages=name, prepared=prepared, lr=lr, lengths=LENGTHS)}
    print("loss after the edits of an improver:", {k: round(float(v.mean()), 4) for k, v in before.items()}, round(time.time() - t0), "s", flush=True)
    for job, start in (("I0", I0), ("I1", I1)):
        out["after"][job] = {}
        for M in LENGTHS:
            loss = {}
            for who in [*learned, *LRS]:                                                     # the same practice problems and recipients for every editor of a line
                q = RC.Pupils(c, start, [("saturation", i) for i in range(N)], world(fam, deep=0.5, end=0.0, sub_steps=16), pool, M, sub, tag="saturation")
                D = torch.nan_to_num(RC.course(c.bind(learned[who]) if who in learned else F.fixed(R.inverse(lr=who, wd=1e-4).cuda()), q, M)["P"])
                x = bench(lambda a, b: c.bind(D[a:b]), N)
                loss[str(who)] = np.array([x["young"], x["mature"]]).mean(0)
            out["after"][job][M] = {k: v.tolist() for k, v in loss.items()}
            RD.save(f"saturation_{fam}", out)
            print(f"improver {job}, {M:2d} steps: gain by", {k: round(float((before[job] - v).mean()), 4) for k, v in loss.items()}, "| first descendant better than ancestor as editor of improvers", test(loss["I0"] - loss["I1"]),
                  "prepared better than ancestor", test(loss["I0"] - loss["prepared"]), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
