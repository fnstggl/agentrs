"""How good are editors at the job a lineage gives them: improving their own kind? Preparation practises and measures the editing of researchers; in a lineage an editor develops an editor,
whose lessons are noisier and whose best steps are smaller. Every editor of every preparation develops the same improvers on the same practice; AdamW with five step sizes does the same,
the best of them picked on the other half of the improvers. Development (bench, pool ``near``).
python own_kind.py FAMILY NAME PREPARED,PREPARED,.. ROW_LR     (editor i of each preparation gets improver i mod 16: eight weak ones, eight able ones)"""
import json
import sys
import time

import numpy as np
import torch

from prepare import Bench, editor, recipients, world
from saturation import test
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

LENGTHS, LRS, N = (16, 64), (3e-4, 1e-3, 3e-3, 1e-2, 3e-2), 16

if __name__ == "__main__":
    fam, name, prepared, lr, t0 = sys.argv[1], sys.argv[2], sys.argv[3].split(","), float(sys.argv[4]), time.time()
    F.FAST.update(on=True, unroll=8, again=True)
    c, pool = editor(), PO.Pool("practice")
    sub, bench = recipients(fam, 0.5), Bench(fam, pool, PO.Pool("near"))
    first = lambda n: RD.load(n)["P"][[i for i, (l, _) in enumerate(json.load(open(f"{RD.RUNS}/{n}.json"))["rows"]) if abs(l - lr) < 1e-9 or n == "prepare_weak"][:8]]
    start = torch.cat([first("prepare_weak"), first("prepare_q8")]).cuda()                   # the improvers to be developed: never the editors under test
    if "prepare_q8" in prepared:
        raise SystemExit("q8 is developed here, it cannot be the developer")
    who = {p: first(p).cuda().repeat(2, 1)[:N] for p in prepared}
    look = lambda D: np.array(list(bench(lambda a, b: c.bind(D[a:b]), N).values())).mean(0)
    before, half = look(start), np.arange(N) % 2
    out = {"before": before.tolist(), "after": {}, "prepared": prepared, "lr": lr, "kinds": ["weak"] * 8 + ["able"] * 8}
    for M in LENGTHS:
        loss = {}
        for k in [*who, *LRS]:
            q = RC.Pupils(c, start, [("own kind", i) for i in range(N)], world(fam, deep=0.5, end=0.0, sub_steps=16), pool, M, sub, tag="own kind")
            loss[str(k)] = look(torch.nan_to_num(RC.course(c.bind(who[k]) if k in who else F.fixed(R.inverse(lr=k, wd=1e-4).cuda()), q, M)["P"]))
        A, best = np.stack([loss[str(k)] for k in LRS]), np.zeros(N)
        for h in (0, 1):
            for kind in (slice(0, 8), slice(8, 16)):                                         # its own step size for weak and for able improvers, chosen on the other half
                i = np.arange(N)[kind]
                best[i[half[i] == h]] = A[A[:, i[half[i] != h]].mean(1).argmin()][i[half[i] == h]]
        loss["tuned AdamW"] = best
        out["after"][M] = {k: v.tolist() for k, v in loss.items()}
        RD.save(f"own_kind_{fam}_{name}", out)
        pair = lambda x: x.reshape(2, 8).mean(0)                                             # R000014: the same editor develops a weak and an able improver; over both it is one unit
        for kind, s in (("weak", lambda x: x[:8]), ("able", lambda x: x[8:]), ("both, editors as units", pair)):
            print(f"{M} steps, {kind} improvers, gain:", {k: round(float(s(before - v).mean()), 4) for k, v in loss.items()}, "| better than tuned AdamW:", {p: test(s(best - loss[p])) for p in prepared},
                  *([f"| {prepared[1]} better than {prepared[0]}:", test(s(loss[prepared[0]] - loss[prepared[1]]))] if len(prepared) == 2 else []), round(time.time() - t0), "s", flush=True)
