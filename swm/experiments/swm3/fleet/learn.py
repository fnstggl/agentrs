"""How much does a researcher gain from practice, from observing, and from size? One width per process; all rows side by side.

Rows: (observing or blind) x two step sizes x seeds. Blind rows know time, horizon and the tensor's kind, so they can learn a schedule but no reaction.
Judged on 1024 problems common to all rows: ``near`` (new rows of known tables, known mechanisms) and ``develop`` (unknown tables, unknown mechanisms).
python learn.py WIDTH FAMILY STEPS"""
import itertools
import json
import sys
import time

import numpy as np
import torch

from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, supervision as SV

LR, SEEDS, MARKS = (3e-3, 1e-2), 6, (0, 32, 64, 128, 256, 512, 1024, 2048)


def judge(who, rows, pools, family):
    return {k: RC.evaluate(who, p, ["common"] * rows, family, 4, 256, name="learn " + k).cpu().numpy().round(5).tolist() for k, p in pools.items()}


if __name__ == "__main__":
    width, family, T = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    F.FAST["on"] = True
    rows = list(itertools.product((True, False), LR, range(SEEDS)))
    c, pool, pools = F.Controller(width), PO.Pool("practice"), {k: PO.Pool(k) for k in ("near", "develop")}
    sees = F.sight([r[0] for r in rows], c.nf, "cuda")
    th = c.fresh(*[("learn", s) for _, _, s in rows])                                         # same start and same problems for the arms of a seed
    q = RC.Pupils(c, th, [("learn", s) for _, _, s in rows], RC.World(family=family), pool, T, sees=sees)
    Z, t0, out = torch.stack([R.inverse(lr=l, wd=1e-4) for _, l, _ in rows]).cuda(), time.time(), {}

    def after(s):
        if s["a"] in MARKS:
            out[s["a"]] = judge(c.bind(s["P"], sees), len(rows), pools, family)
            m = {k: np.array(v).mean(1).reshape(2, len(LR), SEEDS).mean(2).round(4).tolist() for k, v in out[s["a"]].items()}
            print(width, family, s["a"], json.dumps(m), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
            RD.save(f"learn_{family}_{width}", dict(width=width, params=c.layout.N, family=family, rows=rows, curve=out, planned=T, wall_s=round(time.time() - t0), target_steps=q.targets, pools={k: p.digest for k, p in pools.items()}))
            RD.keep(f"learn_{family}_{width}", {k: v for k, v in s.items() if k != "rules"})
        SV.breathe()
    out[0] = judge(c.bind(th, sees), len(rows), pools, family)
    print(width, family, 0, {k: round(float(np.mean(v)), 4) for k, v in out[0].items()}, flush=True)
    RC.course(F.fixed(Z), q, T, after=after)
