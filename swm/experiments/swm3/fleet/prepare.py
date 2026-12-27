"""Preparation of the first editor. 64 researchers side by side (8 seeds x 8 step sizes or fewer) practise a mixture of training networks and improving researchers.

Judged at marks on development problems: ``networks`` (what its rules do for networks) and ``young`` / ``mature``: it edits researchers nobody practised on (3 fresh ones,
1 with 256 steps of other origin) with 32 steps; the edited ones are judged on 512 common problems. Every fixed rule of ``opponents3`` edits the same recipients.
The practice step size warms up over 5% and falls linearly to 0 (constant step sizes left researchers that jump between good and useless, records learn_wide_*); next to the last
weights their running mean (rate 1/8 per 8 steps) is judged as well.
Seeds: 100 and up for choosing the preparation, 0-63 for the editors of lineages 0-55.
python prepare.py NAME FAMILY WIDTH DEEP STEPS lr,lr,.. FIRST_SEED [CONTINUE_FROM]"""
import json
import os
import sys
import time

import numpy as np
import torch

from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, supervision as SV

M = 32
GUARD = (0.3, 0.1)                                                                           # learning signal of all level-3 experiments (engine.Guard), the same for every arm; judging never uses it


FEW = 8                                                                                      # problems per practice step of a recipient, in practice and in the test alike


def world(fam, **k):
    return RC.World(family=fam, guard=GUARD, sub_B=FEW, **k)


SALTS = ("bench", "search 0", "search 1")


def olds(fam, width=24):
    """64 mature researchers (128 practice steps under tuned AdamW), one origin each; made once, side by side. 0-7 are for development, 8 + l belongs to lineage l only."""
    keep = f"olds_{fam}_{width}"
    if not os.path.exists(f"{RD.RUNS}/{keep}.pt"):
        fast, F.FAST["on"] = F.FAST["on"], True
        c, who = F.Controller(width), [("old", i) for i in range(64)]
        RD.keep(keep, {"P": RC.course(F.fixed(R.inverse(lr=3e-3, wd=1e-4).cuda()), RC.Pupils(c, c.fresh(*who), who, world(fam), PO.Pool("practice"), 128), 128)["P"].cpu()})
        F.FAST["on"] = fast
    return RD.load(keep)["P"].cuda()


class Bench:
    """Editing measured the same way for everybody: 4 recipients per editor, all editors get the same ones, the same practice problems and the same judging problems."""

    def __init__(self, fam, pool, dev, width=24, salt="bench"):
        self.c, self.fam, self.pool, self.dev, self.salt = F.Controller(width), fam, pool, dev, salt
        self.rec = torch.cat([self.c.fresh(*[(salt, i) for i in range(3)]), olds(fam, width)[SALTS.index(salt)][None]])
        self.before = self.judge(self.rec, 1)[0]

    def judge(self, th, n):
        return torch.cat([RC.evaluate(self.c.bind(x), self.dev, ["common"] * len(x), self.fam, 4, 128, name="bench " + str(self.salt)).mean(1) for x in th.split(32)]).reshape(n, -1).cpu().numpy()

    def __call__(self, who_of, n, m=M):
        """``who_of(lo, hi)`` -> the editors lo..hi as a callable. Returns {young, mature}: loss of the edited researchers [n]."""
        out = []
        for lo in range(0, n, 32):
            k = min(32, n - lo)
            q = RC.Pupils(self.c, self.rec.repeat(k, 1), [(self.salt, i) for i in range(4)] * k, world(self.fam, B=FEW), self.pool, m)
            out.append(RC.course(who_of(lo, lo + k), q, m)["P"])
        a = np.nan_to_num(self.judge(torch.cat(out), n), nan=9.0)
        return {"young": a[:, :3].mean(1).round(5).tolist(), "mature": a[:, 3].round(5).tolist()}


def networks(who, n, dev, fam):
    return RC.evaluate(who, dev, ["common"] * n, fam, 4, 128, name="bench networks").mean(1).cpu().numpy().round(5).tolist()


if __name__ == "__main__":
    name, fam, width, deep, T, lrs = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), [float(x) for x in sys.argv[6].split(",")]
    F.FAST["on"], t0, rows = True, time.time(), 64
    seeds = rows // len(lrs)
    c, pool, dev = F.Controller(width), PO.Pool("practice"), PO.Pool("near")
    sub = []
    for w in (24, 48):
        g = RD.load(f"grown_{fam}_{w}")
        sub.append((F.Controller(w), g["theta"].cuda()))
    lab = [(l, int(sys.argv[7]) + s) for l in lrs for s in range(seeds)]
    th = c.fresh(*[("prepare", s) for _, s in lab])
    if len(sys.argv) > 8:
        th = RD.load(sys.argv[8])["mean"].cuda()
    bench = Bench(fam, pool, dev)
    q = RC.Pupils(c, th, [("prepare", s) for _, s in lab], world(fam, deep=deep), pool, T, sub)
    out = {"rows": lab, "deep": deep, "width": width, "family": fam, "planned": T, "before": bench.before.tolist(), "marks": {}}

    mean = {"P": th.clone()}

    def mark(P, a):
        r = {}
        for tag, x in (("", P), ("mean ", mean["P"])):
            if tag and a == 0:
                break
            r.update({tag + k: v for k, v in {"networks": networks(c.bind(x), rows, dev, fam), **bench(lambda lo, hi: c.bind(x[lo:hi]), rows)}.items()})
        out["marks"][a] = r
        RD.save(f"prepare_{name}", dict(out, wall_s=round(time.time() - t0), target_steps=q.targets))
        print(name, a, json.dumps({k: np.median(np.reshape(v, (len(lrs), -1)), 1).round(4).tolist() for k, v in r.items()}), round(time.time() - t0), "s", flush=True)

    def after(s):
        mean["P"] = mean["P"] + (s["P"] - mean["P"]) / min(8, s["a"] / 8)
        if s["a"] in (32, 64, 128, 256, 384, 512, 768, 1024) or s["a"] == T:
            RD.keep(f"prepare_{name}", dict({k: v for k, v in s.items() if k != "rules"}, mean=mean["P"]))
            mark(s["P"], s["a"])
        SV.breathe()
    print("recipients before", bench.before.round(4).tolist(), flush=True)
    mark(th, 0)
    RC.course(F.fixed(torch.stack([R.inverse(lr=l, wd=1e-4, warmup=0.05, cool=1.0) for l, _ in lab]).cuda()), q, T, after=after)
