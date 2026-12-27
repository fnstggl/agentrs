"""Why does the evolved editor lose against its frozen ancestor in later generations? (ledger G20) Stored improvers I1 and I2 of the 16 weak trial lineages are edited again, on practice nobody
has drawn, by the frozen ancestor I0 and by the evolved editor (the recipient itself), with all step sizes of either times a constant factor. Two outcomes as in the lineages. The best factor
of an editor is picked on one half of the lineages and used on the other, both ways round. Rules, fixed before the run, 16 lineages, 95% t intervals:
 A ONE NUMBER    evolved minus frozen, each with its picked factor, lies within +-0.0025 and the evolved one's picked factor is below 1 in both halves
 B NOTHING LEFT  the better of the two picked editors gains less than 0.002 against no edit (upper end of the interval)
 C LOST SKILL    evolved minus frozen, each with its picked factor, is below 0 (interval)
 D BETTER FORM   the same difference is above 0 (interval): the evolved editor is a better one and only its scale is off
python scale.py RUN,RUN [each=1] [steps=16]"""
import json
import math
import sys
import time

import numpy as np
import torch

from why import interval

FACTORS = (0.1, 0.3, 1.0, 3.0, 10.0)
OUT = ("worth", "networks")


class Scaled:
    """The same editor with all its step sizes times ``factor`` (coordinate 0 of a rule is the natural logarithm of the step size / 2.6). Its recipients decode rules, too, so the decoder
    is left alone; ``clipped``: share of written numbers that the factor pushed beyond the limits of the coordinate, where it has no effect (R000015/F45)."""

    def __init__(self, who, factor):
        self.who, self.d, self.clipped, self.n = who, math.log(factor) / 2.6, 0.0, 0
        self.early = getattr(who, "early", False)

    def __call__(self, f, h=None):
        r, h = self.who(f, h)
        x = r[..., :1] + self.d
        self.clipped, self.n = self.clipped + ((x.abs() > 1.25) & (x.abs() > r[..., :1].abs())).float().mean(), self.n + 1
        return torch.cat([x, r[..., 1:]], -1), h


def folds(gain):
    """``gain``: {editor: [lineages, factors]} -> {editor: [lineages] at the factor picked on the other half}, {editor: the two factors}."""
    n = len(next(iter(gain.values())))
    halves, got, picked = (np.arange(n) % 2 == 0, np.arange(n) % 2 == 1), {}, {}
    for k, g in gain.items():
        g, out, p = np.asarray(g, float), np.zeros(n), []
        for h in halves:
            f = int(g[~h].mean(0).argmax())
            out[h] = g[h, f]
            p.append(FACTORS[f])
        got[k], picked[k] = out, p
    return got, picked


def read(gain):
    got, picked = folds(gain)
    d, best = interval(got["evolved"] - got["frozen"]), max((interval(v) for v in got.values()), key=lambda t: t[0])
    say = {"A one number": -0.0025 < d[1] and d[2] < 0.0025 and max(picked["evolved"]) < 1, "B nothing left": best[2] < 0.002, "C lost skill": d[2] < 0, "D better form": d[1] > 0}
    return {"gain by factor": {k: dict(zip(map(str, FACTORS), np.mean(v, 0).round(4).tolist())) for k, v in gain.items()}, "picked": picked, "gain at the picked factor": {k: interval(v) for k, v in got.items()}, "evolved minus frozen, picked": d,
            "evolved minus frozen, as they are": interval(np.asarray(gain["evolved"])[:, FACTORS.index(1.0)] - np.asarray(gain["frozen"])[:, FACTORS.index(1.0)]), "holds": [k for k, v in say.items() if v]}


if __name__ == "__main__":
    from lineages import Improving, judge
    from prepare import editor, recipients, world
    from swm2.fleet import banks as BK, engine as F, pool as PO, records as RD, recurse as RC
    from verify_lineages import worth
    opt = dict(x.split("=") for x in sys.argv[2:])
    names, each, steps, t0 = sys.argv[1].split(","), int(opt.get("each", 1)), int(opt.get("steps", 16)), time.time()
    F.FAST.update(on=True, unroll=8, again=True)
    c, practice, bank, sub, rows, tag = editor(), PO.Pool("practice"), BK.Bank("bank_trial"), recipients("wide", 0.5), [], f"scale_{each}_{steps}"
    for name in names:
        rec = json.load(open(f"{RD.RUNS}/lineages_{name}.json"))
        first, n, fam = rec["lineages"][0], len(rec["lineages"]), rec["family"]
        W = {g: RD.load(f"lineages_{name}_{g}")["S"]["cur"].cuda() for g in (0, 1, 2)}
        imp = Improving(first, fam, practice, bank, "bank_trial")
        base = np.array(rec["R0"]["loss"], float)

        def score(D, lin):
            """[rows] worth and loss of networks."""
            x = np.array(imp(lambda row: c.bind(D[row]), lin)["as_improver"]).reshape(len(lin), 4, -1)
            nets = judge(c, D, [("lineage", first + l) for l in lin], bank, fam, "networks")[0].reshape(len(lin), -1).mean(1).cpu().numpy()
            return [worth(a, base[l]) for a, l in zip(x, lin)], nets.tolist()
        for g in (1, 2):
            was = score(W[g], list(range(n)))
            for who, E in (("frozen", W[0]), ("evolved", W[g])):
                for f in FACTORS:
                    q = RC.Pupils(c, W[g], [("scale", first + l, g) for l in range(n)], world(fam, deep=0.5, end=0.0, sub_Q=each, sub_steps=16), practice, steps, sub, tag=f"scale {first} {g}")
                    e = Scaled(c.bind(E), f)
                    s = RC.course(e, q, steps)
                    now = score(torch.nan_to_num(s["P"]), list(range(n)))
                    rows += [dict(lineage=first + l, stage=g, editor=who, factor=f, worth=now[0][l] - was[0][l], networks=1 - now[1][l] / was[1][l], clipped=round(float(e.clipped / e.n), 4)) for l in range(n)]
                mine = [r for r in rows if r["stage"] == g and r["editor"] == who and r["lineage"] >= first]
                print(name, "stage", g, who, {f: [round(float(np.mean([r[o] for r in mine if r["factor"] == f])), 4) for o in OUT] for f in FACTORS}, round(time.time() - t0), "s", flush=True)
                RD.save(tag, dict(rows=rows, runs=names, each=each, steps=steps, factors=FACTORS, updates=F.MADE[0], complete=False))
    out = {f"I{g}, {o}": read({k: np.array([[next(r[o] for r in rows if (r["lineage"], r["stage"], r["editor"], r["factor"]) == (l, g, k, f)) for f in FACTORS] for l in sorted({r["lineage"] for r in rows})]) for k in ("frozen", "evolved")}) for g in (1, 2) for o in OUT}
    RD.save(tag, dict(rows=rows, runs=names, each=each, steps=steps, factors=FACTORS, reading=out, updates=F.MADE[0], complete=True, wall_s=round(time.time() - t0)))
    print(json.dumps(out, indent=1), flush=True)
