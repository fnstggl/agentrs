"""What can the judging of the lineages tell apart? (R000011/F33.) Editors of known origin edit the same four recipients of each of the 16 development lineages (``bank_trial``, never a
registered bank) through the code that judges the lineages; no lineage is run. Contrasts are paired by lineage, one value each. A copy of an editor in another place of the batch must
give exactly zero; the unprepared editor against the prepared one is the planted effect. The chance to pass is that of the registered rule for 48 lineages with the spread found here.
python pilot.py FAMILY PREPARED:STEP_SIZE [PREPARED:STEP_SIZE ..]"""
import json
import sys
import time

import numpy as np
import torch
from scipy import stats

import lineages as L
from prepare import editor
from swm2.fleet import banks as BK, engine as F, pool as PO, records as RD
from swm2.investigation import rule as R

MARGIN, UNITS = 0.005, 48


def passes(d, n=UNITS, draws=20000):
    """Share of repetitions with n lineages, effect and spread as found, in which the interval is above 0 and the mean at least MARGIN; the same without the margin."""
    r = np.random.default_rng(0).normal(d.mean(), d.std(ddof=1), (draws, n))
    m, h = r.mean(1), stats.t.ppf(0.975, n - 1) * r.std(1, ddof=1) / n ** 0.5
    return {"supported": round(float(((m - h > 0) & (m >= MARGIN)).mean()), 3), "above zero": round(float((m - h > 0).mean()), 3), "half width": round(float(h.mean()), 4)}


def contrast(d):
    lo, hi = d.mean() + np.array([-1, 1]) * stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return {"mean": round(float(d.mean()), 5), "low": round(float(lo), 5), "high": round(float(hi), 5), "spread": round(float(d.std(ddof=1)), 5), "wins": int((d > 0).sum()), "of": len(d), **passes(d)}


if __name__ == "__main__":
    fam, tags, t0 = sys.argv[1], sys.argv[2:], time.time()
    F.FAST.update(on=True, unroll=8, again=True)
    practice, bank, W, made = PO.Pool("practice"), BK.Bank("bank_trial"), {}, F.MADE[0]
    Z = {"adamw 0.001": R.inverse(lr=1e-3, wd=1e-4), "adamw 0.01": R.inverse(lr=1e-2, wd=1e-4), "searched": torch.tensor(json.load(open(f"{RD.RUNS}/opponents3_{fam}.json"))["searched"])}
    for first in range(0, bank.units, L.LIN):
        imp = L.Improving(first, fam, practice, bank)
        base, _ = L.judge(imp.c, imp.r, imp.unit(range(L.LIN)), bank, fam, "R0")
        base = base.reshape(L.LIN, 4, -1).mean(-1).cpu().numpy()
        jobs = {}
        for tag in tags:
            p, lr = tag.split(":")
            d, j = RD.load(p), json.load(open(f"{RD.RUNS}/{p}.json"))
            use = [i for i, (l, _) in enumerate(j["rows"]) if abs(l - float(lr)) < 1e-9][first:first + L.LIN]
            c = editor(j["width"], j.get("write", False))
            seeds = [j["rows"][i][1] for i in use]
            jobs[f"{tag} start"], jobs[f"{tag} prepared"] = (c, c.fresh(*[("prepare", s) for s in seeds])), (c, d["mean"][use].cuda())
        lin = [l for _ in range(L.ROWS // L.LIN) for l in range(L.LIN)]                      # five places in one batch
        for name, (c, th) in jobs.items():
            x = np.array(imp(lambda row: c.bind(th[[lin[i] for i in row]]), lin)["as_improver"]).reshape(-1, L.LIN, 4, BK.EACH).mean(-1)
            w = 1 - x / base
            W.setdefault(name, []).append(w[0])
            W.setdefault(name + ", copy", []).append(w[-1])
            print(first, name, w[0].mean().round(4), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
        for name, z in Z.items():
            x = np.array(imp(lambda row: F.fixed(z.float().cuda()[None].repeat(len(row), 1)), list(range(L.LIN)))["as_improver"]).reshape(L.LIN, 4, -1).mean(-1)
            W.setdefault(name, []).append(1 - x / base)
    W = {k: np.concatenate(v) for k, v in W.items()}                                         # [lineages, recipients]: two young, two mature
    one, out = {k: v.mean(1) for k, v in W.items()}, {}
    for t in tags:
        out[f"{t}: copy against original"] = contrast(one[f"{t} prepared, copy"] - one[f"{t} prepared"])
        for o in (f"{t} start", *Z):
            out[f"{t}: prepared against {o}"] = contrast(one[f"{t} prepared"] - one[o])
            out[f"{t}: prepared against {o}, young only"] = contrast((W[f"{t} prepared"] - W[o])[:, :2].mean(1))
    print(json.dumps({k: round(float(v.mean()), 4) for k, v in one.items()}))
    for k, v in out.items():
        print(k, v)
    RD.save(f"pilot_{fam}", dict(worth={k: v.tolist() for k, v in W.items()}, contrasts=out, tags=tags, updates=F.MADE[0] - made, wall_s=round(time.time() - t0)))
