"""Does a trained researcher react to what it sees? The same frozen researchers train the same networks (a) seeing the training they control, (b) seeing the training of another
problem of the batch, (c) seeing only the schedule. If (b) and (c) cost nothing, the researcher is a schedule, whatever it was shown while it practised.
python probe.py FAMILY TAG ..      (TAG as in learn_FAMILY_TAG)"""
import json
import sys

import numpy as np
import torch
from scipy import stats

from learn import judge
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC


def other(rows):
    def f(x):
        y = x.reshape(rows, -1, *x.shape[1:])
        z = torch.roll(y, 1, 1)
        s = list(F.SCHEDULE)
        z[..., s] = y[..., s]
        return z.reshape(x.shape)
    return f


def nothing(x):
    y = torch.zeros_like(x)
    y[..., list(F.SCHEDULE)] = x[..., list(F.SCHEDULE)]
    return y


if __name__ == "__main__":
    fam, pools = sys.argv[1], {k: PO.Pool(k) for k in ("near", "develop")}
    for tag in sys.argv[2:]:
        d, j = RD.load(f"learn_{fam}_{tag}"), json.load(open(f"{RD.RUNS}/learn_{fam}_{tag}.json"))
        c, th = F.Controller(j["width"], write=j.get("write", 12) > 12), d["mean"].cuda()
        out = {}
        for how in ("own", "other", "nothing"):
            out[how] = {k: np.concatenate([RC.evaluate(c.bind(x), p, ["common"] * len(x), fam, 4, 128, name="probe " + k, seen={"own": None, "other": other(len(x)), "nothing": nothing}[how]).mean(1).cpu().numpy() for x in th.split(16)]) for k, p in pools.items()}
        good = out["own"]["near"] < 0.86                                                      # failed researchers say nothing about looking
        for k in pools:
            for how in ("other", "nothing"):
                x = (out[how][k] - out["own"][k])[good]
                h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
                print(f"{tag:14s}{k:8s} own {out['own'][k][good].mean():.4f}  cost of seeing {how:8s}{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}]  researchers {len(x)}", flush=True)
        RD.save(f"probe_{fam}_{tag}", {h: {k: v.round(5).tolist() for k, v in x.items()} for h, x in out.items()})
