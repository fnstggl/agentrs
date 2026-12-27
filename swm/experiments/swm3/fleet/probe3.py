"""Does an editor learn from the results of its own changes? The same frozen editors edit the same researchers (a) seeing the practice losses, gradients and weights that follow from
their own changes, (b) seeing those of another recipient, (c) seeing only the schedule. python probe3.py FAMILY PREPARED [last|mean]"""
import json
import sys

import numpy as np
from scipy import stats

from prepare import START, Bench
from probe import nothing, other
from swm2.fleet import engine as F, pool as PO, records as RD

if __name__ == "__main__":
    fam, name, F.FAST["on"] = sys.argv[1], sys.argv[2], True
    d, j = RD.load(f"prepare_{name}"), json.load(open(f"{RD.RUNS}/prepare_{name}.json"))
    th, c, b = d["P" if sys.argv[3:] == ["last"] else "mean"].cuda(), F.Controller(j["width"], lr=START), Bench(fam, PO.Pool("practice"), PO.Pool("develop"))

    def who_of(how):
        def f(lo, hi):
            w = c.bind(th[lo:hi])
            s = {"own": lambda x: x, "other": other(hi - lo), "nothing": nothing}[how]
            return lambda x, h=None: w(s(x), h)
        return f
    r = {how: b(who_of(how), len(th)) for how in ("own", "other", "nothing")}
    lr = np.array([x[0] for x in j["rows"]])
    for l in sorted(set(lr)):
        for k in ("young", "mature"):
            own = np.array(r["own"][k])[lr == l]
            for how in ("other", "nothing"):
                x = np.array(r[how][k])[lr == l] - own
                h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
                print(f"{name} lr {l:<6g}{k:7s} own {np.median(own):.4f}  cost of seeing {how:8s}{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}] median {np.median(x):+.4f} editors {len(x)}", flush=True)
    RD.save(f"probe3_{name}", dict(r, rows=j["rows"]))
