"""Researchers against the strongest fixed rules on the same 1024 problems per pool. Unit: training seed; every seed counts, also the failed ones. python summary.py FAMILY NAME .."""
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS = os.environ["FLEET_RUNS"]


def ci(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return f"{d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}]"


fam = sys.argv[1]
o = json.load(open(f"{RUNS}/opponents_{fam}.json"))
for k in ("near", "develop"):
    print(k, "tuned AdamW", round(np.mean(o["raw"][k][0]), 4), "searched rule", round(np.mean(o["raw"][k][1]), 4))
for n in sys.argv[2:]:
    d = json.load(open(f"{RUNS}/learn_{fam}_{n}.json"))
    lr = np.array([r[1] for r in d["rows"]])
    for a in (list(d["curve"])[-1],):
        for how, v in d["curve"][a].items():
            for k, x in v.items():
                x, best = np.array(x).mean(1), np.mean(o["raw"][k][1])
                for l in sorted(set(lr)):
                    y = x[lr == l]
                    print(f"{n:12s} step {a:>4s} {how:5s} {k:8s} lr {l:<6g} median {np.median(y):.4f} mean {y.mean():.4f} worst {y.max():.3f} failed(>0.89) {int((y > 0.89).sum())}/{len(y)}  minus searched rule {ci(y - best)}  better in {int((y < best).sum())}")
