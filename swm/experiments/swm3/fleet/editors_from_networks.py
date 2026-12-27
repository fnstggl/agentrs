"""Can researchers that only ever trained networks improve researchers? No editing practice at all: the unfamiliar target is a recurrent researcher and its learning signal. Bench of
prepare.py (16 sets of recipients, 32 steps); 16 seeds per kind of editor, seed i on set i; fixed rules on the same sets. Development.
python editors_from_networks.py FAMILY TAG:STEP_SIZE [TAG:STEP_SIZE ..]      TAG as in learn_FAMILY_48_TAG; blind ones stay blind"""
import json
import sys

import numpy as np
import torch
from scipy import stats

from prepare import SETS, Bench
from swm2.fleet import engine as F, pool as PO, records as RD
from swm2.investigation import rule as R

fam = sys.argv[1]
F.FAST.update(on=True, unroll=8, again=True)                                                   # again: half the memory, the same numbers
b = Bench(fam, PO.Pool("practice"), PO.Pool("near"))
names = {**{f"adamw {x:g}": R.inverse(lr=x, wd=1e-4).numpy() for x in (1e-3, 5e-3, 1e-2)}, "searched for networks": np.array(json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))["universal"]),
         "searched for editing": np.array(json.load(open(f"{RD.RUNS}/opponents3_{fam}.json"))["searched"])}
r = b.rules(list(names.values()))
L = {n: {k: v[i] for k, v in r.items()} for i, n in enumerate(names)}
ci = lambda x: (lambda h: f"{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}]")(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5)
print("before", {"young": round(float(b.before[:, :3].mean()), 4), "mature": round(float(b.before[:, 3].mean()), 4)}, {n: {k: round(float(v.mean()), 4) for k, v in x.items()} for n, x in L.items()}, flush=True)
for a in sys.argv[2:]:
    tag, lr = a.split(":")
    j, d = json.load(open(f"{RD.RUNS}/learn_{fam}_48_{tag}.json")), RD.load(f"learn_{fam}_48_{tag}")
    use = [i for i, x in enumerate(j["rows"]) if abs(x[1] - float(lr)) < 1e-9][:SETS]
    c, sees = F.Controller(j["width"], write=(j.get("write") or 12) > 12), all(j["rows"][i][0] for i in use)
    for w in ("P", "mean"):
        th = d[w][use].cuda()
        x = {k: np.array(v) for k, v in b(lambda lo, hi: c.bind(th[lo:hi], None if sees else F.sight([False] * (hi - lo), c.nf, "cuda")), SETS).items()}
        L[f"{tag} {w}"] = x
        print(f"{tag:12s}{'last' if w == 'P' else 'mean':5s}", "  ".join(f"{k} {v.mean():.4f} worst {v.max():.3f}, better than AdamW 0.005 by {ci(L['adamw 0.005'][k] - v)}, than the rule searched for editing by {ci(L['searched for editing'][k] - v)}" for k, v in x.items()), flush=True)
RD.save(f"editors_from_networks_{fam}", dict(before=b.before.tolist(), loss={n: {k: np.asarray(v).tolist() for k, v in x.items()} for n, x in L.items()}))
