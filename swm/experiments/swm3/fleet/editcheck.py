"""Why does practice make an editor worse for untrained researchers? The same editors and fixed rules on the same recipients for 16 steps (practised length) and 32 steps (tested
length), and what the editors write for untrained and for mature recipients. python editcheck.py FAMILY PREPARED [mean|P]"""
import json
import sys

import numpy as np
import torch

from prepare import FEW, SETS, START, Bench, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

fam, tag, which = sys.argv[1], sys.argv[2], (sys.argv[3:] + ["mean"])[0]
F.FAST["on"] = F.FAST["again"] = True                                                        # again: half the memory, the same numbers
d, j = RD.load(f"prepare_{tag}"), json.load(open(f"{RD.RUNS}/prepare_{tag}.json"))
c, pool = F.Controller(j["width"], lr=START), PO.Pool("practice")
b, th, lab = Bench(fam, pool, PO.Pool("near")), d[which].cuda(), np.array([l for l, _ in j["rows"]])
fix = [R.inverse(lr=x, wd=1e-4).numpy() for x in (1e-3, 5e-3, 1e-2)]
out = {"before": {"young": float(b.before[:, :3].mean()), "mature": float(b.before[:, 3].mean())}}
print("before", out["before"], flush=True)
for m in (16, 32):
    Z = torch.as_tensor(np.stack(fix), dtype=torch.float32, device="cuda").repeat_interleave(SETS, 0)
    a = b(lambda lo, hi: F.fixed(Z[lo:hi]), len(Z), m)
    t = b(lambda lo, hi: c.bind(th[lo:hi]), len(th), m)
    for k in ("young", "mature"):
        r = {"adamw 0.001 0.005 0.01": np.reshape(a[k], (3, -1)).mean(1).round(4).tolist(), **{f"editors {l:g}": round(float(np.mean(np.array(t[k])[lab == l])), 4) for l in sorted(set(lab))}}
        out[f"{m} {k}"] = r
        print(m, "steps", k, r, flush=True)
q = RC.Pupils(b.c, b.rec.flatten(0, 1)[:32 * 4 // 2].repeat(2, 1), [("editcheck", i) for i in range(128)], world(fam, B=FEW), pool, 32)
pick = [int(np.flatnonzero(lab == l)[i]) for l in sorted(set(lab))[1:3] for i in range(16)]   # 16 editors of the two middle step sizes on the 16 sets
s = RC.course(c.bind(th[pick]), q, 32)
z = torch.stack(s["rules"], 1).reshape(32, 4, 4, 12)                                         # [editor, recipient, chunk, number], mean over tensors
lr = F.decode(z.reshape(-1, 1, 12).expand(-1, q.layout.n, -1).cuda(), q.layout, 32)["lr"].mean(1).reshape(32, 4, 4).cpu().numpy()
for k, i in (("young", slice(0, 3)), ("mature", slice(3, 4))):
    print("step size written for", k, "by chunk", np.exp(lr[:, i].mean((0, 1))).round(5).tolist(), "spread over recipients", round(float(lr[:, i].std(1).mean()), 3), flush=True)
RD.save(f"editcheck_{tag}", out)
