"""What do prepared editors write for recipients of different ages? Step size (geometric mean over tensors) per chunk of 8 steps. No judging; runs on the processor beside other jobs.
python written.py FAMILY PREPARED [EDITORS_PER_STEP_SIZE] [STEPS]"""
import json
import sys

import numpy as np
import torch

from prepare import FEW, START, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

fam, tag, n, T = sys.argv[1], sys.argv[2], int((sys.argv[3:] + ["8"])[0]), int((sys.argv[4:] + ["32"])[0])
torch.set_num_threads(2)
d, j = RD.load(f"prepare_{tag}"), json.load(open(f"{RD.RUNS}/prepare_{tag}.json"))
c, r = F.Controller(j["width"], lr=START, early=j.get("early", False), device="cpu"), F.Controller(24, device="cpu")
g, lab, ages = RD.load(f"grown_{fam}_24"), np.array([l for l, _ in j["rows"]]), (0, 16, 64, 256)
pool = PO.Pool("practice", "cpu")
for l in sorted(set(lab)):
    pick = np.flatnonzero(lab == l)[:n]
    sub = torch.stack([g["theta"][g["age"] == a][i % 24] for i in range(n) for a in ages])
    q = RC.Pupils(r, sub, [("written", i, a) for i in range(n) for a in ages], world(fam, B=FEW), pool, T)
    s = RC.course(c.bind(d["mean"][pick]), q, T)
    z = torch.stack(s["rules"], 1)                                                           # [recipients, chunks, 12], mean over tensors
    lr = F.decode(z.reshape(-1, 1, 12).expand(-1, q.layout.n, -1), q.layout, T)["lr"].mean(1).reshape(n, len(ages), -1).numpy()
    loss = torch.cat(s["loss"], 1).reshape(n, len(ages), -1).numpy()
    move = (z.mean(1).reshape(n, len(ages), 12) - R.inverse(lr=START, wd=1e-4)).numpy()          # how far each number is from the start (AdamW)
    for k, a in enumerate(ages):
        print(f"  {l:g} age {a:3d} moved " + " ".join(f"{m} {v:+.2f}" for m, v in zip(R.NAMES, move[:, k].mean(0))), flush=True)
    print(f"step size of practice {l:g}: " + "  ".join(f"age {a}: {np.exp(lr[:, k].mean(0)).round(4).tolist()}" for k, a in enumerate(ages)), flush=True)
