"""How much do the lessons of different tasks agree (= how clean is a signal), for training networks, for editing judged at the end, and for editing judged along the way?
python gradsize.py FAMILY TASKS [PREPARED]"""
import dataclasses
import json
import sys
import time

import torch

from prepare import START, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC

fam, k, n = sys.argv[1], int(sys.argv[2]), 16
F.FAST["again"], t0 = True, time.time()
pool, c = PO.Pool("practice"), F.Controller(48, lr=START)
who = [("prepare", 100 + i) for i in range(n)]
th = c.fresh(*who)
if len(sys.argv) > 3:
    d, j = RD.load(f"prepare_{sys.argv[3]}"), json.load(open(f"{RD.RUNS}/prepare_{sys.argv[3]}.json"))
    th = d["P"][[i for i, (l, s) in enumerate(j["rows"]) if l == j["rows"][0][0] and s < 100 + n]].cuda()
grown = [(F.Controller(w), RD.load(f"grown_{fam}_{w}")["theta"].cuda()) for w in (24, 48)]
q = RC.Pupils(c, th, who, world(fam, deep=0.5), pool, 1, grown, tag="gradsize")
G = {"network": [], "editing, end": [], "editing, along": []}
for i in range(k):
    x = th.detach().requires_grad_(True)
    G["network"].append(torch.autograd.grad(q.value(x, 1, i, deep=False).sum(), x)[0].double())
print("networks", round(time.time() - t0), "s", flush=True)
for i in range(k):
    x, g = th.detach().requires_grad_(True), []
    for along in (0.0, 1.0):
        q.w = dataclasses.replace(world(fam, deep=0.5), along=along)
        g.append(torch.autograd.grad(q.value(x, 1, i, deep=True).sum(), x)[0].double())
    G["editing, end"].append(g[0])
    G["editing, along"].append(g[1] - g[0])                                                  # the same task: the difference is the part that comes from the way
    print("task", i, round(time.time() - t0), "s", flush=True)
G = {a: torch.stack(g) for a, g in G.items()}
G["editing, end + along"] = G["editing, end"] + G["editing, along"]
unit = lambda g: torch.nn.functional.normalize(g, dim=-1)
for a, g in G.items():
    s = torch.einsum("kin,lin->kli", unit(g), unit(g))
    print(f"{a:22s} agreement of two tasks {float((s.sum((0, 1)) - k).mean() / k / (k - 1)):.3f}  size {float(g.norm(dim=2).median()):.2e}", flush=True)
half = lambda g, o: unit(g[o::2].mean(0))
for a, b in (("editing, end", "editing, along"), ("network", "editing, end"), ("network", "editing, along")):
    x = 0.5 * float((half(G[a], 0) * half(G[b], 1)).sum(1).mean() + (half(G[a], 1) * half(G[b], 0)).sum(1).mean())
    r = [float((half(G[y], 0) * half(G[y], 1)).sum(1).mean()) for y in (a, b)]
    print(f"{a} / {b}: cosine of the mean lessons of different tasks {x:.3f}, reliability {r[0]:.3f} {r[1]:.3f}, corrected {x / max(1e-9, r[0] * r[1]) ** 0.5:.2f}" if min(r) > 0 else f"{a} / {b}: {x:.3f}, reliability {r}", flush=True)
