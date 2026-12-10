"""Diagnostic: is the CIFAR gate collapse an information limit or a memory/learner limit?
Old = split task 0 (5 classes), new = task 1. Train a new-vs-old discriminator with (a) 50 old images (CRG-D buffer)
or (b) all 1,800 old training images; calibrate tau on held-out old images (task 0 validation) at level alpha;
report the fraction of NEW validation images whose gate is open (D > tau). Prop. 3: open <= TV + alpha."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alab, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from dni.lab import streams
PAIRS = [(0, 1)] if len(sys.argv) < 2 else [tuple(map(int, a.split(","))) for a in sys.argv[1:]]
ALL = streams.split_cifar100(seed=0, n_tasks=20)
def disc(kind):
    if kind == "small":
        return alab.Disc("cifar", 64)
    return nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1),
                         nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1), nn.Flatten(0))
def train(d, xo, xn, epochs, wd):
    opt = torch.optim.AdamW(d.parameters(), 1e-3, weight_decay=wd); g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        for b in alab.batches(len(xn), 64, g):
            r = torch.randint(0, len(xo), (len(b),), generator=g)
            loss = F.binary_cross_entropy_with_logits(d(torch.cat([xn[b], xo[r]])).view(-1),
                                                      torch.cat([torch.ones(len(b)), torch.zeros(len(b))]))
            opt.zero_grad(); loss.backward(); opt.step()
    return d.eval()
CONFIGS = ((50, "small", 10), (1800, "small", 10)) if len(sys.argv) > 1 else ((50, "small", 10), (1800, "small", 10), (1800, "big", 10))
for (i_old, i_new) in PAIRS:
  T = alab.prep_tasks([ALL[i_old], ALL[i_new]], "cifar")
  old, new = T[0], T[1]
  print(f"pair old={i_old} new={i_new}")
  for nold, kind, ep in CONFIGS:
    torch.manual_seed(0)
    d = train(disc(kind), old["x_fit"][:nold], new["x_fit"], ep, 0.1 if kind == "small" else 1e-4)
    with torch.no_grad():
        so, sn = d(old["x_val"]).view(-1), d(new["x_val"]).view(-1)
    auc = float((sn[:, None] > so[None, :]).float().mean())
    out = {f"alpha={a}": round(float((sn > alab.conformal_upper(so, a)).float().mean()), 3) for a in (0.01, 0.05, 0.2)}
    print(f"old imgs={nold:5d} disc={kind:5s} AUC={auc:.3f} new-gate-open:", out, flush=True)
