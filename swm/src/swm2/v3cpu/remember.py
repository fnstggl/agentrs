"""Training the memory of forms by the benefit in later problems, and its examination in domains never met (known kinds of functions and kinds never used in any training)."""
import math
import time

import numpy as np
import torch

from ..investigation import episodes as E
from . import lives as LI
from . import memory as ME
from . import practice as PR

ARMS = ("none", "memory", "fixed", "shuffled", "misleading")


def train(name, base, steps=400, B=16, T=4, lr=3e-3, seed=0, foreign=0.25, cuts=(8, 16, 32), log=25):
    m = PR.load(base, True).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    bd = ME.Boundary(m.H, m.K)
    par, hist, t0, c0 = list(bd.parameters()), [], time.time(), time.process_time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    for s in range(steps):
        P, _, home = LI.life(("practice", seed, s), B, T, foreign=foreign)
        L, share = ME.live_through(m, bd, P, cuts)
        l = torch.stack([x.mean() for y in L[1:] for x in y]).mean()
        o.zero_grad()
        l.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0))
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 20) * (0.5 + 0.5 * math.cos(math.pi * s / steps)) + 1e-6
        if math.isfinite(gn):
            o.step()
        with torch.no_grad():
            h = torch.as_tensor(home[:, 1:])
            sh = torch.stack([x[0] for x in share[1:]], 1)
            hist.append([s, round(float(l.detach()), 4), round(gn, 4), round(float(sh[h].mean()), 3), round(float(sh[~h].mean()), 3) if (~h).any() else None])
        if s % log == log - 1:
            h = hist[-log:]
            print(name, s + 1, "loss of later problems", round(np.mean([x[1] for x in h]), 4), "gradient", round(np.median([x[2] for x in h]), 4), "share of the memory after 8 rows: at home", round(np.mean([x[3] for x in h]), 3), "abroad",
                  round(np.mean([x[4] for x in h if x[4] is not None]), 3), round(time.time() - t0), "s", flush=True)
    import os
    p = PR.path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save({"state": bd.state_dict(), "cfg": bd.cfg, "info": dict(base=base, steps=steps, planned=steps, B=B, T=T, lr=lr, seed=seed, foreign=foreign, cpu_s=round(time.process_time() - c0, 1)), "history": hist}, p)
    return bd


def load(name):
    d = torch.load(PR.path(name), weights_only=True)
    b = ME.Boundary(**d["cfg"])
    b.load_state_dict(d["state"])
    return b.eval(), d["info"]


def examine(m, bd, key, B=64, T=6, fams=E.TRAIN_FAM, foreign=0.0, cuts=(8, 16, 32), arms=ARMS):
    """-> {arm: losses [B, T, cuts]}, shares {arm: [B, T-1, cuts]}, home"""
    P, D, home = LI.life(("examine", *key), B, T, fams=fams, foreign=foreign)
    out, sh = {}, {}
    with torch.no_grad():
        for a in arms:
            L, s = ME.live_through(m, bd, P, cuts, graph=False, arm=a)
            out[a] = torch.stack([torch.stack(x, 1) for x in L], 1).numpy()
            if s[1] is not None:
                sh[a] = torch.stack([torch.stack(x, 1) for x in s[1:]], 1).numpy()
    return out, sh, home, [d["fam"] for d in D]
