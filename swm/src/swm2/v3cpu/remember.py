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


def train(name, base, steps=400, B=16, T=4, lr=3e-3, seed=0, foreign=0.25, cuts=(8, 16, 32), log=25, kind="Boundary", T_most=None, real=0):
    m = PR.load(base, True).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    bd = ME.Boundary(m.H, m.K) if kind == "Boundary" else ME.Ledger(m.H, m.K, m.M)
    par, hist, t0, c0 = list(bd.parameters()), [], time.time(), time.process_time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    for s in range(steps):
        t = T if T_most is None else T + s % (T_most - T + 1)
        P, _, home = LI.real_life(("practice", seed, s), B, t) if real and s % real == real - 1 else LI.life(("practice", seed, s), B, t, foreign=foreign)      # every ``real``-th lesson: lives in training tables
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
    torch.save({"state": bd.state_dict(), "cfg": bd.cfg, "info": dict(kind=kind, real=real, T_most=T_most, base=base, steps=steps, planned=steps, B=B, T=T, lr=lr, seed=seed, foreign=foreign, cpu_s=round(time.process_time() - c0, 1)), "history": hist}, p)
    return bd


def load(name):
    d = torch.load(PR.path(name), weights_only=True)
    b = getattr(ME, d["info"].get("kind", "Boundary"))(**d["cfg"])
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


def train_factors(name, base, steps=300, B=12, T=(3, 7), lr=5e-3, seed=0, turned=2, foreign=0.0, cuts=(8, 16, 32), log=25, real=0):
    """The numbers that translate discovered directions into first expectations, trained by the loss in later problems; every ``turned``-th life is a rotated one"""
    from . import factors as FA
    m = PR.load(base, True).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    fa = FA.Factors(m.K, m.M)
    par, hist, t0, c0 = list(fa.parameters()), [], time.time(), time.process_time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    for s in range(steps):
        t, table = T[0] + s % (T[1] - T[0]), real and s % real == real - 1
        P, D, home = LI.real_life(("factors", seed, s), B, t) if table else LI.life(("factors", seed, s), B, t, foreign=foreign, turned=turned)
        L, share, G = FA.live_through(m, fa, P, cuts, graph=True)
        l = torch.stack([x.mean() for y in L[1:] for x in y]).mean()
        o.zero_grad()
        l.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0))
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 20) * (0.5 + 0.5 * math.cos(math.pi * s / steps)) + 1e-6
        if math.isfinite(gn):
            o.step()
        c = np.array([]) if table else np.array(FA.caught(G[-1], D))                          # what is truly behind a real table nobody knows
        tw = np.array([], bool) if table else np.array([not np.array_equal(d["turn"], np.eye(d["d"])) for d in D])
        hist.append([s, round(float(l.detach()), 4), round(gn, 4), round(float(share[-1][0].mean().detach()), 3), round(float(c[tw].mean()), 3) if tw.any() else None, round(float(c[~tw].mean()), 3) if (~tw).any() else None])
        if s % log == log - 1:
            h = hist[-log:]
            print(name, s + 1, "loss of later problems", round(np.mean([x[1] for x in h]), 4), "gradient", round(np.median([x[2] for x in h]), 4), "share of own coordinates", round(np.mean([x[3] for x in h]), 3), "true subspace caught: turned",
                  round(np.mean([x[4] for x in h if x[4] is not None]), 3), "straight", round(np.mean([x[5] for x in h if x[5] is not None]), 3), round(time.time() - t0), "s", flush=True)
    import os
    p = PR.path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save({"state": fa.state_dict(), "cfg": fa.cfg, "info": dict(kind="Factors", real=real, base=base, steps=steps, planned=steps, B=B, T=list(T), lr=lr, seed=seed, turned=turned, foreign=foreign, cpu_s=round(time.process_time() - c0, 1)), "history": hist}, p)
    return fa


def load_factors(name):
    from . import factors as FA
    d = torch.load(PR.path(name), weights_only=True)
    f = FA.Factors(**d["cfg"])
    f.load_state_dict(d["state"])
    return f.eval()


def train_origins(name, base, ledger, steps=200, B=8, T=(3, 7), lr=5e-3, seed=0, foreign=0.1, cuts=(8, 16, 32), log=20, rest=None):
    """The record of inputs is trained already and stays; trained here is what the learner makes of the directions it found at rest and how far it trusts its memories, by the loss in later problems. Lessons in turn:
    a few of the given inputs matter; a few directions; quantities of one or two operations; tables of the training split"""
    import os
    from . import factors as FA
    from . import origins as OR
    m = PR.load(base, True).eval()
    torch.manual_seed(seed)
    o_ = OR.Origins(load(ledger)[0], m.K, m.M)
    for p in list(m.parameters()) + list(o_.ledger.parameters()):
        p.requires_grad_(False)
    par, hist, t0, c0 = list(o_.turns.parameters()) + [o_.shift, o_.temper, o_.keep, o_.worth], [], time.time(), time.process_time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    for s in range(steps):
        t, kind = T[0] + s // 4 % (T[1] - T[0]), ("straight", "turned", "made", "table")[s % 4]
        how = {"straight": dict(foreign=foreign), "turned": dict(foreign=foreign, turned=True), "made": dict(steps=1 + s // 4 % 2)}
        P, D, home = LI.real_life(("origins", seed, s), B, t) if kind == "table" else LI.life(("origins", seed, s), B, t, **how[kind])
        L, share, G = OR.live_through(m, o_, P, cuts, graph=True, rest=rest)
        l = torch.stack([x.mean() for y in L[1:] for x in y]).mean()
        o.zero_grad()
        l.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0))
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 15) * (0.5 + 0.5 * math.cos(math.pi * s / steps)) + 1e-6
        if math.isfinite(gn):
            o.step()
        q = {k: float(v.mean().detach()) for k, v in share[-1][0].items()}
        hist.append([s, kind, round(float(l.detach()), 4), round(gn, 4), round(q["inputs"], 3), round(q["directions"], 3), round(q["programs"], 3), round(float(np.mean(FA.caught(G[-1], D))), 3) if kind == "turned" else None])
        if s % log == log - 1:
            h = hist[-log:]
            of = lambda i, k: round(float(np.mean([x[i] for x in h if x[1] == k] or [np.nan])), 3)
            print(name, s + 1, "gradient", round(np.median([x[3] for x in h]), 4), "|", " | ".join(f"{k}: loss {of(2, k)} shares {of(4, k)} {of(5, k)} {of(6, k)}" for k in ("straight", "turned", "made", "table")), "| directions found", of(7, "turned"),
                  round(time.time() - t0), "s", flush=True)
    p = PR.path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save({"state": o_.state_dict(), "cfg": dict(K=m.K, M=m.M), "ledger": o_.ledger.cfg, "info": dict(kind="Origins", base=base, from_=ledger, steps=steps, planned=steps, B=B, T=list(T), lr=lr, seed=seed, foreign=foreign, rest=rest,
                                                                                                             cpu_s=round(time.process_time() - c0, 1)), "history": hist}, p)
    return o_


def load_origins(name):
    from . import origins as OR
    d = torch.load(PR.path(name), weights_only=True)
    o = OR.Origins(ME.Ledger(**d["ledger"]), **d["cfg"])
    o.load_state_dict(d["state"])
    return o.eval()
