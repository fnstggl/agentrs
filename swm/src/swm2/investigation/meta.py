"""Meta-training of the investigator and matched evaluation of everything that learns from the same rows."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from . import child as CH
from . import episodes as E
from . import investigator as I
from . import rule as R
from . import sources as S

ART = os.environ.get("AGENTRS_ART", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "investigation", "artifacts")))
RUNS = os.path.join(os.path.dirname(ART), "runs")
SIZES = (8, 16, 32, 64, 128)


def save(name, obj):
    os.makedirs(RUNS, exist_ok=True)
    p = os.path.join(RUNS, name + ".json")
    json.dump(obj, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)


def train(name, steps=2000, B=32, lr=6e-4, mix=0.5, seed=0, inner=(0, 0, 4, 8), block=1, depths=None, sizes=SIZES, fams=E.TRAIN_FAM, wrong=False, minutes=None, init=None, threads=1, tables=None, opt=None, first_order=False, log=50, **cfg):
    """One investigator. Every random choice of the data depends on (seed, step) only, so arms that share a seed see the same problems."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    m = I.Investigator(**cfg)
    if init:
        m.load_state_dict(torch.load(os.path.join(ART, init + ".pt"), weights_only=True)["state"], strict=False)
    bank = E.Bank("train", tables) if mix > 0 else None
    par = [p for p in m.parameters() if p.requires_grad]
    o = opt(par, steps) if opt else torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    hist, t0, c0, seen = [], time.time(), time.process_time(), 0
    for s in range(steps):
        r = S.rng("meta", seed, s)
        n, T = int(r.choice(sizes)), int(r.choice(inner))
        ep = I.tensors(E.batch(("train", seed, s), B, n, 64, mix, bank, 0, fams, wrong))
        dep = int(r.choice(depths)) if depths else None
        P, w, z = m(ep, dep)
        P = I.study(P, z, ep, T, m.K, first_order=first_order)
        loss = I.mixture(I.logp(P, ep["Xq"], ep, m.K), w, ep["yq"], block).mean()
        o.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0))
        if opt is None:
            for g in o.param_groups:
                g["lr"] = lr * min(1, (s + 1) / 100) * (0.5 + 0.5 * math.cos(math.pi * s / steps)) + 1e-6
        if math.isfinite(gn):
            o.step()
        seen += B * (n + 64)
        hist.append((s, n, T, round(float(loss.detach()), 4), round(gn, 3)))
        if minutes and time.time() - t0 > minutes * 60:
            break
        if log and s % 500 == 499:
            print(name, s + 1, round(np.mean([h[3] for h in hist[-300:]]), 4), round(time.time() - t0), "s", flush=True)
            _keep(name, m, dict(steps=s + 1), hist)
    info = dict(steps=len(hist), planned=steps, B=B, lr=lr, mix=mix, seed=seed, inner=list(inner), block=block, depths=depths, sizes=list(sizes), fams=list(fams), wrong=wrong, init=init, params=sum(p.numel() for p in par),
                parts={k: sum(p.numel() for p in q.parameters()) for k, q in m.named_children()}, cpu_s=round(time.process_time() - c0, 1), wall_s=round(time.time() - t0, 1), rows=seen, problems=len(hist) * B)
    _keep(name, m, info, hist)
    return m, info


def _keep(name, m, info, hist):
    os.makedirs(ART, exist_ok=True)
    torch.save({"state": m.state_dict(), "cfg": m.cfg, "info": info}, os.path.join(ART, name + ".pt.tmp"))
    os.replace(os.path.join(ART, name + ".pt.tmp"), os.path.join(ART, name + ".pt"))
    save("train_" + name, dict(info, cfg=m.cfg, curve=[[int(a), round(float(np.mean([h[3] for h in hist[max(0, a - 100):a]])), 4)] for a in range(100, len(hist) + 1, 100)], grad=[h[4] for h in hist[::50]]))


def load(name):
    d = torch.load(os.path.join(ART, name + ".pt"), weights_only=True)
    m = I.Investigator(**d["cfg"])
    m.load_state_dict(d["state"])
    return m.eval()


# ---- evaluation on fixed problems
EVAL = {"known": ("train", 1, 1.0, E.TRAIN_FAM), "tables": ("held", "all", 1.0, E.TRAIN_FAM), "final": ("final", "all", 1.0, E.TRAIN_FAM), "mech": ("held", "all", 0.0, E.TRAIN_FAM), "newmech": ("held", "all", 0.0, E.HELD_FAM)}
_B = {}


def problems(kind, n, B=128, salt=0, q=128):
    """known: new rows of practised tables. tables: tables never practised. mech: new functions of practised mechanisms. newmech: mechanisms never practised."""
    sp, part, mix, fams = EVAL[kind]
    if mix and sp not in _B:
        _B[sp] = E.Bank(sp)
    return I.tensors(E.batch(("eval", kind, n, salt), B, n, q, mix, _B.get(sp), part, fams))


@torch.no_grad()
def judge(P, w, ep, K):
    lp = I.logp(P, ep["Xq"], ep, K)
    p = torch.logsumexp(lp + w[:, :, None, None], 1)
    y = ep["yq"][..., None]
    return -torch.gather(p, 2, y)[..., 0].mean(1).numpy(), (p.argmax(-1) == ep["yq"]).float().mean(1).numpy()


def generated(m, ep, steps=(0,), depth=None, rule=None, tamper=None, swap=False):
    """Loss of the exported specialists after 0, ... updates. ``swap``: children of another problem."""
    with torch.no_grad():
        P, w, z = m(ep, depth, tamper=tamper)
    if swap:
        ix = torch.roll(torch.arange(len(w)), 1)
        P, w = [p.reshape(len(w), m.K, *p.shape[1:])[ix].reshape(p.shape) for p in P], w[ix]
    z = z if rule is None else torch.as_tensor(rule, dtype=torch.float32).expand(len(w), R.D)
    out = {}
    for s in steps:
        out[s] = judge(I.study(P, z, ep, s, m.K, exact=False), w, ep, m.K)
    return out


def ordinary(ep, rule, steps, hidden=48, seed=0, members=1, layers=1):
    """A network of the same size from ordinary random weights, trained on the same rows. ``members`` > 1: average of several."""
    B = len(ep["k"])
    P = CH.random_init(E.D, hidden, E.C, B * members, torch.Generator().manual_seed(seed), layers)
    out, w = {}, torch.full((B, members), -math.log(members))
    for s in steps:
        out[s] = judge(I.study(P, torch.as_tensor(rule, dtype=torch.float32).expand(B, R.D), ep, s, members, exact=False), w, ep, members)
    return out
