"""Meta-training of the investigator and matched evaluation of everything that learns from the same rows."""
from __future__ import annotations

import hashlib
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


def source():
    """Digest of all source of this track as it is on disk when the process first asks: package and experiment scripts."""
    global _SRC
    if _SRC is None:
        here = os.path.dirname(os.path.abspath(__file__))
        exp = os.path.join(here, "..", "..", "..", "experiments", "swm3", "investigation")
        _SRC = hashlib.sha256(b"".join(open(os.path.join(d, f), "rb").read() for d in (here, exp) for f in sorted(os.listdir(d)) if f.endswith(".py"))).hexdigest()[:16]
    return _SRC


_SRC = None


WROTE = {}                                                                                   # records saved by the running job -> digest; run.py puts them into its finished marker (R000026/F72)


def save(name, obj):
    os.makedirs(RUNS, exist_ok=True)
    if isinstance(obj, dict):
        obj = dict(obj, made_by=source())
    p = os.path.join(RUNS, name + ".json")
    text = json.dumps(obj)
    open(p + ".tmp", "w").write(text)
    os.replace(p + ".tmp", p)
    if not name.startswith("done_"):
        WROTE[name] = hashlib.sha256(text.encode()).hexdigest()


def keep(path):
    """Call after writing a large file (artifacts/): its digest goes into the finished marker of the running job, next to those of the records"""
    WROTE["file:" + os.path.relpath(path, ART)] = hashlib.sha256(open(path, "rb").read()).hexdigest()


def trusted(path):
    """Before a job builds on a large file of another job: the file must be what a finished job says it wrote (R000027/F72). A file that no marker names is older than this rule; it is let through and
    said so. A cut, older or exchanged file stops the consumer. -> path"""
    import glob
    said = [json.load(open(m)).get("wrote", {}).get("file:" + os.path.relpath(path, ART)) for m in glob.glob(os.path.join(RUNS, "done_*.json"))]
    said = {d for d in said if d}
    if not said:
        print("no finished job names", os.path.basename(path), flush=True)
    elif hashlib.sha256(open(path, "rb").read()).hexdigest() not in said:
        raise RuntimeError(f"{path} is not what its finished job wrote")
    return path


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
    keep(os.path.join(ART, name + ".pt"))
    save("train_" + name, dict(info, cfg=m.cfg, curve=[[int(a), round(float(np.mean([h[3] for h in hist[max(0, a - 100):a]])), 4)] for a in range(100, len(hist) + 1, 100)], grad=[h[4] for h in hist[::50]]))


def load(name, unfinished=False):
    """A trained network. While training, unfinished states are kept under the same name: they are refused unless asked for (R000027/F72)"""
    d = torch.load(trusted(os.path.join(ART, name + ".pt")), weights_only=True)
    if not unfinished and "planned" not in d["info"]:
        raise RuntimeError(f"{name}: its training stopped after {d['info'].get('steps')} steps")
    m = I.Investigator(**d["cfg"])
    m.load_state_dict(d["state"])
    return m.eval()


# ---- evaluation on fixed problems. ``ex``: exam.Exam, the only holder of the judging rows
def adapt(m, pub, steps=(0,), depth=None, rule=None, tamper=None, swap=False, curve=False, parent=None):
    """Export specialists from the learning rows: {steps: (weights, log shares)}.

    Default: each entry is a separate budget, the schedule laid out for exactly that many updates. ``curve``: points of ONE run with horizon max(steps).
    ``swap``: children of another problem. ``rule``: a fixed rule instead of the generated one."""
    with torch.no_grad():
        P, w, z = parent or m(pub, depth, tamper=tamper)
    if swap:
        ix = torch.roll(torch.arange(len(w)), 1)
        P, w = [p.reshape(len(w), m.K, *p.shape[1:])[ix].reshape(p.shape) for p in P], w[ix]
    z = z if rule is None else torch.as_tensor(rule, dtype=torch.float32).expand(len(w), R.D)
    return _runs(P, z, pub, steps, w, curve)


def _runs(P, z, pub, steps, w, curve):
    K = w.shape[1]
    if curve:
        s = I.study(P, z, pub, max(steps), K, exact=False, snaps=tuple(steps)) if max(steps) else {0: P}
        return {k: (s[k], w) for k in steps}
    return {k: (I.study(P, z, pub, k, K, exact=False), w) for k in steps}


def ordinary(pub, rule, steps, hidden=48, seed=0, members=1, layers=1, curve=False):
    """A network of the same size from ordinary random weights, trained on the same rows. ``members`` > 1: average of several."""
    B = len(pub["k"])
    P = CH.random_init(E.D, hidden, E.C, B * members, torch.Generator().manual_seed(seed), layers)
    return _runs(P, torch.as_tensor(rule, dtype=torch.float32).expand(B, R.D), pub, steps, torch.full((B, members), -math.log(members)), curve)


def grades(ex, n, runs):
    return {k: ex.grade(n, *v) for k, v in runs.items()}
