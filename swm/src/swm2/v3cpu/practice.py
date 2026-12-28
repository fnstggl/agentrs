"""Training of sequential learners on nested episodes, and what they reach on practice problems of their own. Every random choice depends on (seed, step) only."""
import json
import math
import os
import time

import numpy as np
import torch

from ..investigation import meta as M
from ..investigation import sources as S
from . import relations as RE
from . import streams as ST

KINDS = {"relations": RE.Relations}
CUTS = ((8, 16, 24, 32), (8, 16, 24, 32), (8, 16, 32, 64), (8, 12, 20, 32))


def path(name):
    return os.path.join(M.ART, "v3", name + ".pt")


def train(name, steps=3000, B=32, lr=2e-3, seed=0, cuts=CUTS, kind="relations", weight=(1, 1, 1, 2, 2), graph=True, wrong=False, minutes=None, init=None, log=100, lesson=None, **cfg):
    torch.manual_seed(seed)
    m = KINDS[kind](**cfg)
    if init:
        m.load_state_dict(torch.load(path(init), weights_only=True)["state"])
    par = list(m.parameters())
    o, hist, t0, c0 = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=1e-4), [], time.time(), time.process_time()
    for s in range(steps):
        r = S.rng("v3 practice", seed, s)
        cut = cuts[int(r.integers(len(cuts)))]
        ep = ST.draw(("practice", seed, s), B, max(cut), 64, wrong=wrong)
        l, q = (lesson or RE.lesson)(m, ep, cut, weight, graph)
        o.zero_grad()
        l.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0))
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.5 + 0.5 * math.cos(math.pi * s / steps)) + 1e-6
        if math.isfinite(gn):
            o.step()
        hist.append([s, max(cut), round(float(l.detach()), 4), round(gn, 3), round(q[0], 4), round(q[-1], 4)])
        if log and s % log == log - 1:
            h = [x for x in hist[-log:]]
            print(name, s + 1, "loss", round(np.mean([x[2] for x in h]), 4), "at 8", round(np.mean([x[4] for x in h]), 4), "at 32", round(np.mean([x[5] for x in h if x[1] == 32]), 4), "at 64",
                  round(np.mean([x[5] for x in h if x[1] == 64] or [np.nan]), 4), "gradient", round(np.median([x[3] for x in h]), 2), round(time.time() - t0), "s", flush=True)
            keep(name, m, kind, dict(steps=s + 1), hist)
        if minutes and time.time() - t0 > 60 * minutes:
            break
    keep(name, m, kind, dict(steps=len(hist), planned=steps, B=B, lr=lr, seed=seed, cuts=[list(c) for c in cuts], weight=list(weight), graph=graph, wrong=wrong, init=init, params=sum(p.numel() for p in par),
                             cpu_s=round(time.process_time() - c0, 1), wall_s=round(time.time() - t0, 1), problems=len(hist) * B), hist)
    return m


def keep(name, m, kind, info, hist):
    p = path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save({"state": m.state_dict(), "cfg": m.cfg, "kind": kind, "info": info}, p + ".tmp")
    os.replace(p + ".tmp", p)
    json.dump({"info": info, "cfg": m.cfg, "history": hist}, open(p[:-3] + ".json", "w"))


def load(name, unfinished=False):
    d = torch.load(path(name), weights_only=True)
    if not unfinished and "planned" not in d["info"]:
        raise RuntimeError(f"{name}: training stopped after {d['info'].get('steps')} steps")
    m = KINDS[d["kind"]](**d["cfg"])
    m.load_state_dict(d["state"])
    return m.eval()


def examine(ms, key, n=256, cuts=(8, 16, 24, 32), mix=0.5, B=64, others=(), **how):
    """{name: model} and conventional learners on the same fresh practice problems (never used in training) -> {name: loss [n, cuts]}, tags"""
    from ..investigation import classic as CL
    out, tags = {}, []
    for b in range(n // B):
        ep = ST.draw(("examine", key, b), B, max(cuts), 64, mix)
        tags += ep["tag"]
        for name, m in ms.items():
            with torch.no_grad():
                o, _ = m.acquire(ep["X"], ep["y"], ep["k"], cuts, ep["Xq"], graph=False, **how)
            out.setdefault(name, []).append(np.stack([-RE.right(x[0], ep["yq"]).mean(1).numpy() for x in o], 1))
        for name, (origin, member) in dict(others).items():
            L = np.zeros((B, len(cuts)))
            for j, c in enumerate(cuts):
                members = member(origin(ep["tag"]) if callable(origin) else origin, c) if callable(member) else member
                for i in range(B):
                    pub = {"X": ep["X"][[i], :c], "y": ep["y"][[i], :c], "d": ep["d"][[i]], "k": ep["k"][[i]]}
                    p = np.clip(sum(w * CL._member(k, a, pub)(0, ep["Xq"][i].numpy()) for k, a, w in members), 1e-4, 1)
                    L[i, j] = -np.log((p / p.sum(1, keepdims=True))[np.arange(64), ep["yq"][i].numpy()]).mean()
            out.setdefault(name, []).append(L)
    return {k: np.concatenate(v) for k, v in out.items()}, tags
