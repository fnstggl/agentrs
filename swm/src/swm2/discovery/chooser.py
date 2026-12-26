"""Learned choice of experiments. A small network predicts how much an experiment will lower the learner's error on future questions, from what the learner itself can see before
running it. Training labels come from privileged branches (``planner.py``) in training worlds only; at test time nothing privileged is used."""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch
from torch import nn

from . import records as R
from . import worlds as W
from .core import rng_of

NF = 20


@torch.no_grad()
def features(ag, acts, d=None):
    """[n, NF] description of candidate experiments: what is done, how unusual it is, how much the present beliefs disagree about it, and where the learner stands."""
    sp, T = ag.spec, ag.spec["T"]
    c = W.canon(sp, acts, T)
    n, k = len(acts), len(ag.runs)
    u, pres = np.asarray(c["u"]), np.asarray(c["pres"])
    drive = np.abs(u).sum((1, 2, 3))                                           # [T,n]
    if d is None:
        d = ag.disagreement(acts) if k else np.zeros(n)
    on = drive > 1e-9
    last = np.array([np.flatnonzero(on[:, i]).max() + 1 if on[:, i].any() else 0 for i in range(n)]) / T
    y0 = np.sqrt((np.asarray(c["y0"]) ** 2).mean((0, 1)))
    if c["x0"] is not None:
        x = np.asarray(c["x0"])
        dist = np.sqrt(((x[:, :, None] - x[:, None]) ** 2).sum(0)) + 9 * np.eye(x.shape[1])[..., None]
        near, wide = dist.min((0, 1)), np.sqrt(x.var(1).sum(0))
    else:
        near, wide = np.zeros(n), np.asarray(c["y0"]).std((0, 1))
    adj = np.asarray(c["adj"])
    cut = 1 - adj.mean((0, 1, 2)) / max(np.asarray(sp["adj"]).mean(), 1e-6)
    clamp = np.asarray(c["clamp_on"]).mean((0, 1))
    if k:
        past = np.stack([np.asarray(r["u"]).ravel() for r in ag.runs])
        cur = np.moveaxis(u, -1, 0).reshape(n, -1)
        m = min(past.shape[1], cur.shape[1])
        nov = np.sqrt(((cur[:, None, :m] - past[None, :, :m]) ** 2).mean(-1)).min(1)
    else:
        nov = np.ones(n)
    pr = np.array([a["price"] for a in acts])
    one = np.ones(n)
    h = T // 2
    rev = -(u[:h].sum(0) * u[h:].sum(0)).sum((0, 1, 2)) / ((np.abs(u).sum((0, 1, 2, 3)) / T + 1e-3) * T * T / 4 * sp["umax"] + 1e-6)
    F = np.stack([pr, np.log(pr + 0.05), np.log(d + 0.02) / 2, np.log(d / pr + 0.02) / 2, drive.sum(0) / (T * sp["umax"]), on.mean(0), last, y0, near, wide, 1 - pres.mean((0, 1)), cut, clamp, np.minimum(3 * nov, 3),
                  np.clip(rev, -2, 2), one * np.log(k + 1) / 2, one * (k == 0), one * (sp["budget"] - ag.lab.spent()) / 10, one * (sp["kind"] == "kin"), one * sp["N"] / 6])
    return np.clip(np.nan_to_num(F.T), -4, 4)


class Value(nn.Module):
    def __init__(self, D=32, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(NF, D), nn.Tanh(), nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 2))      # gain at the mean of the options, and advantage

    def forward(self, x):
        o = self.net(x)
        return o[..., 0].mean(-1, keepdim=True) + o[..., 1] - o[..., 1].mean(-1, keepdim=True)


def scorer(models):
    """Chooser for ``NeuralAgent(value=...)``: predicted gain per unit of price, mean over an ensemble."""
    @torch.no_grad()
    def f(ag, acts, d, pr):
        x = torch.tensor(features(ag, acts, d), dtype=torch.float32)[None]
        return torch.stack([m(x)[0] for m in models]).mean(0).numpy() / pr
    return f


def branches(tag, families, first, n, split="train", salt="chooser", mix=0.5, seed=0):
    """Privileged branches on training worlds. Half of the moves follow the planner, half are random, so that also ordinary states are practised."""
    from . import neural as N
    from .neural_eval import ckpt
    from .planner import Planner
    m, out = N.load(ckpt(tag)["model"]), []
    for f in families:
        for i in range(first, first + n):
            w = W.World(split, f, i, salt, 0)
            lab, own, r = W.Lab(w, None), W.Judge(w, 8, "planner", menu=2), rng_of("branches", seed, f, i)
            ag = Planner(m, lab, rng_of("agent", seed, *w.key), w, own, n=12, keep=True)
            while True:
                left = ag.spec["budget"] - lab.spent()
                acts = [a for a in lab.sample(ag.rng, 12) if a["price"] <= left]
                if not acts:
                    break
                lab_sample, lab.sample = lab.sample, (lambda *_: acts)
                x = features(ag, acts)
                a = ag.choose()
                lab.sample = lab_sample
                b = ag.branches[-1]
                out.append({"x": np.round(x, 4).tolist(), "gain": np.round(b["gain"], 4).tolist(), "price": np.round(b["price"], 3).tolist(), "k": b["k"], "family": f, "index": i})
                if r.random() < mix:
                    a = acts[int(r.integers(len(acts)))]
                ag.absorb(a, lab.run(a))
    return {"tag": tag, "branches": out}


def fit(tag, prefix, steps=3000, lr=3e-3, seeds=3, name=None):
    """Trains the ensemble on stored branches; every sixth world is kept to measure the quality of the ranking."""
    B = [b for r in R.load(prefix).values() if "result" in r for b in r["result"]["branches"] if len(b["gain"]) >= 6]
    out = [b["index"] % 6 == 5 for b in B]
    tr, te = [b for b, o in zip(B, out) if not o], [b for b, o in zip(B, out) if o]
    ten = lambda b: (torch.tensor(b["x"], dtype=torch.float32), torch.tensor(b["gain"], dtype=torch.float32).clamp(-1, 2), torch.tensor(b["price"], dtype=torch.float32))
    TR, TE, models, log = [ten(b) for b in tr], [ten(b) for b in te], [], []
    for s in range(seeds):
        m, r = Value(seed=s), np.random.default_rng([s, 5])
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
        for t in range(steps):
            for o in opt.param_groups:
                o["lr"] = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
            l = 0.0
            for j in r.integers(0, len(TR), 16):
                x, g, p = TR[j]
                q = m(x[None])[0]
                l = l + ((q - g) ** 2).mean() + 2 * (((q - q.mean()) - (g - g.mean())) ** 2).mean()
            opt.zero_grad()
            (l / 16).backward()
            opt.step()
        models.append(m)

    @torch.no_grad()
    def captured(data, f):
        """Share of the planner's advantage over a random option (gain per price) that the chooser gets."""
        a = np.array([[float((g / p)[int(torch.argmax(f(x, p)))]), float((g / p).max()), float((g / p).mean())] for x, g, p in data])
        return (a[:, 0].mean() - a[:, 2].mean()) / (a[:, 1].mean() - a[:, 2].mean())
    ens = lambda x, p: torch.stack([m(x[None])[0] for m in models]).mean(0) / p
    dis = lambda x, p: torch.exp(2 * x[:, 3])
    res = {"train_branches": len(tr), "test_branches": len(te), "captured_train": captured(TR, ens), "captured_fresh": captured(TE, ens), "disagreement_fresh": captured(TE, dis),
           "by_stage": {str(k): {"learned": captured(z, ens), "disagreement": captured(z, dis), "n": len(z)} for k in (0, 1, 2, 3, 5) if len(z := [t for t, b in zip(TE, te) if b["k"] == k]) > 5}}
    name = name or f"V_{tag}.pkl"
    pickle.dump([{k: v.numpy() for k, v in m.state_dict().items()} for m in models], open(os.path.join(R.ART, name), "wb"))
    return dict(res, name=name, tag=tag)


def load(name):
    out = []
    for st in pickle.load(open(os.path.join(R.ART, name), "rb")):
        m = Value()
        m.load_state_dict({k: torch.tensor(v) for k, v in st.items()})
        out.append(m)
    return scorer(out)
