"""What a trained neural learner does with evidence: raw per-world curves under right, wrong and missing evidence, state resets and parameter resets."""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch

from . import neural as N
from . import records as R

CONDITIONS = ("correct", "outcomes", "other_world", "negated")


def ckpt(tag):
    return pickle.load(open(os.path.join(R.ART, f"N_{tag}.pkl"), "rb"))


def data(tag):
    return pickle.load(open(os.path.join(R.ART, f"ep_{tag}.pkl"), "rb"))


def _score(c):
    return np.log(c + 0.01)


@torch.no_grad()
def last_only(model, G, bs=20):
    """Temporary state reset before the last run: the belief holds one run although ten were made."""
    out = []
    for g in G.values():
        order = np.argsort(g["n"], kind="stable")
        for i in range(0, len(order), bs):
            _, c = model.loss(N.batch(g, order[i:i + bs], [g["y"].shape[1] - 1]))
            out.append(c.numpy()[:, -1])
    return np.concatenate(out)


@torch.no_grad()
def changes(model, G, bs=20):
    """Relative change of the belief's coefficients caused by every run."""
    out = []
    for g in G.values():
        b = N.batch(g, np.arange(min(bs, len(g["n"]))))
        t = [c * s.view(-1, 1, 1, 1) for c, s, _ in model.adapt(b["runs"], b["dt"])]
        out.append(torch.stack([(y - x).flatten(1).norm(dim=1) / (y.flatten(1).norm(dim=1) + 1e-9) for x, y in zip(t[:-1], t[1:])], 1).numpy())
    return np.concatenate(out)


def evidence(tag, dataset="dev"):
    """Raw curves [world][runs 0..K] of the unexplained share of future queries."""
    m, G = N.load(ckpt(tag)["model"]), data(dataset)
    out = {"tag": tag, "dataset": dataset, "curves": {}}
    for c in CONDITIONS:
        f, cur = N.curves(m, G, scramble=None if c == "correct" else c)
        out["curves"][c] = np.round(cur, 5).tolist()
    out["family"] = f.tolist()
    out["state_reset"] = np.round(last_only(m, G), 5).tolist()
    out["parameters_reset"] = np.round(N.curves(N.Learner(**dict(m.cfg, seed=m.cfg["seed"] + 977)), G)[1], 5).tolist()
    out["belief_change"] = np.round(changes(m, G), 5).tolist()
    return out


def summary(r):
    f = lambda c: round(float(_score(np.asarray(c))[:, -1].mean()), 3)
    return {**{k: f(v) for k, v in r["curves"].items()}, "none": round(float(_score(np.asarray(r["curves"]["correct"]))[:, 0].mean()), 3),
            "state_reset": round(float(_score(np.asarray(r["state_reset"])).mean()), 3), "parameters_reset": f(r["parameters_reset"]), "min_belief_change": float(np.min(r["belief_change"]))}
