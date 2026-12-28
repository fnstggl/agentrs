"""An exported artifact run by itself: bytes in, a fresh learner trained and answering out. Written separately from the batched interpreter (plain node by node evaluation, derivatives by autograd), so
that the two can be held against each other. Contents of an artifact: version, graph, learning rule for every parameter tensor, number of updates. No weights."""
from __future__ import annotations

import json
import math

import torch

from . import graph as G
from . import learn as LE


def pack(art, b, updates):
    """Canonical bytes of the artifact of problem ``b``."""
    return json.dumps(dict(version=1, graph=json.loads(art.graphs.text(b)), rule={k: [[float(x) for x in row] for row in v[b].tolist()] for k, v in sorted(art.rule.items())}, updates=int(updates[b])), sort_keys=True).encode()


def unpack(raws, n, device="cuda", work=0.0, left=1e12):
    """Artifacts back from bytes, ready for ``episode.deploy``."""
    from types import SimpleNamespace
    d = [json.loads(r) for r in raws]
    B = len(d)
    if any(x["version"] != 1 for x in d):
        raise ValueError("unknown version")
    return SimpleNamespace(graphs=G.parse([json.dumps(x["graph"]) for x in d]).to(device), rule={k: torch.tensor([x["rule"][k] for x in d], device=device) for k in d[0]["rule"]}, n=n,
                           work=torch.full((B,), work, device=device), left=torch.full((B,), left, device=device)), torch.tensor([x["updates"] for x in d], device=device)


def answer(nodes, d, P, X):
    """Logits [n, classes] of one graph for X [n, L, H]"""
    v, s = torch.zeros(len(X), G.H, dtype=X.dtype, device=X.device), X
    for q in range(d.get("rounds", 1)):
        reg = {"x": X, "v": v, "s": s}
        for i, (o, *a) in enumerate(nodes):
            k = int(G.ARITY[G.OP[o]])
            z, p = [reg[y] for y in a[:k]], a[-1] if o in G.KIND else None
            wide = lambda y, like: y[:, None].expand_as(like) if y.dim() < like.dim() else y
            y = {"lin": lambda: z[0] @ P["W"][p] + P["Wb"][p], "flat": lambda: z[0].flatten(1) @ P["F"][p] + P["Fb"][p], "pos": lambda: P["P"][p].expand(len(X), -1, -1), "const": lambda: P["C"][p].expand(len(X), -1),
                 "add": lambda: z[0] + wide(z[1], z[0]), "mul": lambda: z[0] * wide(z[1], z[0]), "max2": lambda: torch.maximum(z[0], wide(z[1], z[0])), "relu": lambda: z[0].relu(), "tanh": lambda: z[0].tanh(), "sig": lambda: z[0].sigmoid(),
                 "abs": lambda: z[0].abs(), "sin": lambda: z[0].sin(), "norm": lambda: z[0] / (z[0].pow(2).mean(-1, keepdim=True) + 1e-4).sqrt(), "mean": lambda: z[0].mean(1), "top": lambda: z[0].max(1).values,
                 "shift": lambda: torch.cat([z[0][:, :1] * 0, z[0][:, :-1]], 1), "now": lambda: z[0][:, q % G.L], "match": lambda: (z[0] if z[0].dim() == 3 else z[0][:, None].expand(-1, G.L, -1)) @ z[1].mT / math.sqrt(G.H),
                 "read": lambda: z[0].softmax(-1) @ z[1], "flip": lambda: z[0].mT, "recall": lambda: (z[0] @ P["W"][p].T * 4 / math.sqrt(G.H)).softmax(-1) @ P["W"][p] + P["Wb"][p],
                 "pick": lambda: wide(z[2], z[0]).sigmoid() * z[0] + (1 - wide(z[2], z[0]).sigmoid()) * z[1]}[o]()
            reg[f"n{i}"] = y
        v, s = reg[d.get("v", "v")], reg[d.get("s", "s")]
    return reg[d["out"]] @ P["O"][0] + P["Ob"][0]


def fit(raw, X, y, classes, key, seed="deployment", dtype=torch.float64):
    """Trains a fresh learner from the bytes of an artifact on rows (X [n, L, H], y [n]) of one problem; ``key`` [1]: of its starting weights. Returns a function that answers new rows."""
    d = json.loads(raw)
    nodes, T, F = d["graph"]["nodes"], d["updates"], LE.FIELDS
    r = {k: torch.tensor(v, dtype=dtype, device=X.device) for k, v in d["rule"].items()}
    P = {k: v[0].to(dtype) for k, v in G.fresh(key, len(classes), seed).items()}
    at = lambda k, f: r[k][:, F.index(f)].reshape(-1, *(1,) * (P[k].dim() - 1))
    P = {k: v * (at(k, "scale") if k != "O" else 1) for k, v in P.items()}
    X, m, u = X.to(dtype), {k: 0 * v for k, v in P.items()}, {k: 0 * v for k, v in P.items()}
    lost = lambda z: z.masked_fill(~classes[None], -1e9)
    for t in range(T):
        P = {k: v.detach().requires_grad_() for k, v in P.items()}
        with torch.enable_grad():
            g = torch.autograd.grad(torch.nn.functional.cross_entropy(lost(answer(nodes, d["graph"], P, X)), y), list(P.values()), allow_unused=True)
        g = {k: torch.zeros_like(v) if x is None else x for (k, v), x in zip(P.items(), g)}
        c = min(1.0, 5.0 / max(1e-9, math.sqrt(sum(float(x.pow(2).sum()) for x in g.values()))))
        with torch.no_grad():
            for k in P:
                m[k] = at(k, "b1") * m[k] + (1 - at(k, "b1")) * g[k] * c
                u[k] = at(k, "b2") * u[k] + (1 - at(k, "b2")) * (g[k] * c) ** 2
                step = m[k] / (1 - at(k, "b1") ** (t + 1)) / (u[k] / (1 - at(k, "b2") ** (t + 1)) + 1e-12) ** at(k, "power")
                P[k] = P[k] - at(k, "lr") * (1 - at(k, "cool") * t / T) * (step + at(k, "wd") * P[k])

    def ask(Q):
        n, w = classes.sum(), 1e-3
        return torch.log(lost(answer(nodes, d["graph"], P, Q.to(dtype))).softmax(-1) * (1 - w) + w * classes / n)
    return ask
