"""An exported artifact run by itself: bytes in, a fresh learner trained and answering out. Written separately from the batched interpreter (plain node by node evaluation, derivatives by autograd), so
that the two can be held against each other. Contents of an artifact: version, graph, learning rule for every parameter tensor, number of updates. No weights."""
from __future__ import annotations

import json
import math

import torch

from . import graph as G
from . import learn as LE


def pack(art, b, updates):
    """Canonical bytes of the artifact of problem ``b``. Version 2: a child that is solved, with written means of its weights."""
    more = {} if getattr(art, "made", None) is None else dict(version=2, starts=art.starts, made={k: v[b].flatten().tolist() for k, v in sorted(art.made.items()) if k not in ("O", "Ob")})
    return json.dumps({**dict(version=1, graph=json.loads(art.graphs.text(b)), rule={k: [[float(x) for x in row] for row in v[b].tolist()] for k, v in sorted(art.rule.items())}, updates=int(updates[b])), **more}, sort_keys=True).encode()


def unpack(raws, n, device="cuda", work=0.0, left=1e12):
    """Artifacts back from bytes, ready for ``episode.deploy``."""
    from types import SimpleNamespace
    d = [json.loads(r) for r in raws]
    B = len(d)
    v = {x["version"] for x in d}
    if len(v) != 1 or not v <= {1, 2}:
        raise ValueError("unknown version")
    made = None
    if v == {2}:
        made = {k: torch.tensor([x["made"][k] for x in d], device=device).view(B, *s) for k, s in G.shapes(4).items() if k not in ("O", "Ob")}
    return SimpleNamespace(graphs=G.parse([json.dumps(x["graph"]) for x in d]).to(device), rule={k: torch.tensor([x["rule"][k] for x in d], device=device) for k in d[0]["rule"]}, n=n,
                           work=torch.full((B,), work, device=device), left=torch.full((B,), left, device=device), made=made, starts=d[0].get("starts")), torch.tensor([x["updates"] for x in d], device=device)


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


def solved(raw, X, y, classes, key, seed="deployment", dtype=torch.float64):
    """The same for an artifact of version 2, written out from the description and not from solve.py: features of every start one after the other, leaving out done by leaving out, one solve a time."""
    from . import keyed as KE
    from . import solve as SO
    d = json.loads(raw)
    E, H, n, k = d["starts"], G.H, len(X), int(classes.sum())
    X = X.to(dtype)
    keys, nets = KE.sub(key, E), []
    for e in range(E):
        P = {k_: v[0].to(dtype) for k_, v in G.fresh(keys[e:e + 1], 4, seed).items() if k_ not in ("O", "Ob")}
        for k_ in P:
            spread = torch.tensor([r[LE.FIELDS.index("scale")] for r in d["rule"][k_]], dtype=dtype, device=X.device)
            P[k_] = P[k_] * spread.view(-1, *(1,) * (P[k_].dim() - 1)) + torch.tensor(d["made"][k_], dtype=dtype, device=X.device).view_as(P[k_])
        P["O"], P["Ob"] = torch.eye(H, dtype=dtype, device=X.device)[None], torch.zeros(1, H, dtype=dtype, device=X.device)
        nets.append(P)

    def raws(Q):
        z = [answer(d["graph"]["nodes"], d["graph"], P, Q) for P in nets]
        return torch.cat([torch.nan_to_num(v, 0, 0, 0).clamp(-1e3, 1e3) for v in z], 1)
    F = raws(X)
    mu = F.mean(0)
    var = ((F - mu) ** 2).mean(0)
    s = (var + 1e-4 * mu ** 2 + 1e-6).sqrt()
    size = (var / s ** 2).sum().clamp(min=1e-3).sqrt()
    f = lambda Z: ((Z - mu) / s).clamp(-6, 6) / size
    A = f(F)
    like = lambda U, V: 0.5 * U @ V.T + 0.5 * torch.exp(-0.5 * torch.stack([((u - V) ** 2).sum(1) for u in U]))
    Y = torch.eye(4, dtype=dtype, device=X.device)[y] - classes.to(dtype) / k
    prob = lambda z: z.masked_fill(~classes, -1e9).softmax(-1) * (1 - SO.EPS) + SO.EPS * classes / k

    def ask(Q):
        B, pr, total = f(raws(Q.to(dtype))), [], []
        for lam in SO.LAM:
            alone = []
            for i in range(n):
                rest = [j for j in range(n) if j != i]
                a = torch.linalg.solve(like(A[rest], A[rest]) + lam * torch.eye(n - 1, dtype=dtype, device=X.device), Y[rest])
                alone.append(like(A[i:i + 1], A[rest]) @ a)
            a = torch.linalg.solve(like(A, A) + lam * torch.eye(n, dtype=dtype, device=X.device), Y)
            z, alone = like(B, A) @ a, torch.cat(alone)
            for tau in SO.TAU:
                pr.append(prob(z * tau))
                total.append(SO.SURE * prob(alone * tau)[torch.arange(n), y].log().sum())
        w = torch.stack(total).softmax(0)
        return torch.log(sum(a * b for a, b in zip(w, pr)) + 1e-30)
    return ask
