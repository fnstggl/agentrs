"""The specialist: a small network whose weights are produced by a parent, and its own learning, differentiable from the independent loss back to the parent.

Weights are lists [W1, b1, ..., Wn, bn] of [B, ...] tensors. ``unroll`` trains with the generated update rule. With ``exact`` every step stays in the graph
(second derivatives included), so d(loss on independent rows)/d(parent) runs through every update. ``first_order`` drops the derivative of the
gradient with respect to the weights, ``last`` keeps only the last steps in the graph.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import rule as R


def shapes(d, h, k, layers=1):
    s = [(d, h), (1, h)]
    for _ in range(layers - 1):
        s += [(h, h), (1, h)]
    return s + [(h, k), (1, k)]


def forward(P, X, mask=None):
    """X [B, n, d] -> logits [B, n, C]; ``mask`` [B, C] = classes that exist in the problem."""
    h = X
    for i in range(0, len(P) - 2, 2):
        h = torch.relu(h @ P[i] + P[i + 1])
    z = h @ P[-2] + P[-1]
    return z if mask is None else z.masked_fill(~mask[:, None], -1e9)


def nll(P, X, y, mask=None, w=None):
    """Mean loss per problem [B]. ``w`` [B, n]: weights of the rows."""
    l = -torch.gather(torch.log_softmax(forward(P, X, mask), -1), 2, y.unsqueeze(-1)).squeeze(-1)
    return l.mean(1) if w is None else (l * w).sum(1) / w.sum(1).clamp(min=1e-6)


def random_init(d, h, k, B, gen, layers=1):
    """Ordinary initial weights, one independent draw per problem."""
    return [torch.zeros(B, *s) if s[0] == 1 else torch.randn(B, *s, generator=gen) * (math.sqrt(2.0 / s[0]) if i < 2 * layers else 1.0 / s[0]) for i, s in enumerate(shapes(d, h, k, layers))]


def coefficients(z, P, T):
    """z: [B, D] for the whole network or [B, tensors, D] for each tensor its own rule."""
    n = len(P)
    dep = [2 * (i // 2) / max(1, n - 2) for i in range(n)]
    isw = [p.shape[1] != 1 for p in P]
    if z.dim() == 2:
        return [R.decode(z, dep, isw, T)] * n
    return [R.decode(z[:, i], dep, isw, T) for i in range(n)]


def coefficients_named(z, dep, isw, T):
    """The same for any list of tensors: position in the network ``dep`` in [0, 1] and whether each is a weight are given."""
    return [R.decode(z[:, i], dep, isw, T) for i in range(len(dep))]


def step(c, P, G, m, v, t):
    """One update of every tensor by its own coefficients. Out of place."""
    out = ([], [], [])
    for i in range(len(P)):
        ci = dict(c[i], lr=c[i]["lr"][:, i:i + 1], isw=c[i]["isw"][i:i + 1])
        for o, q in zip(out, R.apply(ci, [P[i]], [G[i]], [m[i]], [v[i]], t)):
            o.append(q[0])
    return out


def unroll(P, z, X, y, steps, mask=None, w=None, exact=True, first_order=False, last=None, T=None, trace=False, state=None, start=0, snaps=None):
    """Full-batch learning from (X, y). Returns the trained weights (and the training losses).

    ``T`` is the horizon the schedule is laid out for; without it the run is a budget of its own (T = steps) and two runs of different length are two
    experiments, not two points of one curve. For a curve give ``T`` and ``snaps``: {step: weights} from one run. ``state`` = (m, v) with ``start`` continues a
    run exactly; ``trace`` then also returns the state."""
    T = T or max(start + steps, 1)
    B = P[0].shape[0]
    c = coefficients(z, P, T)
    m, v = state if state is not None else ([torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P])
    L, out = [], {}
    for s in range(start, start + steps):
        if snaps is not None and s in snaps:
            out[s] = P
        keep = exact and (last is None or s >= start + steps - last)
        if not keep:
            P = [p.detach() for p in P]
            m, v = [q.detach() for q in m], [q.detach() for q in v]
        q = P if (keep and not first_order and P[0].requires_grad) else [p.detach().requires_grad_(True) for p in P]
        with torch.enable_grad():
            l = nll(q, X, y, mask, w)
            g = torch.autograd.grad(l.sum(), q, create_graph=keep and not first_order)
        if not keep:
            with torch.no_grad():
                P, m, v = step(c, P, g, m, v, torch.full((B,), s))
        else:
            P, m, v = step(c, P, g, m, v, torch.full((B,), s))
        L.append(l.detach())
    if snaps is not None:
        return {**out, **({start + steps: P} if start + steps in snaps else {})}
    return (P, torch.stack(L, 1) if L else torch.zeros(B, 0), (m, v)) if trace else P
