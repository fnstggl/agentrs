"""Representation growth inside one world, driven by the learner's own cross-validated prediction error.

Coefficients alone cannot express a law outside the span of the learned activations. Here the network that builds the activations changes too, for this world only:
leave one of the *own* runs out, solve the belief from the others in closed form, predict the left-out run, and follow the gradient of that error through the solution into
the features. The signal needs no query, no teacher and no hidden quantity; it rewards features under which runs explain each other, not features that merely fit.
Controls: ``fit`` (same steps on the ordinary fitting error), ``scrambled`` (left-out runs carry the outcomes of another run), and the frozen representation.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from . import neural as N


def _moments(m, runs, dt):
    """Second moments of the current activations for every run of one world."""
    fl = {k: v[0] for k, v in runs.items() if k != "spent"}
    K = len(fl["y"])
    d, r, wt = N.prepare(fl, dt.repeat_interleave(K))
    psi, live, ty = m.activations(d)
    _, n, Q, S, B = psi.shape
    P = psi.reshape(K, n, Q, S * B)
    Pw = P * wt.permute(0, 2, 1)[..., None]
    G = Pw.transpose(-1, -2) @ P
    b = (Pw * r.permute(0, 2, 1)[..., None]).sum(2)
    yy = (wt * r * r).sum(1)
    return G, b, yy, wt.sum((1, 2)) / wt.amax(1).sum(-1).clamp(min=1), (live.sum(0) > 0).to(G.dtype), ty


def _solve(m, G, b, n, s, live, ty):
    W, nn_, S = len(G), live.shape[0], live.shape[1]
    st = m.fast.init(W, nn_, S, ty)
    ev = (G / n.view(-1, 1, 1, 1), b / (n * s).view(-1, 1, 1), n)
    return m.fast.coef(m.fast(st, ev, ev, live.expand(W, nn_, S))) * live[..., None]


def _donor(G, i, n):
    """Runs of an unrelated world with the same number of entities: the hardest control, a real and learnable but irrelevant law."""
    same = np.flatnonzero((G["n"] == G["n"][i]) & (G["family"] != G["family"][i]))
    j = int(same[i % len(same)])
    b = N.batch(G, np.array([j]), np.arange(n))
    return b["runs"], b["dt"]


def own_error(m, runs, dt, mode="held_out"):
    """Share of unexplained variance of the learner's own runs. held_out: every run predicted from the others; fit: predicted from all runs."""
    G, b, yy, n, live, ty = _moments(m, runs, dt)
    K = len(G)
    if mode == "scrambled":
        p = torch.roll(torch.arange(K), 1)
        b_out, yy_out = b[p], yy[p]                                                          # right activations, wrong outcomes
    else:
        b_out, yy_out = b, yy
    if mode == "fit":
        Gi, bi, ni, yi = (v.sum(0, keepdim=True).expand_as(v) for v in (G, b, n, yy))
    else:
        Gi, bi, ni, yi = (v.sum(0, keepdim=True) - v for v in (G, b, n, yy))
    s = torch.sqrt(yi.sum(1) / (ni * G.shape[1]).clamp(min=1) + 1e-8)
    c = (_solve(m, Gi, bi, ni, s, live, ty) * s.view(-1, 1, 1, 1)).reshape(K, G.shape[1], -1, 1)
    e = yy_out - 2 * (b_out[..., None] * c).sum((2, 3)) + (c * (G @ c)).sum((2, 3))
    return e.sum() / yy_out.sum()


def grow(m, runs, dt, steps=20, lr=3e-3, mode="held_out", accept=True):
    """Returns a copy of the learner whose features were changed for this world. ``accept``: keep the best version seen by the held-out error (step 0 included)."""
    if runs["y"].shape[1] < 3:
        return m, []
    g = copy.deepcopy(m)
    ps = [p for k, p in g.named_parameters() if k.startswith("slow.") or k == "fast.lam"]
    opt = torch.optim.Adam(ps, lr=lr, betas=(0.8, 0.99))
    log, best = [], None
    for i in range(steps + 1):
        e = own_error(g, runs, dt, mode)
        log.append(float(e))
        if accept and mode == "held_out" and (best is None or log[-1] < best[0]):
            best = (log[-1], {k: v.detach().clone() for k, v in g.state_dict().items()})
        if i == steps:
            break
        opt.zero_grad()
        torch.log(e + 0.003).backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
    if best is not None:
        g.load_state_dict(best[1])
    return g, log


def one_world(rec, G, k, i, ks=(3, 6, 10), steps=20, lr=3e-3, modes=("held_out", "fit", "scrambled", "unrelated")):
    """Query error (never used for growth) before and after growing, for one stored world after 3, 6 and 10 runs."""
    torch.set_num_threads(1)
    m = N.load(rec)
    g = G[k]
    out = {"family": str(g["family"][i]), "key": list(g["key"][i]), "frozen": {}, **{q: {} for q in modes}, "log": {}}
    for n in ks:
        b = N.batch(g, np.array([i]), np.arange(n))
        with torch.no_grad():
            out["frozen"][n] = float(m.loss(b)[1][0, -1])
        for q in modes:
            src = _donor(g, i, n) if q == "unrelated" else (b["runs"], b["dt"])
            h, log = grow(m, *src, steps, lr, "held_out" if q == "unrelated" else q)
            with torch.no_grad():
                out[q][n] = float(h.loss(b)[1][0, -1])
            if q == "held_out":
                out["log"][n] = [round(v, 4) for v in log]
    return out


def family_job(tag, family, dataset="dev", n=20, steps=20, lr=3e-3, ks=(3, 6, 10)):
    """All growth conditions for the first ``n`` stored worlds of one law."""
    from .neural_eval import ckpt, data
    rec, G, out = ckpt(tag)["model"], data(dataset), []
    for k, g in G.items():
        for i in np.flatnonzero(g["family"] == family)[:n]:
            out.append(one_world(rec, G, k, int(i), ks, steps, lr))
    return {"tag": tag, "family": family, "dataset": dataset, "steps": steps, "lr": lr, "worlds": out}
