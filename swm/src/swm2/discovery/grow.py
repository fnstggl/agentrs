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


# ---- version 2: new activations beside the old ones ------------------------------------------------------------------------------------------------
class Both(torch.nn.Module):
    """The learned activations, unchanged, plus a few new ones that belong to this world."""

    def __init__(self, old, new):
        super().__init__()
        self.old, self.new = old, new
        self.B, self.mem, self.Bs = old.B + new.B, old.mem + new.mem, old.Bs + new.Bs

    def pre(self, f):
        with torch.no_grad():
            h, st, c = self.old.pre(f)
        g, su, d = self.new.pre(f)
        self.cut = h.shape[-1]
        return torch.cat([h, g], -1), torch.cat([st, su], -1), torch.cat([c, d], -1)

    def cell(self, h, c, s, part=1.0):
        k, m = self.cut, self.old.mem
        return torch.cat([self.old.cell(h[..., :k], c[..., :m], s[..., :m], part), self.new.cell(h[..., k:], c[..., m:], s[..., m:], part)], -1)

    def join(self, st, s):
        a, m = self.old.Bs, self.old.mem
        o, n = self.old.join(st[..., :a], s[..., :m]), self.new.join(st[..., a:], s[..., m:])
        return torch.cat([o[..., :a], n[..., :self.new.Bs], s], -1)

    forward = N.Slow.forward


def sprout(m, new, strength=0.0):
    """Learner whose belief covers old and new activations. ``new``: a small ``Slow`` network. Old activations, priors and strengths stay as they were."""
    g = copy.deepcopy(m)
    for p in g.parameters():
        p.requires_grad_(False)
    B0, S0, b, s = m.slow.B, m.slow.Bs, new.B, new.Bs
    f = N.Solve(B0 + b)
    at = torch.tensor(list(range(S0)) + list(range(S0 + s, S0 + s + B0 - S0)))
    with torch.no_grad():
        f.lam.fill_(strength)
        f.lam[..., at] = m.fast.lam
        f.prior[..., at] = m.fast.prior
    f.prior.requires_grad_(False)
    g.fast, g.slow, g.kind = f, Both(g.slow, new), "solve"
    g.cfg = dict(m.cfg, B=B0 + b, mem=g.slow.mem, kind="solve")
    return g


def rejoin(g, m):
    """Growth uses the plain closed-form belief; if the learner weighs its evidence (``recall``), the grown one does so again afterwards."""
    if m.kind not in ("recall", "revise"):
        return g
    f = N.KINDS[m.kind](g.slow.B, D=m.cfg["D"], iters=m.cfg["iters"])
    with torch.no_grad():
        f.lam.copy_(g.fast.lam)
        f.prior.copy_(g.fast.prior)
        for k, v in m.fast.state_dict().items():
            if k not in ("lam", "prior"):
                f.state_dict()[k].copy_(v)
    g.fast, g.kind = f, m.kind
    g.cfg = dict(g.cfg, kind=m.kind)
    return g


def grow2(m, new, runs, dt, steps=20, lr=1e-2, keep_out=True, strength=0.0):
    """Grow new activations by the error on left-out own runs. With ``keep_out`` one run (the latest) is not used for growing and decides whether, and after how many steps, the new
    activations are adopted: the learner keeps its old representation unless the new one predicts an experience better that it was not built from."""
    K = runs["y"].shape[1]
    if K < 4:
        return m, {"adopted": False}
    g = sprout(m, copy.deepcopy(new), strength)
    ps = [p for p in g.slow.new.parameters()] + [g.fast.lam]
    for p in ps:
        p.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=lr, betas=(0.8, 0.99))
    pick = lambda ix: {k: v[:, ix] for k, v in runs.items()}
    tr, te = (pick(list(range(K - 1))), pick([K - 1])) if keep_out else (runs, None)

    @torch.no_grad()
    def outside(q):
        c, s, _ = q.adapt(tr, dt)[-1]
        d, r, w = N.prepare({k: v[0] for k, v in te.items() if k != "spent"}, dt)
        e = r - torch.einsum("lnqsb,nsb->lqn", q.activations(d)[0], (c * s.view(-1, 1, 1, 1))[0])
        return float((w * e * e).sum() / (w * r * r).sum())

    best = (outside(m), None, -1) if keep_out else None
    log = [best[0]] if keep_out else []
    for i in range(steps + 1):
        e = own_error(g, tr, dt)
        if keep_out and i % 4 == 0:
            z = outside(g if m.kind not in ("recall", "revise") else rejoin(copy.deepcopy(g), m))
            log.append(z)
            if z < 0.95 * best[0]:
                best = (z, {k: v.detach().clone() for k, v in g.state_dict().items()}, i)
        if i == steps:
            break
        opt.zero_grad()
        torch.log(e + 0.003).backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
    if keep_out:
        if best[1] is None:
            return m, {"adopted": False, "log": log}
        g.load_state_dict(best[1])
    return rejoin(g, m), {"adopted": True, "log": log, "steps": best[2] if keep_out else steps}


def meta(tag, families, steps=300, inner=8, lr_in=1e-2, lr=3e-3, worlds=3, seed=0, name=None, dataset="train"):
    """Learns where new activations should start (and how strongly they are held back), so that a few growth steps on the runs of a new world help on its *future* experiments.
    First-order: the gradient of the query error at the grown weights moves the start. The base learner is frozen and has never practised ``families`` if its tag says so."""
    import os
    import pickle
    import time
    from . import records as R
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    m, G, r, t0 = N.load(ckpt(tag)["model"]), data(dataset), np.random.default_rng([seed, 77]), time.time()
    new, lam = fresh(seed=seed), torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam(list(new.parameters()) + [lam], lr=lr)
    where = [(k, np.flatnonzero(g["family"] == f)) for f in families for k, g in G.items() if (g["family"] == f).any()]
    hist = []
    for s in range(steps):
        for o in opt.param_groups:
            o["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        opt.zero_grad()
        got = []
        for w in range(worlds):
            k, ix = where[int(r.integers(len(where)))]
            n = int(r.integers(4, 11))
            i = int(r.choice(ix))
            regs = G[k]["after"][i].max() > 0
            b = N.batch(G[k], np.array([i]), np.arange(n) if regs else r.permutation(10)[:n])
            h, _ = grow2(m, new, b["runs"], b["dt"], inner, lr_in, False, float(lam))
            hp = {q: p for q, p in h.slow.new.named_parameters()}
            for p in h.parameters():
                p.requires_grad_(False)
            for p in list(hp.values()) + [h.fast.lam]:
                p.requires_grad_(True)
                p.grad = None
            c = h.loss(b, credit=[n])[1][0, -1]
            with torch.no_grad():
                base = m.loss(b, credit=[n])[1][0, -1]
            torch.log(c + 0.01).backward()
            for q, p in new.named_parameters():
                p.grad = (0 if p.grad is None else p.grad) + hp[q].grad / worlds
            at = [j for j in range(h.slow.B) if m.slow.Bs <= j < m.slow.Bs + new.Bs or j >= m.slow.B + new.Bs]
            lam.grad = (0 if lam.grad is None else lam.grad) + h.fast.lam.grad[..., at].sum().view(1) / worlds
            got.append((float(torch.log(c + 0.01)), float(torch.log(base + 0.01))))
        torch.nn.utils.clip_grad_norm_(new.parameters(), 1.0)
        opt.step()
        hist.append(np.mean(got, 0).round(4).tolist())
    name = name or f"SP_{tag}_{'-'.join(families)}_{seed}.pkl"
    pickle.dump({"state": {k: v.detach().numpy() for k, v in new.state_dict().items()}, "strength": float(lam), "families": list(families), "tag": tag}, open(os.path.join(R.ART, name), "wb"))
    return {"name": name, "families": list(families), "tag": tag, "steps": steps, "inner": inner, "lr_in": lr_in, "strength": float(lam), "history": hist, "s": round(time.time() - t0)}


def one_world2(m, new, G, k, i, ks=(4, 6, 10), steps=20, lr=1e-2, strength=0.0):
    g = G[k]
    out = {"family": str(g["family"][i]), "key": list(g["key"][i]), "frozen": {}, "accept": {}, "always": {}, "unrelated": {}, "adopted": {}}
    for n in ks:
        b = N.batch(g, np.array([i]), np.arange(n))
        q = lambda h: float(h.loss(b)[1][0, -1])
        with torch.no_grad():
            out["frozen"][n] = q(m)
        for name, src, ko in (("accept", (b["runs"], b["dt"]), True), ("always", (b["runs"], b["dt"]), False), ("unrelated", _donor(g, i, n), False)):
            h, log = grow2(m, new, *src, steps, lr, ko, strength)
            with torch.no_grad():
                out[name][n] = q(h)
            if ko:
                out["adopted"][n] = bool(log["adopted"])
    return out


def fresh(B=6, mem=2, width=24, seed=0):
    torch.manual_seed(seed)
    return N.Slow(B, mem, width, "wide")


def family_job2(tag, family, dataset="dev", n=12, steps=20, lr=1e-2, ks=(4, 6, 10), start=None):
    """``start``: file with learned starting weights for new activations; None = random."""
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    m, G, out = N.load(ckpt(tag)["model"]), data(dataset), []
    new, strength = fresh(), 0.0
    if start:
        import os
        import pickle
        from . import records as R
        d = pickle.load(open(os.path.join(R.ART, start), "rb"))
        new.load_state_dict({k: torch.tensor(v) for k, v in d["state"].items()})
        strength = d["strength"]
    for k, g in G.items():
        for i in np.flatnonzero(g["family"] == family)[:n]:
            out.append(one_world2(m, new, G, k, int(i), ks, steps, lr, strength))
    return {"tag": tag, "family": family, "dataset": dataset, "steps": steps, "lr": lr, "start": start, "worlds": out}
