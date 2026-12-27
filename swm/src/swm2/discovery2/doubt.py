"""Does the learner know what it does not know? (directive, section 20)

ordinary   paths drawn from the belief after k experiments: how often does the interval contain the true course, and are the uncertain answers the wrong ones?
blind      the same experiments, but one control is never touched. A second world in which this control acts the other way round would have given exactly the same observations, so nobody can know which one is
           real. Questions that use this control must stay open: the interval has to be wide, and it should contain the answers of both worlds
self       check of the instrument: the truth is replaced by a course drawn from the belief itself; coverage must then be the nominal one
"""
from __future__ import annotations

import numpy as np

from . import grown as W
from . import hybrid as H
from . import labs as L
from . import scholar as Z
from .rec import rng

LEVELS = (0.5, 0.8, 0.95)


def posterior(prior, b):
    """Closed-form belief of the network alone, as ``Hybrid`` computes it: means [C,P], Cholesky factors of the precision."""
    p = W.Evident(prior, b) if isinstance(prior, W.Base) else prior
    C, V = b.N, b.N + b.M
    X = np.concatenate([p.along(q["y"], q["U"], b.dt, C) for q in b.runs]).astype(float)
    r = np.concatenate([q["r"] for q in b.runs])
    v0 = np.concatenate([np.repeat((2 * q["sigma"] ** 2 / b.dt ** 2)[None], q["T"], 0) for q in b.runs]) + getattr(p, "noise", 0.0)
    lv, M, F = np.log(p.variances(V)), [], []
    for i in range(C):
        w = 1.0 / (np.exp(p.logs) + v0[:, i])
        A, g = (X[:, i] * w[:, None]).T @ X[:, i], (X[:, i] * w[:, None]).T @ r[:, i]
        c = np.linalg.solve(A + np.diag(np.exp(-lv)) + 1e-4 * np.eye(len(g)), g)
        l2 = np.clip(lv + np.concatenate([np.repeat(p.tighten(c, V), p.k), [0.0]]), -8, 4)
        K = A + np.diag(np.exp(-l2)) + 1e-4 * np.eye(len(g))
        M.append(np.linalg.solve(K, g)), F.append(np.linalg.cholesky(K))
    return p, np.stack(M), F


def courses(prior, b, y0, U, T, draws, r):
    """[questions, 1 + draws, T+1, C]: course of the mean belief and of draws, in the learner's own units."""
    p, m, F = posterior(prior, b)
    w = np.stack([m] + [m + np.stack([np.linalg.solve(F[i].T, r.normal(size=m.shape[1])) for i in range(b.N)]) for _ in range(draws)])
    B, S, C = len(y0), len(w), b.N
    lo, hi = Z.Scholar.seen(None, b)
    y, u, w = np.repeat(y0 / b.scale, S, 0), np.repeat(U, S, 0), np.tile(w, (B, 1, 1))
    a, mem, out = 1 - np.exp(-b.dt / p.tau), np.zeros((B * S, C + b.M, 2), np.float32), [y]
    for t in range(T):
        x = np.concatenate([y, u[:, t]], 1).astype(np.float32)
        mem = mem + a * (x[..., None] - mem)
        y = np.clip(y + b.dt * np.einsum("bcp,bcp->bc", p.feats(x, mem, C), w), lo.T, hi.T)
        out.append(y)
    return np.stack(out, 1).reshape(B, S, T + 1, C)


def score(P, truth, tol):
    """P [B,1+S,t,C] (first: mean), truth [B,t,C], tol: what no measurement could tell apart."""
    D, e = P[:, 1:], np.abs(P[:, 0] - truth)
    sd = D.std(1) + 1e-9
    out = {}
    for q in LEVELS:
        lo, hi = np.quantile(D, [(1 - q) / 2, (1 + q) / 2], axis=1)
        out[f"covers {q}"] = float(((truth >= lo - tol) & (truth <= hi + tol)).mean())
    k = lambda v: np.argsort(np.argsort(v.ravel()))
    out["uncertain answers are the wrong ones"] = float(np.corrcoef(k(sd), k(e))[0, 1])
    out["error over doubt"] = float(np.quantile(np.maximum(e - tol, 0) / sd, 0.8) / 1.2816)                 # 1 = right size of doubt; 3 = three times too sure
    out["doubt"], out["error"] = float(np.log(np.sqrt((sd ** 2).mean()))), float(np.log(np.sqrt((e ** 2).mean()) + 1e-6))
    return out


def study(net, split="dev", fams=None, per=2, first=22000, ks=(1, 4, 12), draws=32, quest=6, seed=0):
    prior = {"kernel": W.Base}.get(net.split(".")[1].split("_")[0], H.Prior)(net)
    rows = []
    for f in fams or L.families(split):
        for i in L.usable(split, f, per, first=first)[0]:
            w, j, _ = L.cached(split, f, i)
            sp, r = w.spec(), rng("doubt", *w.key, seed)
            acts = [L.sample_action(sp, r) for _ in range(max(ks))]
            y0, U, T = j.y0[:quest], j.U[:quest], w.T_long
            at = np.array([T // 4, T // 2, T])
            row = {"family": f, "world": int(i), "chance": bool(w.chance), "ordinary": {}, "self": {}}
            hid = None
            if w.M and not w.fixed:                                                          # the control that matters most in the questions
                tape = lambda: rng("truth", "eval", *w.key, 0)
                quiet = lambda c: np.where(np.arange(w.M) == c, 0.0, U)
                real = w.simulate(y0, U, T, tape())
                d = [float((((real - w.simulate(y0, quiet(c), T, tape())) / j.scale) ** 2).mean()) for c in range(w.M)]
                c = int(np.argmax(d))
                use = np.abs(U[:, :, c]).sum(1) > 0
                if use.sum() >= 1 and d[c] > 1e-4:
                    twin = w.simulate(y0, np.where(np.arange(w.M) == c, -U, U), T, tape())
                    hid = (c, use, real, twin)
                    row.update(blind={}, seeing={})
            for name, A in (("ordinary", acts), ("blind", None)):
                if name == "blind":
                    if hid is None:
                        continue
                    A = [dict(a, segs=[s for s in a["segs"] if s[2] != hid[0]]) for a in acts]
                b, st = Z.Belief(sp), L.fresh_state(w, 1e9)
                for n, a in enumerate(A, 1):
                    st, ob = L.transition(w, st, a)
                    b.add(ob)
                    if n not in ks:
                        continue
                    P = courses(prior, b, y0, U, T, draws + 1, rng("doubt draws", *w.key, n, seed))[:, :, at]
                    tol = 0.25 * w.sigma / b.scale
                    if name == "ordinary":
                        row["ordinary"][n] = score(P[:, :-1], j.truth[:quest][:, at] / b.scale, tol)
                        row["self"][n] = score(P[:, :-1], P[:, -1], 0.0)
                    if hid is not None:
                        c, use, real, twin = hid
                        q = {k: score(P[use][:, :-1], v[use][:, at] / b.scale, tol) for k, v in (("real", real), ("twin", twin))}
                        lo, hi = np.quantile(P[use][:, 1:-1], [0.025, 0.975], axis=1)
                        far = np.abs(real - twin)[use][:, at] / b.scale > 4 * tol             # only where the two worlds really differ
                        both = np.all([(v[use][:, at] / b.scale >= lo - tol) & (v[use][:, at] / b.scale <= hi + tol) for v in (real, twin)], 0)
                        row["blind" if name == "blind" else "seeing"][n] = {**q["real"], "twin covered 0.95": q["twin"]["covers 0.95"], "contains both answers": float(both[far].mean()) if far.any() else None}
            rows.append(row)
    return {"net": net, "ks": list(ks), "draws": draws, "rows": rows}


def table(rows, ks):
    from .views import boot
    out = {}
    for c in ("ordinary", "self", "blind", "seeing"):
        R_ = [r for r in rows if c in r]
        for n in map(str, ks):
            q = [{str(k): v for k, v in r[c].items()}[n] for r in R_]
            for m in q[0] if q else ():
                g = [(r["family"], z[m]) for r, z in zip(R_, q) if z[m] is not None]
                if g:
                    out.setdefault(c, {}).setdefault(m, {})[n] = boot([v for _, v in g], [f for f, _ in g])
    a = [r for r in rows if "blind" in r]
    if a:
        for n in map(str, ks):
            z = lambda c: np.array([{str(k): v for k, v in r[c].items()}[n]["doubt"] for r in a])
            out.setdefault("doubt about the untouched control against the same questions with it tried (log ratio)", {})[n] = boot(z("blind") - z("seeing"), [r["family"] for r in a])
    return out
