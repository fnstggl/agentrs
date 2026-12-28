"""A memory of forms on top of the sequential learner (relations.py). What is remembered of a solved problem is no answer and no row but the form of every hypothesis (which inputs matter, at what scale, in
which combination) with the recurrent state of its revision. Stages, each with its own count of evidence:

  propose    the forms after the last row of a problem
  write      a learned gate decides, for every hypothesis, part and input, how much of the change against the first expectations is kept (``Boundary``), given how much evidence stands behind it
  retrieve   the kept forms enter the next problem as further hypotheses beside the untouched first expectations
  validate   exact beliefs: the kept forms and the fresh ones compete by their leave-one-out forecasts of the first rows and by every forecast after that; the prior share of the memory is learned
  apply      the mixture forecasts; revise: the kept forms go on being revised during the problem, and what comes out is written again

The gate and the shares are trained by the benefit in LATER problems only. The sequential learner itself stays as it was trained without any memory."""
import math

import torch
import torch.nn as nn

from . import relations as RE

F_IN = ("a", "s", "l")


class Boundary(nn.Module):
    def __init__(self, H=24, K=6):
        super().__init__()
        self.cfg = dict(H=H, K=K)
        self.gate = nn.Sequential(nn.Linear(H + 3 + 3 + 3, 32), nn.GELU(), nn.Linear(32, 3 + H))
        self.whole = nn.Sequential(nn.Linear(H + 4, 32), nn.GELU(), nn.Linear(32, 2))
        self.share = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        self.sharp = nn.Parameter(torch.zeros(()))
        for n in (self.gate, self.whole, self.share):
            nn.init.normal_(n[-1].weight, 0, 0.01)
            nn.init.zeros_(n[-1].bias)

    def write(self, m, f, live, record):
        """End of a problem -> the start of its descendants. ``record`` [B, K, 4]: mean leave-one-out score against the fresh forms, belief, problems written so far, rows"""
        s = m.start(len(f["a"]))
        now, new = torch.stack([f["a"], f["s"], f["l"][:, :, None].expand_as(f["a"])], -1), torch.stack([s["a"], s["s"], s["l"][:, :, None].expand_as(s["a"])], -1)
        r = record[:, :, None, None].expand(*f["a"].shape, -1)
        o = self.gate(torch.cat([f["h"], now / 3 + 1, now - new, r[..., :3]], -1))
        g = torch.sigmoid(o[..., :3] + 1) * live[:, None, None, :, None]
        z = new + g * (now - new)
        w = torch.sigmoid(self.whole(torch.cat([(f["h"] * live[:, None, None, :, None]).sum(3) / live.sum(1).clamp(min=1)[:, None, None, None], record[:, :, None].expand(-1, -1, m.M, -1)], -1)) + 1)
        h = s["h"] + torch.sigmoid(o[..., 3:]) * (f["h"] - s["h"])
        return dict(a=z[..., 0], s=z[..., 1], l=z[..., 2].mean(2), part=s["part"] + w[..., 0] * (f["part"] - s["part"]), noise=s["noise"] + w[..., 1].mean(2) * (f["noise"] - s["noise"]), h=h)


def joined(a, b):
    return {q: torch.cat([a[q], b[q]], 1) for q in RE.FORM + ("h",)}


def half(f, i, K):
    return {q: v[:, i * K:(i + 1) * K] for q, v in f.items()}


class Double:
    """The sequential learner with its hypotheses twice: memory first, fresh ones after them. Same parameters."""

    def __init__(self, m, times):
        self.m, self.times = m, times

    def __enter__(self):
        self.K = self.m.K
        self.m.K = self.K * self.times
        return self.m

    def __exit__(self, *a):
        self.m.K = self.K


def score(m, f, R):
    """Mean leave-one-out score of every hypothesis [B, K]"""
    return torch.gather(m.left_out(f, R), 3, R["y"][:, None, :, None].expand(-1, m.K, -1, 1))[..., 0].mean(2)


def solve(m, bd, kept, ep, cuts, record, graph=True, memory=True, trust=True):
    """One problem with the forms ``kept`` (None: none) beside the fresh ones -> [log probabilities of the questions per cut], final state of the leading half, evidence, share of memory per cut"""
    B, K, fresh = len(ep["X"]), m.K, m.start(len(ep["X"]))
    if kept is None or not memory:
        out, f = m.acquire(ep["X"], ep["y"], ep["k"], cuts, ep["Xq"], graph)
        return [o[0] for o in out], f, None, None
    old, out, share = 0, [], []
    with Double(m, 2):
        f = joined(kept, fresh)
        w0 = torch.log_softmax(m.w0, 0)[None]
        p = bd.share(record).squeeze(-1) if trust else torch.zeros(B, K)                     # prior weight of every kept form against its fresh twin
        lw = torch.cat([w0 + p, w0.expand(B, -1)], 1)
        lw = torch.log_softmax(lw, 1)
        tau = torch.cat([m.tau, m.tau]).exp()
        for c in cuts:
            if old:
                lp = m.forecast(f, R, ep["X"][:, old:c])
                lw = torch.log_softmax(lw + tau * torch.gather(lp, 3, ep["y"][:, None, old:c, None].expand(-1, m.K, -1, 1))[..., 0].sum(2), 1)
            R = m.rows(ep["X"][:, :c], ep["y"][:, :c], ep["k"])
            if not old:                                                                      # the first rows judge the forms before any of them has been revised on these rows
                lw = torch.log_softmax(lw + bd.sharp.exp() * c * score(m, f, R), 1)
            for t in range(m.first if not old else m.again):
                f = m.revise(f, R, graph, None, t)
            q = m.forecast(f, R, ep["Xq"])
            out.append(torch.logsumexp(q + lw[:, :, None, None], 1))
            share.append(lw[:, :K].exp().sum(1))
            old = c
        f = dict(f, logw=lw)
    return out, f, lw, share


def live_through(m, bd, probs, cuts=(8, 16, 32), graph=True, arm="memory", other=None):
    """A life. ``arm``: "memory"; "none"; "shuffled" (the memory of another life), "misleading" (kept forms with the inputs exchanged), "fixed" (the forms after the first problem are never revised or
    rewritten), "believed" (memory without the fresh forms beside it is not offered: the share is not judged by the first rows). -> losses [T, cuts] as tensors [B], shares"""
    kept, rec, L, shares, K = None, None, [], [], m.K
    for t, ep in enumerate(probs):
        use = kept
        if use is not None and arm == "shuffled":
            use = {q: v.roll(1, 0) for q, v in use.items()}
        if use is not None and arm == "misleading":
            live = (ep["X"].std(1) > 1e-6)
            ix = torch.stack([torch.cat([torch.randperm(int(l.sum()), generator=torch.Generator().manual_seed(b)), torch.arange(int(l.sum()), len(l))]) for b, l in enumerate(live)])
            use = {q: (v.gather(3, ix[:, None, None].expand(-1, v.shape[1], v.shape[2], -1)) if q in "as" else v.gather(2, ix[:, None].expand(-1, v.shape[1], -1)) if q == "l"
                       else v.gather(3, ix[:, None, None, :, None].expand(-1, v.shape[1], v.shape[2], -1, v.shape[4])) if q == "h" else v) for q, v in use.items()}
        out, f, lw, share = solve(m, bd, use, ep, cuts, rec, graph, arm != "none")
        L.append([-RE.right(o, ep["yq"]).mean(1) for o in out])
        shares.append(share)
        if arm == "none" or (arm == "fixed" and kept is not None):
            continue
        R = m.rows(ep["X"], ep["y"], ep["k"])
        if use is not None:                                                                  # of memory and fresh, hypothesis by hypothesis, the descendants go on that are believed more
            a, b = half(f, 0, K), half(f, 1, K)
            g = torch.sigmoid(a["logw"] - b["logw"])
            blend = lambda x, y: x * g.view(g.shape + (1,) * (x.dim() - 2)) + y * (1 - g).view(g.shape + (1,) * (x.dim() - 2))
            f = {q: blend(a[q], b[q]) for q in RE.FORM + ("h",)}
        gain = score(m, f, R) - score(m, m.start(len(ep["X"])), R)
        w = torch.log_softmax(gain * R["y"].shape[1], 1)
        rec = torch.stack([gain, w.clamp(min=-9) / 9, torch.full_like(gain, math.log(1 + t + 1) / 2), torch.full_like(gain, 1.0)], -1)
        kept = bd.write(m, f, R["live"], rec)
    return L, shares
