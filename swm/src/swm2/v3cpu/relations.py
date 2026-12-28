"""A learner that acquires row by row: K competing explanations of how rows are related, revised by their own prediction failures.

One hypothesis is a similarity of rows: a sum of M local parts, each with a scale of its own for every input (absolute and squared differences), and a linear part. Given a similarity, what follows from
the revealed rows is computed exactly (a linear solve); what has to be LEARNED is which similarity to expect and how to change it. All state is kept per hypothesis:

  beliefs   log w [B, K]: every row is forecast by every hypothesis before its label is shown; the log scores revise the beliefs
  form      scales a [B, K, M, D], s [B, K, M, D], linear l [B, K, D], strengths, noise
  memory    h [B, K, M, D, H], one small recurrent state per hypothesis, part and input: what earlier revisions of this scale have seen

``rule``: "learned" (below), "descent" (ordinary gradient ascent on the same leave-one-out score with trained step sizes) or "none" (trained first expectations and exact beliefs only).
``late="blind"``: a rival that is trained and used without any message about its failures once more than eight rows are known; new rows still enter the exact solve, the beliefs and the facts about inputs.

``revise`` is the learned update: every hypothesis looks at how each revealed row would have been forecast without it (leave-one-out, exact), and the failures reach the state of every scale as a
derivative of its own. The same small network serves every input, part and hypothesis, and classes enter by their residuals only, so neither the order of inputs nor the names of classes can matter.

Given by people: the family of similarities, the exact solve, the leave-one-out signal. Learned: the first expectations, the rule of revision with its memory, trust in forecasts, weight of evidence."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..investigation.episodes import C, D

FORM = ("a", "s", "l", "part", "noise")


class Relations(nn.Module):
    def __init__(self, K=6, M=3, H=24, first=4, again=2, rule="learned", D=D, late="full"):
        super().__init__()
        self.cfg = dict(K=K, M=M, H=H, first=first, again=again, rule=rule, D=D, late=late)
        self.rule, self.D, self.late = rule, D, late
        self.K, self.M, self.H, self.first, self.again = K, M, H, first, again
        r = torch.Generator().manual_seed(1)
        self.a0, self.s0 = nn.Parameter(-2.5 + torch.randn(K, M, generator=r) * 0.7), nn.Parameter(-3.0 + torch.randn(K, M, generator=r) * 0.7)
        self.l0, self.part0, self.noise0 = nn.Parameter(-4.0 + torch.randn(K, generator=r) * 0.5), nn.Parameter(-0.7 + torch.randn(K, M, generator=r) * 0.3), nn.Parameter(torch.full((K,), -1.0))
        self.const = nn.Parameter(torch.zeros(K))
        self.h0 = nn.Parameter(torch.randn(K, M, H, generator=r) * 0.3)
        self.w0, self.tau = nn.Parameter(torch.zeros(K)), nn.Parameter(torch.zeros(K))
        n_in = 3 + 3 + 3 + 4 + 1                                                             # scales, derivatives, their sizes, facts about the input, rows seen
        self.look = nn.Sequential(nn.Linear(n_in, 48), nn.GELU(), nn.Linear(48, H))
        self.pool = nn.Linear(H + 4, H)
        self.cell = nn.GRUCell(2 * H, H)
        self.out = nn.Linear(H, 3)
        self.global_ = nn.Sequential(nn.Linear(H + 4, 32), nn.GELU(), nn.Linear(32, 2 + 0))
        self.trust = nn.Sequential(nn.Linear(H + 2, 32), nn.GELU(), nn.Linear(32, 1))
        if rule == "descent":
            self.rate = nn.Parameter(torch.full((len(FORM), max(first, again)), 0.0))        # log step sizes, one per part of the form and round
        for m in (self.out, self.global_[-1], self.trust[-1]):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)

    # ---- one hypothesis
    def start(self, B):
        e = lambda p, *s: p[None].expand(B, *p.shape).reshape(B, *p.shape, *s)
        x = lambda p: p[None, ..., None].expand(B, *p.shape, self.D)
        return {"a": x(self.a0), "s": x(self.s0), "l": x(self.l0), "part": e(self.part0), "noise": e(self.noise0), "h": self.h0[None, :, :, None].expand(B, self.K, self.M, self.D, self.H),
                "logw": torch.log_softmax(self.w0, 0)[None].expand(B, -1)}

    def similar(self, f, dist, dot):
        """dist = (|x - x'|, (x - x')^2) [B, n, m, D], dot = products [B, n, m, D] -> similarity [B, K, n, m]"""
        B, n, m, D = dot.shape
        A = torch.cat([f["a"].exp(), f["s"].exp()], -1).reshape(B, -1, 2 * D)
        g = torch.exp(-(torch.cat(dist, -1).reshape(B, n * m, 2 * D) @ A.transpose(1, 2))).reshape(B, n, m, self.K, self.M)
        G = (g * f["part"].exp()[:, None, None]).sum(-1) + self.const.exp().repeat(self.K // len(self.const))
        L = (dot.reshape(B, n * m, D) @ f["l"].exp().transpose(1, 2)).reshape(B, n, m, self.K)
        return (G + L).permute(0, 3, 1, 2)

    def level(self, f, live):
        """Summary of a hypothesis [B, K, H]"""
        m = live[:, None, None, :, None]
        return (f["h"] * m).sum((2, 3)) / (m.sum((2, 3)) * self.M).clamp(min=1)

    def calibrated(self, f, live, mean, var, n, mask):
        """Means [B, K, m, C] and variances [B, K, m] of the scores -> log probabilities; how much a score counts is learned from its uncertainty and the state of the hypothesis"""
        u = self.level(f, live)[:, :, None].expand(-1, -1, mean.shape[2], -1)
        t = self.trust(torch.cat([u, var.clamp(min=1e-6).log()[..., None], torch.full_like(var, math.log(n) / 4)[..., None]], -1))
        z = mean * torch.exp(1.5 + t)
        return torch.log_softmax(z.masked_fill(~mask[:, None, None], -1e9), -1)

    def solve(self, f, R):
        """Inverse of similarity + noise for the revealed rows"""
        S = self.similar(f, R["dist"], R["dot"])
        return S, torch.linalg.inv(S + (f["noise"].exp() + 1e-2)[..., None, None] * torch.eye(S.shape[-1]))

    def left_out(self, f, R):
        """Every revealed row forecast from the others, exactly -> log probabilities [B, K, n, C]"""
        _, A = self.solve(f, R)
        v = 1 / torch.diagonal(A, dim1=-2, dim2=-1)
        return self.calibrated(f, R["live"], R["Y"][:, None] - (A @ R["Y"][:, None]) * v[..., None], v, R["Y"].shape[1], R["mask"])

    def forecast(self, f, R, Xq):
        S, A = self.solve(f, R)
        d = R["X"][:, :, None] - Xq[:, None]
        G = self.similar(f, (d.abs(), d * d), R["X"][:, :, None] * Xq[:, None])               # [B, K, n, q]
        W = A @ G
        own = f["part"].exp().sum(-1) + self.const.exp().repeat(self.K // len(self.const))
        var = own[..., None] + torch.einsum("bqd,bkd->bkq", Xq * Xq, f["l"].exp()) - (G * W).sum(2)
        return self.calibrated(f, R["live"], W.transpose(2, 3) @ R["Y"][:, None], var.clamp(min=1e-4), R["Y"].shape[1], R["mask"])

    def rows(self, X, y, k):
        mask = torch.arange(C)[None] < k[:, None]
        d = X[:, :, None] - X[:, None]
        Y = F.one_hot(y, C).to(X.dtype) - mask[:, None].to(X.dtype) / k[:, None, None]
        s = X.std(1, unbiased=False)
        few = (d.abs() < 1e-6).to(X.dtype).mean((1, 2))
        facts = torch.stack([s.clamp(max=3), few, (X ** 2).mean(1).clamp(max=9) / 3, (s > 1e-6).to(X.dtype)], -1)
        return {"X": X, "y": y, "Y": Y, "mask": mask, "dist": (d.abs(), d * d), "dot": X[:, :, None] * X[:, None], "live": (s > 1e-6).to(X.dtype), "facts": facts}

    # ---- the learned revision
    def revise(self, f, R, graph=True, deal=None, round_=0, mail=None):
        """One round of revision of every hypothesis by its own failures. ``deal``: function on the derivative signals; ``mail``: function on the whole message (derivatives, summaries of the failures), for interventions"""
        n = R["Y"].shape[1]
        if self.rule == "none":
            return f
        if not (torch.is_grad_enabled() and f["a"].requires_grad):                            # views of parameters claim a gradient even where nothing is recorded
            f = dict(f, **{q: f[q].detach().requires_grad_(True) for q in FORM})
        with torch.enable_grad():
            own = torch.gather(self.left_out(f, R), 3, R["y"][:, None, :, None].expand(-1, self.K, -1, 1))[..., 0]
            g = torch.autograd.grad(own.mean(2).sum(), [f[q] for q in FORM], create_graph=graph)
        if deal is not None:
            g = deal(g)
        if mail is not None and self.rule == "descent":
            g = mail(g, None)[0]
        if self.rule == "descent":
            step = self.rate.exp()[:, min(round_, self.rate.shape[1] - 1)]                   # more rounds than were trained go on with the last step size
            return dict(f, **{q: (f[q] + step[i] * v).clamp(-9, 3) for i, (q, v) in enumerate(zip(FORM, g))})
        fail = torch.stack([own.mean(2), own.std(2), own.min(2)[0]], -1)
        if self.late == "blind" and n > 8:
            g, fail = tuple(torch.zeros_like(t) for t in g), torch.zeros_like(fail)
        if mail is not None:
            g, fail = mail(g, fail)
        ga, gs, gl, gp, gn = g
        t = torch.stack([ga, gs, gl[:, :, None].expand_as(ga)], -1)
        size = t.pow(2).mean((2, 3), keepdim=True).add(1e-12).sqrt()
        live = R["live"][:, None, None, :, None]
        x = torch.cat([torch.stack([f["a"], f["s"], f["l"][:, :, None].expand_as(ga)], -1) / 3 + 1, t / size, size.log().expand_as(t) / 5, R["facts"][:, None, None].expand(-1, self.K, self.M, -1, -1),
                       torch.full_like(ga, math.log(n) / 4)[..., None]], -1)
        e = self.look(x)
        fail = torch.cat([fail, torch.full_like(fail[..., :1], math.log(n) / 4)], -1)
        u = torch.cat([(e * live).sum((2, 3)) / (live.sum((2, 3)) * self.M).clamp(min=1), fail], -1)       # what this hypothesis as a whole has failed at
        c = self.pool(u)[:, :, None, None].expand_as(e)
        h = self.cell(torch.cat([e, c], -1).reshape(-1, 2 * self.H), f["h"].reshape(-1, self.H)).reshape(f["h"].shape)
        o = self.out(h) * live
        lin = o[..., 2].mean(2)
        G = self.global_(torch.cat([(h * live).mean(3), fail[:, :, None].expand(-1, -1, self.M, -1)], -1))
        step = lambda p, q: (p + q).clamp(-9, 3)
        return dict(f, a=step(f["a"], o[..., 0]), s=step(f["s"], o[..., 1]), l=step(f["l"], lin), part=(f["part"] + G[..., 0]).clamp(-6, 3), noise=(f["noise"] + G[..., 1].mean(2)).clamp(-5, 3), h=h)

    # ---- sequential acquisition
    def acquire(self, X, y, k, cuts, Xq, graph=True, beliefs=True, revise=True, deal=None, detail=False):
        """Reveal the rows in chunks ending at ``cuts``. -> [(log probabilities of the questions as a mixture, forecasts of the coming chunk as a mixture before its labels)] per cut, final state"""
        f, out, old = self.start(len(X)), [], 0
        for c in cuts:
            ahead = None
            if old:
                lp = self.forecast(f, R, X[:, old:c])
                ahead = torch.logsumexp(lp + f["logw"][:, :, None, None], 1)
                if beliefs:
                    s = torch.gather(lp, 3, y[:, None, old:c, None].expand(-1, self.K, -1, 1))[..., 0].sum(2)
                    f = dict(f, logw=torch.log_softmax(f["logw"] + self.tau.exp() * s, 1))
            R = self.rows(X[:, :c], y[:, :c], k)
            for t in range(self.first if not old else self.again):
                if revise or not old:
                    f = self.revise(f, R, graph, deal, t)
            lq = self.forecast(f, R, Xq)
            out.append((torch.logsumexp(lq + f["logw"][:, :, None, None], 1), ahead) + ((lq, f["logw"]) if detail else ()))
            old = c
        return out, f


def right(lp, y):
    return torch.gather(lp, 2, y[..., None])[..., 0]


def lesson(m, ep, cuts, weight=(1, 1, 1, 2, 2), graph=True):
    """Loss on independent questions after every chunk (the later ones count more) and of the forecasts made before each chunk"""
    out, _ = m.acquire(ep["X"], ep["y"], ep["k"], cuts, ep["Xq"], graph)
    q = [-right(lp, ep["yq"]).mean() for lp, _ in out]
    a = [-right(p, ep["y"][:, cuts[i - 1]:cuts[i]]).mean() for i, (_, p) in enumerate(out) if i]
    w = weight[:len(q)]
    return sum(x * v for x, v in zip(q, w)) / sum(w) + 0.3 * sum(a) / max(len(a), 1), [float(x.detach()) for x in q]
