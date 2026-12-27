"""The generated update: a stateful function (parameter, gradient, state, position in the network, time) -> change, given by 12 numbers per task.

The numbers do not choose among finished optimizers. They set exponents, time constants and mixing weights of one expression that contains plain
descent, momentum, Adam, sign-like, layer-normalised and many unnamed updates as single points, and it is differentiable in all of them, so a
generator can be trained through a whole training run (``unroll.py``).
"""
from __future__ import annotations

import hashlib
import math

import torch

NAMES = ("lr", "beta1", "beta2", "power", "scope", "nesterov", "relative", "tilt", "bias", "decay", "warmup", "cool")
D = len(NAMES)


class _Hold(torch.autograd.Function):
    """clamp whose gradient still passes when a step along it would bring the number back inside; a number at or beyond its limit is not dead."""

    @staticmethod
    def forward(ctx, x, lo, hi):
        ctx.save_for_backward(x)
        ctx.lim = (lo, hi)
        return x.clamp(lo, hi)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g * (((x >= ctx.lim[0]) | (g < 0)) & ((x <= ctx.lim[1]) | (g > 0))).to(g.dtype), None, None


def hold(x, lo=0.0, hi=1.0):
    return _Hold.apply(x, lo, hi)


def decode(z, depth, weight, T):
    """Raw numbers in [-1, 1] -> coefficients. Everything is smooth, so gradients reach ``z``. z: [B, D]."""
    z = hold(z, -1.25, 1.25)
    u = (z + 1) / 2
    p = 0.5 * hold(u[:, 3])
    dep = torch.tensor(depth, dtype=z.dtype)
    isw = torch.tensor([1.0 if w else 0.0 for w in weight], dtype=z.dtype)
    lr = -6.0 + 2.6 * z[:, 0] + (0.5 - p) * 2 * 3.8                                            # natural log; per unit of gradient at p=0, per unit of normalised gradient at p=1/2
    lrs = lr[:, None] + 1.5 * z[:, 7:8] * (2 * dep[None] - 1) + 1.0 * z[:, 8:9] * (1 - isw[None])
    return {"lr": lrs, "b1": 1 - torch.exp(-4.0 * hold(u[:, 1], 0.0, 2.0)), "b2": 1 - torch.exp(-2.0 - 5.0 * u[:, 2]), "p": p, "s": hold(u[:, 4]), "nu": 0.5 * hold(u[:, 5]), "q": hold(u[:, 6]),
            "wd": torch.exp(-9.0 + 7.0 * u[:, 9]), "w": 1 + 0.25 * T * hold(u[:, 10]), "c": 2.0 * hold(u[:, 11]), "isw": isw, "T": T}


def apply(c, P, G, m, v, step):
    """One update for all tensors. Out of place. step: [B]."""
    t = step.to(P[0].dtype)
    ex = lambda a, p: a.view(-1, *([1] * (p.dim() - 1)))
    cool = (1 - t / c["T"]).clamp(min=1e-3) ** c["c"]
    sched = torch.minimum((t + 1) / c["w"], torch.ones_like(t)) * cool
    k1, k2 = 1 - c["b1"] ** (t + 1), 1 - c["b2"] ** (t + 1)
    nP, nm, nv = [], [], []
    for i, (p, g, a, b) in enumerate(zip(P, G, m, v)):
        b1, b2 = ex(c["b1"], p), ex(c["b2"], p)
        a = b1 * a + (1 - b1) * g
        b = b2 * b + (1 - b2) * g * g
        d = tuple(range(1, p.dim()))
        vh = b / ex(k2, p) + 1e-12
        va = vh.mean(d, keepdim=True)
        den = torch.exp(ex(c["p"], p) * (ex(c["s"], p) * torch.log(vh) + (1 - ex(c["s"], p)) * torch.log(va)))
        nu = ex(c["nu"], p)
        u = ((1 - nu) * a / ex(k1, p) + nu * g) / (den + 1e-8)
        size = torch.exp(ex(c["q"], p) * 0.5 * torch.log((p * p).mean(d, keepdim=True) * 10 + 1e-3)) if c["isw"][i] > 0 else 1.0
        nP.append(p - ex(torch.exp(c["lr"][:, i]) * sched, p) * (size * u + ex(c["wd"], p) * c["isw"][i] * p))
        nm.append(a)
        nv.append(b)
    return nP, nm, nv


def inverse(lr=None, beta1=0.9, beta2=0.999, power=0.5, scope=1.0, nesterov=0.0, relative=0.0, tilt=0.0, bias=0.0, wd=0.0, warmup=0.0, cool=0.0):
    """Coordinates of a familiar optimizer, for baselines. ``lr`` in ordinary units."""
    b1, b2 = min(beta1, 0.98), min(beta2, 0.999)
    x = [(math.log(lr) + 6.0 - (0.5 - power) * 7.6) / 2.6, -math.log(1 - b1) / 4 * 2 - 1, (-math.log(1 - b2) - 2) / 5 * 2 - 1, power * 4 - 1, scope * 2 - 1, nesterov * 4 - 1, relative * 2 - 1, tilt, bias,
         (max(math.log(wd + 1e-12), -9.0) + 9) / 7 * 2 - 1, warmup / 0.25 * 2 - 1, cool - 1]
    return torch.tensor(x, dtype=torch.float32)


def digest(z):
    return hashlib.sha1((torch.round(z.detach() * 1e5) / 1e5 + 0.0).numpy().tobytes()).hexdigest()[:10]
