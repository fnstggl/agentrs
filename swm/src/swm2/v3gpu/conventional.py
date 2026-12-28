"""What an experienced practitioner would train on the same rows: dense networks, small transformers, forests and boosting. Many independent networks side by side, each on the rows of its own problem.

    Net     M networks of one shape (kind, width, depth, drop) with parameters [M, ...]; ``flops`` of one row forward
    fit     AdamW, warm-up and cosine, gradients clipped per network, held score at a quarter, half, three quarters and the end of the steps
    trees   forests, extremely random trees and boosting on the processor (scikit-learn)"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn

from . import keyed as KE

T, C = 8, 4                                                                                  # positions, numbers at each


class Net:
    def __init__(self, key, k, kind="dense", width=128, depth=2, drop=0.0, heads=4, share=False):
        """``share``: like the graphs' reader it may set aside a trained share of the answers as random"""
        self.kind, self.w, self.depth, self.drop, self.heads, self.M = kind, width, depth, drop, heads, len(key)
        new = lambda name, *s, std=1.0: (KE.normal(key, ("net", name), *s) * std).requires_grad_(True)
        zero = lambda *s, v=0.0: torch.full((self.M, *s), v, device=key.device, requires_grad=True)
        p, w = {}, width
        if kind == "dense":
            for l in range(depth):
                a = T * C if l == 0 else w
                p[f"W{l}"], p[f"b{l}"] = new(f"W{l}", a, w, std=(2 / a) ** 0.5), zero(w)
            self.width_out = w
            self.flops = 2.0 * (T * C * w + (depth - 1) * w * w + w * k)
        else:
            p["in"], p["bi"], p["pos"] = new("in", C, w, std=C ** -0.5), zero(w), new("pos", T + 1, w, std=0.5)
            for l in range(depth):
                for n, a, b in (("q", w, w), ("k", w, w), ("v", w, w), ("o", w, w), ("u", w, 2 * w), ("d", 2 * w, w)):
                    p[f"{n}{l}"] = new(f"{n}{l}", a, b, std=a ** -0.5 * (0.5 if n in "od" else 1.0))
                p[f"bu{l}"], p[f"g{l}"], p[f"h{l}"] = zero(2 * w), zero(w, v=1.0), zero(w, v=1.0)
            p["g"] = zero(w, v=1.0)
            self.width_out = w
            self.flops = 2.0 * ((T + 1) * (C * w + depth * (4 * w * w + 4 * w * w + 2 * (T + 1) * w)) + w * k)
        p["O"], p["bo"] = new("O", w, k, std=0.1 * w ** -0.5), zero(k)
        self.p, self.e = p, torch.full((self.M,), -2.9444, device=key.device, requires_grad=True) if share else None

    def __call__(self, X, train=None):
        """X [M, b, 8, 4] -> logits [M, b, k]. ``train``: a generator for dropout"""
        p, M, b = self.p, self.M, X.shape[1]
        dr = lambda x: x if train is None or not self.drop else x * (torch.rand(x.shape, device=x.device, generator=train) >= self.drop) / (1 - self.drop)
        if self.kind == "dense":
            h = X.flatten(2)
            for l in range(self.depth):
                h = dr(Fn.relu(torch.baddbmm(p[f"b{l}"][:, None], h, p[f"W{l}"])))
        else:
            ln = lambda x, g: Fn.layer_norm(x, (self.w,)) * g[:, None]
            x = torch.cat([torch.baddbmm(p["bi"][:, None], X.flatten(1, 2), p["in"]).view(M, b, T, self.w), torch.zeros(M, b, 1, self.w, device=X.device)], 2) + p["pos"][:, None]
            x = x.flatten(1, 2)                                                              # [M, b * 9, w]
            cut = lambda z: z.view(M * b, T + 1, self.heads, -1).transpose(1, 2)
            for l in range(self.depth):
                z = ln(x, p[f"g{l}"])
                a = Fn.scaled_dot_product_attention(cut(z @ p[f"q{l}"]), cut(z @ p[f"k{l}"]), cut(z @ p[f"v{l}"]))
                x = x + dr(a.transpose(1, 2).reshape(M, b * (T + 1), self.w) @ p[f"o{l}"])
                x = x + dr(Fn.gelu(torch.baddbmm(p[f"bu{l}"][:, None], ln(x, p[f"h{l}"]), p[f"u{l}"])) @ p[f"d{l}"])
            h = ln(x, p["g"]).view(M, b, T + 1, self.w)[:, :, -1]
        return torch.baddbmm(p["bo"][:, None], h, p["O"])


def said(net, z, classes):
    """logits [M, b, k], classes [M, k] -> log probabilities"""
    l = torch.log_softmax(z.float().masked_fill(~classes[:, None], -1e9), 2)
    if net.e is None:
        return l
    e = torch.sigmoid(net.e)[:, None, None]
    return torch.where(classes[:, None], torch.log((1 - e) * l.exp() + e / classes.sum(1)[:, None, None]), l)


def logp(net, X, classes, prob, rows=512):
    with torch.no_grad():
        z = torch.cat([net(x[prob]) for x in X.split(rows, 1)], 1)
        return said(net, z, classes[prob])


def fit(net, X, y, on, classes, prob, steps, batch=128, lr=1e-3, wd=0.0, seed=0, held=None, marks=(0.25, 0.5, 0.75, 1.0)):
    """X [P, n, 8, 4], y, ``on`` [P, n] rows that train; ``prob`` [M]. ``held`` (X, y): -> scores [M, len(marks)], operations of each network in millions. Every network draws its own batches, without replacement within a pass"""
    ps, dev, M = list(net.p.values()), X.device, net.M
    groups = [dict(params=ps, weight_decay=wd, by=1.0)] + ([dict(params=[net.e], weight_decay=0.0, by=max(1.0, 0.03 / lr))] if net.e is not None else [])
    o, g = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.99), foreach=True), torch.Generator(dev).manual_seed(seed)
    n, out = int(on.sum(1).min()), []
    rows = (~on).float().argsort(dim=1, stable=True)[:, :n][prob]
    per, stop = max(1, n // batch), {max(1, round(steps * m)) for m in marks}
    for s in range(steps):
        if s % per == 0:
            mix = rows.gather(1, torch.rand(M, n, device=dev, generator=g).argsort(1))
        i = mix[:, (s % per) * batch:(s % per + 1) * batch]
        for q in o.param_groups:
            q["lr"] = q["by"] * lr * min(1.0, (s + 1) / (0.05 * steps + 1)) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        with torch.autocast("cuda", torch.bfloat16, enabled=net.kind != "dense"):
            z = net(X[prob[:, None], i], train=g)
        l = -said(net, z, classes[prob]).gather(2, y[prob[:, None], i][..., None])[..., 0].mean(1).sum()
        o.zero_grad(set_to_none=True)
        l.backward()
        with torch.no_grad():
            c = (1.0 / sum(p.grad.flatten(1).square().sum(1) for p in ps).sqrt().clamp(min=1e-9)).clamp(max=1.0)
            for p in ps:
                p.grad.mul_(c.view(-1, *(1,) * (p.dim() - 1)))
        o.step()
        if held is not None and s + 1 in stop:
            out.append(logp(net, held[0], classes, prob).gather(2, held[1][prob][..., None])[..., 0].mean(1))
    return torch.stack(out, 1) if held is not None else None, net.flops * (3 * steps * batch + (len(stop) * held[0].shape[1] if held is not None else 0)) / 1e6


def trees(kind, X, y, k, Z, seed=0, even_mass=0.02, **kw):
    """One problem on the processor: log probabilities [len(Z), 4] with a little even mass, so that no answer is impossible"""
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    m = dict(forest=lambda: RandomForestClassifier(**{**dict(n_estimators=300, min_samples_leaf=2), **kw}, random_state=seed), extra=lambda: ExtraTreesClassifier(**{**dict(n_estimators=300, min_samples_leaf=2), **kw}, random_state=seed),
             boost=lambda: HistGradientBoostingClassifier(**{**dict(max_iter=120, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0), **kw}, random_state=seed))[kind]()
    m.fit(X, y)
    p = np.zeros((len(Z), 4))
    p[:, m.classes_] = m.predict_proba(Z)
    even = (np.arange(4) < k) / k
    return np.log((1 - even_mass) * p + even_mass * even + 1e-12)
