"""Engine C: real, small training runs on the CPU. Trusted.

A world is (data set, model, seed, pathology, base settings). A checkpoint holds weights, optimizer state and the position of the data
stream. An experiment forks a checkpoint, applies a schedule of settings for T blocks of ``K`` optimizer steps and returns
diagnostics only. ``B`` forks run side by side as one batched model; each has its own weights, optimizer state and settings.
Two forks with the same stream seed see identical mini-batches.

Diagnostics (nodes): 0 log train loss, 1 log held-out loss, 2 log gradient norm, 3 log(update norm / weight norm),
4 activation statistic (share of saturated or dead units, as a logit), 5 log weight norm.
"""
from __future__ import annotations

import functools
import os

import numpy as np

K = 5
NODES = 6
BMAX = 96
CTRL = ("lr", "momentum", "clip", "batch", "rule")
SOURCES = {"dev": ("digits", "cancer", "wine", "blobs"), "confirm": ("fair", "anes96", "randhie", "text")}
SYNTHETIC = {"blobs"}


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


@functools.lru_cache(maxsize=None)
def data(name: str):
    """Standardised (X, y, classes). dev: scikit-learn's UCI sets and one synthetic set (labelled). confirm: statsmodels surveys and text."""
    r = np.random.default_rng(12345)
    if name in ("digits", "cancer", "wine"):
        import sklearn.datasets as D
        d = {"digits": D.load_digits, "cancer": D.load_breast_cancer, "wine": D.load_wine}[name]()
        X, y = d.data.astype(float), d.target.astype(int)
    elif name == "blobs":
        k, dim = 5, 16
        mu = r.normal(0, 1.2, (k, dim))
        y = r.integers(0, k, 1200)
        X = mu[y] + r.normal(0, 1.0, (1200, dim))
    elif name == "text":
        ids = text_ids()
        L = 16
        n = 6000
        st = r.integers(0, len(ids) - L - 1, n)
        X = np.stack([ids[s:s + L] for s in st])
        y = np.array([ids[s + L] for s in st])
        return X.astype(np.int64), y.astype(np.int64), int(ids.max()) + 1
    else:
        import statsmodels.api as sm
        df = {"fair": sm.datasets.fair, "anes96": sm.datasets.anes96, "randhie": sm.datasets.randhie}[name].load_pandas().data
        if name == "fair":
            y = (df["affairs"].values > 0).astype(int)
            X = df.drop(columns=["affairs"]).values.astype(float)
        elif name == "anes96":
            y = df["PID"].values.astype(int)
            X = df.drop(columns=["PID"]).values.astype(float)
        else:
            df = df.iloc[r.choice(len(df), 4000, replace=False)]
            y = np.clip(df["mdvis"].values.astype(int), 0, 3)
            X = df.drop(columns=["mdvis"]).values.astype(float)
    p = r.permutation(len(X))
    X, y = X[p][:4000], y[p][:4000]
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X, y, int(y.max()) + 1


def text_ids():
    d = "/usr/share/common-licenses"
    s = "".join(open(os.path.join(d, f), errors="ignore").read() for f in ("Apache-2.0", "GPL-3", "GFDL-1.3", "Artistic") if os.path.exists(os.path.join(d, f)))
    s = " ".join(s.lower().split())
    vocab = {c: i for i, c in enumerate(sorted(set(s), key=lambda c: -s.count(c))[:39])}
    return np.array([vocab.get(c, 39) for c in s])


class Trainer:
    """One world's model family with B parallel forks."""

    def __init__(self, w: dict):
        self.w = w
        self.t = _torch()
        t = self.t
        X, y, k = data(w["data"])
        r = np.random.default_rng(w["seed"])
        n = len(X)
        pr = r.permutation(n)
        nv = min(400, n // 4)
        self.is_text = w["data"] == "text"
        X = X.copy()
        if not self.is_text:
            X = X * np.exp(w["illcond"] * r.normal(0, 1, X.shape[1]))[None]          # manufactured bad conditioning
        y = y.copy()
        flip = r.random(n) < w["label_noise"]                                         # manufactured label noise, training part only
        flip[pr[:nv]] = False
        y[flip] = r.integers(0, k, int(flip.sum()))
        self.k = k
        ty = t.long if self.is_text else t.float32
        self.Xv, self.yv = t.tensor(X[pr[:nv]], dtype=ty), t.tensor(y[pr[:nv]])
        self.Xt, self.yt = t.tensor(X[pr[nv:]], dtype=ty), t.tensor(y[pr[nv:]])
        self.probe = t.tensor(r.choice(len(self.yt), min(384, len(self.yt)), replace=False))
        self.dim = X.shape[1]
        self.shapes = self._shapes()

    def _shapes(self):
        d, k, h = self.dim, self.k, self.w["width"]
        a = self.w["arch"]
        if a == "linear":
            return [(d, k), (1, k)]
        if a == "mlp":
            return [(d, h), (1, h), (h, k), (1, k)]
        if a == "mlp2":
            return [(d, h), (1, h), (h, h), (1, h), (h, k), (1, k)]
        if a == "resnorm":                                                            # residual blocks with layer normalisation
            return [(d, h), (1, h), (h, h), (h, h), (h, h), (h, h), (h, k), (1, k)]
        if a == "attention":                                                          # one self-attention layer over 16 characters
            return [(self.k, h), (16, h), (h, h), (h, h), (h, h), (h, 2 * h), (2 * h, h), (h, k), (1, k)]
        raise ValueError(a)

    def init(self):
        t = self.t
        g = t.Generator().manual_seed(int(self.w["seed"] % (2 ** 31)))
        P = []
        for s in self.shapes:
            sd = 0.0 if s[0] == 1 else self.w["init"] / np.sqrt(s[0])
            P.append(t.randn(s, generator=g) * sd)
        return P

    def forward(self, P, X):
        """P: list of [B, ...]; X: [n, d] or [B, n, d]. Returns logits [B, n, k] and hidden activations."""
        t = self.t
        a = self.w["arch"]
        act = t.tanh if self.w["act"] == "tanh" else t.relu
        if X.dim() == 2:
            X = X.unsqueeze(0)
        if a == "linear":
            z = X @ P[0] + P[1]
            return z, z
        if a in ("mlp", "mlp2"):
            h = act(X @ P[0] + P[1])
            if a == "mlp2":
                h = act(h @ P[2] + P[3])
                return h @ P[4] + P[5], h
            return h @ P[2] + P[3], h
        ln = lambda z: (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-3)
        if a == "resnorm":
            h = X @ P[0] + P[1]
            for i in (2, 4):
                h = h + act(ln(h) @ P[i]) @ P[i + 1]
            return ln(h) @ P[6] + P[7], h
        E = P[0]                                                                       # attention over characters
        B = E.shape[0]
        ids = X.expand(B, -1, -1)
        n, L = ids.shape[1:]
        e = t.gather(E, 1, ids.reshape(B, -1, 1).expand(-1, -1, E.shape[2])).reshape(B, n, L, -1) + P[1].unsqueeze(1)
        z = ln(e)
        q = (z[:, :, -1:, :] @ P[2].unsqueeze(1))
        kk, v = z @ P[3].unsqueeze(1), z @ P[4].unsqueeze(1)
        w = t.softmax((q @ kk.transpose(-1, -2)) / np.sqrt(E.shape[2]), -1)
        h = (e[:, :, -1:, :] + w @ v).squeeze(2)
        h = h + act(ln(h) @ P[5]) @ P[6]
        return ln(h) @ P[7] + P[8], h

    def losses(self, P, X, y, weight=None):
        t = self.t
        z, h = self.forward(P, X)
        lp = t.log_softmax(z, -1)
        y = y.expand(z.shape[0], -1) if y.dim() == 1 else y
        nll = -t.gather(lp, 2, y.unsqueeze(-1)).squeeze(-1)
        nll = nll.mean(1) if weight is None else (nll * weight).sum(1)
        return nll, h

    def fresh_state(self, P, B):
        t = self.t
        return {"P": [p.unsqueeze(0).expand(B, *p.shape).clone() for p in P], "m": [t.zeros(B, *p.shape) for p in P],
                "v": [t.zeros(B, *p.shape) for p in P], "step": 0}

    def fork(self, ck, B):
        return {"P": [p[:1].expand(B, *p.shape[1:]).clone() for p in ck["P"]], "m": [p[:1].expand(B, *p.shape[1:]).clone() for p in ck["m"]],
                "v": [p[:1].expand(B, *p.shape[1:]).clone() for p in ck["v"]], "step": ck["step"]}

    def batches(self, stream: int, step: int):
        r = np.random.default_rng([stream & 0x7FFFFFFF, step])
        return r.integers(0, len(self.yt), BMAX)

    def run(self, st, ctrl, streams, update=None, diag=True):
        """ctrl [B,T,5] real settings (lr, momentum, clip, batch, rule). ``update``: optional update expression (optprog)."""
        t = self.t
        B, T = ctrl.shape[:2]
        same = len(set(streams)) == 1
        out = [self.diagnose(st, None)] if diag else []
        c = t.tensor(ctrl, dtype=t.float32)
        for b in range(T):
            lr, mom, clip, bs, rule = (c[:, b, i] for i in range(5))
            wt = (t.arange(BMAX)[None] < bs[:, None]).float() / bs[:, None]
            W0 = [p.clone() for p in st["P"]] if diag else None
            for s in range(K):
                step = st["step"]
                if same:
                    ix = t.tensor(self.batches(streams[0], step))
                    X, y = self.Xt[ix], self.yt[ix]
                else:
                    ix = t.tensor(np.stack([self.batches(q, step) for q in streams]))
                    X, y = self.Xt[ix], self.yt[ix]
                P = [p.requires_grad_(True) for p in st["P"]]
                l, _ = self.losses(P, X, y, wt)
                gr = t.autograd.grad(l.sum(), P)
                with t.no_grad():
                    P = [p.detach() for p in P]
                    gr = [t.nan_to_num(g, 0.0, 1e4, -1e4) for g in gr]
                    gn = t.sqrt(sum((g ** 2).flatten(1).sum(1) for g in gr) + 1e-12)
                    sc = t.clamp(clip / gn, max=1.0)
                    if update is not None:
                        st["P"] = update(P, gr, st, lr)
                    else:
                        nP = []
                        for i, (p, g) in enumerate(zip(P, gr)):
                            v = lambda q: q.view(-1, *([1] * (p.dim() - 1)))
                            g = g * v(sc)
                            g = t.where(v(rule) > 0.5, g / (g.flatten(1).norm(dim=1).view(-1, *([1] * (p.dim() - 1))) + 1e-8) * p[0].numel() ** 0.5 * 0.05, g)
                            st["m"][i] = v(mom) * st["m"][i] + g
                            nP.append(t.clamp(p - v(lr) * st["m"][i], -1e3, 1e3))
                        st["P"] = nP
                st["step"] = step + 1
            if diag:
                out.append(self.diagnose(st, W0))
        return (np.stack(out, 1) if diag else None), st

    def diagnose(self, st, W0):
        t = self.t
        P = [p.detach().requires_grad_(True) for p in st["P"]]
        l, h = self.losses(P, self.Xt[self.probe], self.yt[self.probe])
        gr = t.autograd.grad(l.sum(), P)
        with t.no_grad():
            lv, _ = self.losses([p.detach() for p in P], self.Xv, self.yv)
            gn = t.sqrt(sum((g ** 2).flatten(1).sum(1) for g in gr) + 1e-12)
            wn = t.sqrt(sum((p ** 2).flatten(1).sum(1) for p in P) + 1e-12)
            un = t.sqrt(sum(((p - q) ** 2).flatten(1).sum(1) for p, q in zip(P, W0)) + 1e-12) if W0 is not None else wn * 0.01
            sat = ((h.abs() > 0.95) if self.w["act"] == "tanh" else (h <= 1e-6)).float().flatten(1).mean(1).clamp(0.01, 0.99)
            o = t.stack([t.log(l + 1e-4), t.log(lv + 1e-4), t.log(gn + 1e-4), t.log(un / wn + 1e-5), t.log(sat / (1 - sat)), t.log(wn)], 1)
        return np.clip(np.nan_to_num(o.detach().numpy().astype(float), nan=6.0, posinf=6.0, neginf=-9.0), -9.0, 6.0)


def draw(split: str, rng: np.random.Generator) -> dict:
    """Task distribution. dev: linear and MLP models on UCI sets. confirm: other data source and other architectures."""
    if split == "dev":
        d = str(rng.choice(SOURCES["dev"]))
        arch = str(rng.choice(["linear", "mlp", "mlp2"], p=[0.3, 0.4, 0.3]))
    else:
        d = str(rng.choice(SOURCES["confirm"], p=[0.25, 0.25, 0.2, 0.3]))
        arch = "attention" if d == "text" else "resnorm"
    return {"data": d, "arch": arch, "width": int(rng.choice([12, 24, 32])), "act": str(rng.choice(["tanh", "relu"])),
            "init": float(rng.choice([0.5, 1.0, 2.0])), "label_noise": float(rng.choice([0.0, 0.0, 0.2])),
            "illcond": 0.0 if d == "text" else float(rng.choice([0.0, 0.0, 0.7])), "seed": int(rng.integers(1, 2 ** 31)),
            "lr": float(np.exp(rng.uniform(np.log(0.02), np.log(0.3)))), "momentum": float(rng.choice([0.0, 0.9])),
            "batch": int(rng.choice([16, 32])), "stage": int(rng.choice([0, 6, 16]))}


def settings(w: dict, u: np.ndarray) -> np.ndarray:
    """Dimensionless controls [B,T,5] in [-1,1] (0 = the run's own settings) -> real settings."""
    lr = w["lr"] * np.exp(u[..., 0] * np.log(16.0))
    lm = -np.log(1 - w["momentum"]) + u[..., 1] * 2.3
    mom = 1 - np.exp(-np.clip(lm, 0, 3.9))
    clip = np.where(u[..., 2] > 0.05, np.exp(np.log(10.0) * (1 - 2 * u[..., 2])), 1e6)
    batch = np.clip(np.round(w["batch"] * np.exp(u[..., 3] * np.log(4.0))), 4, BMAX)
    return np.stack([lr, mom, clip, batch, u[..., 4]], -1)
