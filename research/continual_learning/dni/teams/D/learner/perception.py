"""EGL-P: a perception module discovered as the first library entry (card H-C3), in front of EGL v1.

Tapes arrive as images (n, L, 784); targets are symbols (n, L). No digit labels are ever used.
  1. buffer the first `n_perc` tasks;
  2. initial perception = k-means (V clusters) on features of every buffered image:
       "pix"  PCA-50 of pixels (fitted on the buffered images),
       "rf"   2,048 fixed random ReLU features of pixels (equal-width random-feature control),
       "clip" frozen CLIP ViT-B/32 embeddings (pretrained-encoder control);
  3. (em=True) task-feedback refinement by hard EM: each buffered task is "one unknown radius-1 rule applied to the
     perceived tokens"; alternate (a) rule count tables from perceived windows, (b) ICM over image tokens (3-colouring
     of positions) maximising  sum log p(y_o | window_o) + log q(token | image),  (c) refit the classifier q;
     the final perception module is a neural net (MLP for pixels, logistic for frozen features) trained on the
     inferred tokens;
  4. frame alignment: perceived tokens are in an arbitrary cluster frame, targets in the symbol frame; the relabelling
     sigma (V! candidates) is chosen when a buffered task is first explained as a COMPOSITION of rules learned from
     single-rule buffered tasks (code length, as in EGL v1); then the buffer is flushed into EGL v1 and every later
     tape is perceived and relabelled.
Perception accuracy diagnostics use the generator's private tokens after the run only.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .egl1 import EGL1, apply_fn, code_length, counts, table_fn, win_codes

torch.set_num_threads(1)


def _sqd(Fe, C, n2):
    return np.maximum(n2[:, None] - 2.0 * Fe @ C.T + (C ** 2).sum(1)[None], 0.0)


def _kmeans(Fe, V, rng, iters=50, restarts=5):
    best = None
    n2 = (Fe ** 2).sum(1)
    for _ in range(restarts):
        C = Fe[rng.choice(len(Fe), 1)]
        for _k in range(1, V):                      # k-means++
            d = _sqd(Fe, C, n2).min(1)
            C = np.vstack([C, Fe[rng.choice(len(Fe), 1, p=d / d.sum())]])
        for _ in range(iters):
            d = _sqd(Fe, C, n2)
            a = d.argmin(1)
            C = np.stack([Fe[a == v].mean(0) if (a == v).any() else C[v] for v in range(V)])
        inertia = d.min(1).sum()
        if best is None or inertia < best[0]:
            best = (inertia, C, a, d)
    return best[1], best[2], best[3]


class EGLP:
    def __init__(self, V, L, feat="pix", em=True, n_perc=4, rounds=8, seed=0, clip=None, inner=None,
                 refine_perc=False, buf_cap=512, refine_every=4, eps=0.05, refine_mode="program", em_restarts=3,
                 head="net"):
        self.V, self.L, self.feat_kind, self.em, self.n_perc, self.rounds = V, L, feat, em, n_perc, rounds
        self.refine_perc, self.buf_cap, self.refine_every, self.eps = refine_perc, buf_cap, refine_every, eps
        self.em_restarts = em_restarts
        self.head = head          # "net": neural perception module; "nc": SYMBOLIC nearest class-mean (no gradient)
        self.rbuf = []            # reservoir of (ctx, X_img tape, y tape) for perception refinement (bounded memory)
        self.n_seen, self.n_tasks = 0, 0
        self.refine_mode = refine_mode    # "program": ICM under the context's program; "self": self-training control
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.clip = clip
        self.inner = inner or EGL1(V, L, seed=seed)
        self.buffer = []          # (ctx, X_img, Y)
        self.perc = None          # callable images (m, 784) -> cluster-frame tokens (m,)
        self.sigma = None         # cluster frame -> symbol frame
        self.events = []
        self.G = None

    # ------------------------------------------------------------------ features
    def _features(self, imgs):            # (m, 784) uint8 -> (m, d)
        x = imgs.astype(np.float32) / 255.0
        if self.feat_kind == "pix":
            return (x - self.mu) @ self.P
        if self.feat_kind == "rf":
            if self.G is None:
                g = np.random.default_rng(12345)
                self.G = (g.standard_normal((784, 2048)) * math.sqrt(2.0 / 784)).astype(np.float32)
                self.b = g.uniform(-1, 1, 2048).astype(np.float32)
            return np.maximum(x @ self.G + self.b, 0)
        if self.feat_kind == "clip":
            return self.clip(imgs)
        raise KeyError(self.feat_kind)

    # ------------------------------------------------------------------ perception discovery
    def _discover(self):
        imgs = np.concatenate([X.reshape(-1, 784) for _, X, _ in self.buffer])
        if self.feat_kind == "pix":
            x = imgs.astype(np.float32) / 255.0
            self.mu = x.mean(0)
            U, S, Vt = np.linalg.svd(x - self.mu, full_matrices=False)
            self.P = Vt[:50].T
        Fe = self._features(imgs)
        best = None
        for r in range(self.em_restarts if self.em else 1):
            C, a, d = _kmeans(Fe.astype(np.float64), self.V, self.rng)
            z = a.copy()
            if self.em:
                z = self._hard_em(Fe, d, z, imgs)
            bits = self._buffer_bits(z)      # MDL selection among restarts: how deterministic the rules become
            if best is None or bits < best[0]:
                best = (bits, C, z)
        bits, self.C, z = best
        self.events.append(("perception-discovered", self.feat_kind, self.em, len(imgs), round(bits, 1)))
        self._fit_classifier(imgs, Fe, z)

    def _buffer_bits(self, z):
        """2-fold cross-validated code length of every buffered task's targets from one rule table on the tokens z."""
        tot, off = 0.0, 0
        for _, X, Y in self.buffer:
            n = X.shape[0]
            Zt = z[off:off + n * self.L].reshape(n, self.L)
            off += n * self.L
            folds = (np.arange(n) % 2)[:, None].repeat(self.L, 1)
            tot += self.inner._cv_bits(win_codes(Zt, self.V), Y, folds=folds)
        return tot

    def _hard_em(self, Fe, d, z, imgs=None):
        V, L = self.V, self.L
        sizes = [X.shape[0] for _, X, _ in self.buffer]
        Ys = [Y for _, _, Y in self.buffer]
        tau = np.median(d.min(1)) + 1e-9
        logq = -d / tau
        logq = logq - np.logaddexp.reduce(logq, axis=1, keepdims=True)
        for r in range(self.rounds):
            Zs, off = [], 0
            for n in sizes:
                Zs.append(z[off:off + n * L].reshape(n, L))
                off += n * L
            newZ = []
            for Zt, Yt, n in zip(Zs, Ys, sizes):
                lq = logq[sum(len(q.ravel()) for q in newZ):][: n * L].reshape(n, L, V)
                for sweep in range(3):
                    th = counts(win_codes(Zt, V), Yt, V) + 0.2
                    lth = np.log(th / th.sum(1, keepdims=True))
                    for col in range(3):
                        pos = np.arange(col, L, 3)
                        score = lq.copy()                                             # (n, L, V)
                        for v in range(V):
                            Zv = Zt.copy()
                            Zv[:, pos] = v
                            w = win_codes(Zv, V)
                            ll = lth[w, Yt]                                        # (n, L)
                            tot = ll + np.roll(ll, 1, 1) + np.roll(ll, -1, 1)      # outputs pos-1, pos, pos+1
                            score[:, :, v] += tot
                        Zt[:, pos] = score[:, pos].argmax(-1)
                newZ.append(Zt)
            z = np.concatenate([q.ravel() for q in newZ])
            # classifier prior from the current tokens: the pixel MLP itself for "pix" (the module being learned),
            # logistic regression for frozen features
            if imgs is not None and r >= 1 and (self.feat_kind == "pix" or self.head == "nc"):
                self._fit_classifier(imgs, Fe, z, steps=300)
                logq = self._net_logp(imgs)
            else:
                logq = self._logistic_logq(Fe, z)
        return z

    def _logistic_logq(self, Fe, z, steps=200):
        X = torch.from_numpy(((Fe - Fe.mean(0)) / (Fe.std(0) + 1e-6)).astype(np.float32))
        lin = nn.Linear(X.shape[1], self.V)
        opt = torch.optim.Adam(lin.parameters(), lr=0.05, foreach=False)
        y = torch.from_numpy(z)
        for _ in range(steps):
            loss = F.cross_entropy(lin(X), y) + 1e-3 * lin.weight.pow(2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return F.log_softmax(lin(X), 1).numpy()

    def _fit_classifier(self, imgs, Fe, z, steps=600):
        """the perception MODULE: MLP on pixels (pix with EM) / logistic on frozen features / nearest centroid."""
        if not self.em:
            C = self.C
            self.perc = lambda im: _sqd(self._features(im).astype(np.float64), C,
                                        (self._features(im).astype(np.float64) ** 2).sum(1)).argmin(1)
            return
        if self.head == "nc":                       # symbolic control: class means of the inferred tokens
            Fz = (Fe if Fe is not None else self._features(imgs)).astype(np.float64)
            C = np.stack([Fz[z == v].mean(0) if (z == v).any() else Fz.mean(0) for v in range(self.V)])
            d = _sqd(Fz, C, (Fz ** 2).sum(1))
            tau = float(np.median(d.min(1))) + 1e-9
            self._nc = (C, tau)

            def perc(im):
                f = self._features(im).astype(np.float64)
                return _sqd(f, C, (f ** 2).sum(1)).argmin(1)
            self.perc = perc
            return
        if self.feat_kind == "pix":
            net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, self.V))
            X = torch.from_numpy(imgs.astype(np.float32) / 255.0)
        else:
            mu, sd = Fe.mean(0), Fe.std(0) + 1e-6
            self._mu, self._sd = mu, sd
            net = nn.Linear(Fe.shape[1], self.V)
            X = torch.from_numpy(((Fe - mu) / sd).astype(np.float32))
        y = torch.from_numpy(z)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, foreach=False)
        for s in range(steps):
            ii = torch.from_numpy(self.rng.integers(0, len(X), 256))
            loss = F.cross_entropy(net(X[ii]), y[ii])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        self._net = net
        if self.feat_kind == "pix":
            def perc(im):
                with torch.no_grad():
                    return net(torch.from_numpy(im.astype(np.float32) / 255.0)).argmax(1).numpy()
        else:
            def perc(im):
                with torch.no_grad():
                    f = (self._features(im) - mu) / sd
                    return net(torch.from_numpy(f.astype(np.float32))).argmax(1).numpy()
        self.perc = perc

    def _net_logp(self, flat):
        if self.head == "nc":
            C, tau = self._nc
            f = self._features(flat).astype(np.float64)
            lg = -_sqd(f, C, (f ** 2).sum(1)) / tau
            return lg - np.logaddexp.reduce(lg, axis=1, keepdims=True)
        with torch.no_grad():
            if self.feat_kind == "pix":
                return F.log_softmax(self._net(torch.from_numpy(flat.astype(np.float32) / 255.0)), 1).numpy()
            f = (self._features(flat) - self._mu) / self._sd
            return F.log_softmax(self._net(torch.from_numpy(f.astype(np.float32))), 1).numpy()

    def perceive(self, X):
        n = X.shape[0]
        return self.perc(X.reshape(-1, 784)).reshape(n, self.L).astype(np.int64)

    # ------------------------------------------------------------------ frame alignment
    def _try_align(self):
        """choose sigma (cluster frame -> symbol frame) by how much the buffered tasks are explained as compositions
        of rule tables learned from the OTHER buffered tasks; accept only a clearly identified sigma (its total gain
        exceeds the runner-up's by > 10 % of one task's raw code length). Relative, not an absolute threshold."""
        V = self.V
        Z = [self.perceive(X) for _, X, _ in self.buffer]
        Ys = [Y for _, _, Y in self.buffer]
        raw = [Y.size * math.log2(V) for Y in Ys]
        single = []
        for i, (Zi, Yi) in enumerate(zip(Z, Ys)):
            folds = (np.arange(len(Zi)) % 2)[:, None].repeat(self.L, 1)
            if raw[i] - self.inner._cv_bits(win_codes(Zi, V), Yi, folds=folds) > 0.15 * raw[i]:
                single.append(i)
        if len(single) < 2 or len(self.buffer) <= len(single):
            return False
        scores = []
        for perm in itertools.permutations(range(V)):
            sig = np.array(perm)
            fns = {i: table_fn(counts(win_codes(sig[Z[i]], V), Ys[i], V)) for i in single}
            tot = 0.0
            for i in range(len(Z)):
                if i in single:
                    continue
                Zi = sig[Z[i]]
                bb = raw[i]
                for k in (1, 2):
                    for prog in itertools.product(single, repeat=k):
                        T = Zi
                        for j in prog:
                            T = apply_fn(fns[j], T, V)
                        bb = min(bb, code_length(T, Ys[i], V))
                tot += raw[i] - bb
            scores.append((tot, perm))
        scores.sort(key=lambda t: -t[0])
        (g1, p1), (g2, _) = scores[0], scores[1]
        if g1 - g2 < 0.1 * float(np.mean(raw)):
            return False
        self.sigma = np.array(p1)
        self.events.append(("frame-aligned", [int(v) for v in p1], round(g1, 1), round(g2, 1)))
        return True

    # ------------------------------------------------------------------ protocol
    # ------------------------------------------------------------------ perception refinement from composition
    def _store(self, ctx, X, Y):
        for i in range(len(X)):
            self.n_seen += 1
            if len(self.rbuf) < self.buf_cap:
                self.rbuf.append((ctx, X[i], Y[i]))
            else:
                j = int(self.rng.integers(self.n_seen))
                if j < self.buf_cap:
                    self.rbuf[j] = (ctx, X[i], Y[i])

    def _refine_perception(self):
        """infer each stored image's token under its context's CURRENT program (ICM; likelihood = agreement of the
        program's output with the targets, prior = the current perception net), then retrain the perception net on
        all inferred tokens. Old tasks thus keep teaching the representation through the composed library."""
        V, L = self.V, self.L
        by_ctx = {}
        for c, x, y in self.rbuf:
            by_ctx.setdefault(c, ([], []))
            by_ctx[c][0].append(x)
            by_ctx[c][1].append(y)
        imgs_all, z_all = [], []
        lp_ok, lp_bad = math.log(1 - self.eps), math.log(self.eps / (V - 1))
        for c, (xs, ys) in by_ctx.items():
            prog = self.inner.progs.get(c)
            if not prog:
                continue
            X, Y = np.stack(xs), np.stack(ys)
            flat = X.reshape(-1, 784)
            lq = self._net_logp(flat).reshape(len(X), L, V)
            Z = self.sigma[lq.argmax(-1)]                   # symbol frame
            inv = np.argsort(self.sigma)                    # symbol -> cluster frame (for the prior)
            for sweep in range(2 if self.refine_mode == "program" else 0):
                for pos in range(L):
                    sc = np.empty((len(X), V))
                    for v in range(V):
                        Zv = Z.copy()
                        Zv[:, pos] = v
                        P = self.inner._run(prog, Zv)
                        ll = np.where(P == Y, lp_ok, np.where(P < 0, -math.log(V), lp_bad)).sum(1)
                        sc[:, v] = ll + lq[:, pos, inv[v]]
                    Z[:, pos] = sc.argmax(1)
            imgs_all.append(flat)
            z_all.append(inv[Z].ravel())                    # back to the cluster frame the net predicts
        if not imgs_all:
            return
        imgs = np.concatenate(imgs_all)
        z = np.concatenate(z_all)
        Fe = None if self.feat_kind == "pix" else self._features(imgs)
        self._fit_classifier(imgs, Fe, z, steps=600)
        self.events.append(("perception-refined", len(imgs)))

    def learn(self, ctx, x, y):
        X, Y = np.asarray(x), np.asarray(y, np.int64)
        if self.sigma is not None:
            self.inner.learn(ctx, self.sigma[self.perceive(X)], Y)
            if self.refine_perc and self.em:
                self._store(ctx, X, Y)
                self.n_tasks += 1
                if self.n_tasks % self.refine_every == 0:
                    self._refine_perception()
            return
        self.buffer.append((ctx, X, Y))
        if self.perc is None:
            if len(self.buffer) >= self.n_perc:
                self._discover()
            return
        if self._try_align() or len(self.buffer) >= 14:
            if self.sigma is None:
                self.sigma = np.arange(self.V)
                self.events.append(("frame-fallback-identity",))
            for c, Xb, Yb in self.buffer:
                self.inner.learn(c, self.sigma[self.perceive(Xb)], Yb)
                if self.refine_perc:
                    self._store(c, Xb, Yb)
            self.buffer = []

    def adapt(self, ctx, x, y):
        if self.sigma is None:
            return
        self.inner.adapt(ctx, self.sigma[self.perceive(np.asarray(x))], np.asarray(y, np.int64))

    def predict(self, ctx, x):
        X = np.asarray(x)
        if self.sigma is None:
            return np.zeros(X.shape[:2], np.int64)
        return self.inner.predict(ctx, self.sigma[self.perceive(X)])

    def program(self, ctx):
        return self.inner.program(ctx)

    def stats(self):
        st = dict(self.inner.stats())
        st["perception"] = self.feat_kind + ("+em" if self.em else "")
        st["frame_aligned"] = self.sigma is not None
        return st

    @property
    def F(self):
        return self.inner.F
