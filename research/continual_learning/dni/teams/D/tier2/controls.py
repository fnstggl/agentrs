"""T2-TAPE controls: memorisers (kNN, exact random-feature ridge), monolithic networks (fresh / joint / replay conv,
joint MLP) and the ORACLE-LAYOUT modular network (program given; labelled oracle).

All controls follow the harness learner protocol (learn / predict / adapt / stats). Every hyper-parameter a control
selects is selected on an internal hold-out of ITS OWN training data (never on val / test); fixed choices (window
radius r) are separate arms so the best fixed arm can be read off as an optimistic control.

Run (from the research root, one CPU, one thread):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. \
  taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.tier2.controls --seeds 0 1 2 --arms knn_r2,rf_r2
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import t2tape as T2
from .harness import run

torch.set_num_threads(1)


# ----------------------------------------------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------------------------------------------
def token_features(x: np.ndarray, V: int) -> np.ndarray:
    """public input -> (n, L, F) float32: one-hot for token tapes, pixels/255 for image tapes."""
    if x.ndim == 2:
        return np.eye(V, dtype=np.float32)[x]
    return x.astype(np.float32) / 255.0


def windows(feat: np.ndarray, r: int) -> np.ndarray:
    """(n, L, F) -> (n*L, (2r+1)F) cyclic windows centred on each position."""
    parts = [np.roll(feat, -o, axis=1) for o in range(-r, r + 1)]
    w = np.concatenate(parts, axis=2)
    return w.reshape(-1, w.shape[2])


def _split(n, rng, frac=0.25):
    idx = rng.permutation(n)
    k = max(1, int(round(frac * n)))
    return idx[k:], idx[:k]


# ----------------------------------------------------------------------------------------------------------------------
# memorisers
# ----------------------------------------------------------------------------------------------------------------------
class KNNWindow:
    """Per-context kNN over cyclic windows of radius r (shared across positions: the strongest local memoriser).
    k in {1, 3, 9} chosen on an internal 25 % hold-out of the context's own data (by sequence)."""
    name = "knn"

    def __init__(self, V, r=2, ks=(1, 3, 9), seed=0, feat=None):
        self.V, self.r, self.ks, self.rng = V, r, ks, np.random.default_rng(seed)
        self.feat = feat or (lambda x: token_features(x, V))
        self.mem = {}          # ctx -> (x list, y list)
        self.k = {}

    def _knn(self, Wtr, ytr, Wte, k):
        out = np.empty(len(Wte), np.int64)
        sq = (Wtr ** 2).sum(1)
        for s in range(0, len(Wte), 2048):
            d = sq[None, :] - 2.0 * Wte[s:s + 2048] @ Wtr.T
            kk = min(k, len(Wtr))
            nn_ = np.argpartition(d, kk - 1, axis=1)[:, :kk]
            votes = np.zeros((len(nn_), self.V))
            np.add.at(votes, (np.repeat(np.arange(len(nn_)), kk), ytr[nn_].ravel()), 1.0)
            votes += 1e-3 * np.eye(self.V)[ytr[nn_[:, 0]]]      # tie-break by the nearest neighbour
            out[s:s + 2048] = votes.argmax(1)
        return out

    def learn(self, ctx, x, y):
        xs, ys = self.mem.setdefault(ctx, ([], []))
        xs.append(x)
        ys.append(y)
        X, Y = np.concatenate(xs), np.concatenate(ys)
        if len(X) >= 4:
            tr, va = _split(len(X), self.rng)
            Wtr, Wva = windows(self.feat(X[tr]), self.r), windows(self.feat(X[va]), self.r)
            accs = [(self._knn(Wtr, Y[tr].ravel(), Wva, k) == Y[va].ravel()).mean() for k in self.ks]
            self.k[ctx] = self.ks[int(np.argmax(accs))]
        else:
            self.k[ctx] = 1

    adapt = learn

    def predict(self, ctx, x):
        X, Y = np.concatenate(self.mem[ctx][0]), np.concatenate(self.mem[ctx][1])
        p = self._knn(windows(self.feat(X), self.r), Y.ravel(), windows(self.feat(x), self.r), self.k[ctx])
        return p.reshape(x.shape[0], x.shape[1])

    def stats(self):
        n = sum(sum(len(a) for a in v[0]) for v in self.mem.values())
        return {"stored_sequences": n, "total_params": 0}


class RFRidgeWindow:
    """Per-context EXACT ridge regression on D fixed random ReLU features of radius-r windows, one-hot targets
    (shared across positions). r = None: global features of the whole tape, predicting all L positions jointly.
    lambda in {1e-2, 1e-1, 1, 10} chosen on an internal 25 % hold-out of the context's own data."""
    name = "rf"

    def __init__(self, V, r=2, D=2048, lams=(1e-2, 1e-1, 1.0, 10.0), seed=0, feat=None):
        self.V, self.r, self.D, self.lams = V, r, D, lams
        self.feat = feat or (lambda x: token_features(x, V))
        self.rng = np.random.default_rng(seed)
        self.G = None
        self.mem, self.W = {}, {}

    def _phi(self, x):
        f = self.feat(x)
        if self.r is None:
            Z = f.reshape(len(f), -1)
        else:
            Z = windows(f, self.r)
        if self.D == 0:                       # linear exact head on the (frozen) features, with a bias column
            return np.concatenate([Z, np.ones((len(Z), 1), Z.dtype)], 1).astype(np.float64)
        if self.G is None:
            g = np.random.default_rng(12345)
            self.G = (g.standard_normal((Z.shape[1], self.D)) / np.sqrt(Z.shape[1] / 2.0)).astype(np.float64)
            self.b = g.uniform(-1, 1, self.D)
        return np.maximum(Z @ self.G + self.b, 0.0)

    def _targets(self, y):
        Yo = np.eye(self.V)[y]                       # (n, L, V)
        return Yo.reshape(len(y), -1) if self.r is None else Yo.reshape(-1, self.V)

    @staticmethod
    def _fit(P, Y, lam):
        n, D = P.shape
        if n < D:     # dual (exact, kernel form)
            a = np.linalg.solve(P @ P.T + lam * np.eye(n), Y)
            return P.T @ a
        return np.linalg.solve(P.T @ P + lam * np.eye(D), P.T @ Y)

    def _decode(self, S, n):
        if self.r is None:
            return S.reshape(n, -1, self.V).argmax(-1)
        return S.argmax(1).reshape(n, -1)

    def learn(self, ctx, x, y):
        xs, ys = self.mem.setdefault(ctx, ([], []))
        xs.append(x)
        ys.append(y)
        X, Y = np.concatenate(xs), np.concatenate(ys)
        lam = self.lams[1]
        if len(X) >= 4:
            tr, va = _split(len(X), self.rng)
            Ptr, Pva = self._phi(X[tr]), self._phi(X[va])
            accs = []
            for l in self.lams:
                Wl = self._fit(Ptr, self._targets(Y[tr]), l)
                accs.append((self._decode(Pva @ Wl, len(va)) == Y[va]).mean())
            lam = self.lams[int(np.argmax(accs))]
        self.W[ctx] = self._fit(self._phi(X), self._targets(Y), lam)

    adapt = learn

    def predict(self, ctx, x):
        return self._decode(self._phi(x) @ self.W[ctx], len(x))

    def stats(self):
        return {"total_params": int(sum(w.size for w in self.W.values())), "rf_features": self.D}


# ----------------------------------------------------------------------------------------------------------------------
# monolithic networks
# ----------------------------------------------------------------------------------------------------------------------
class TokenEncoder(nn.Module):
    def __init__(self, F_in, width):
        super().__init__()
        self.lin = nn.Linear(F_in, width) if F_in <= 32 else nn.Sequential(nn.Linear(F_in, 128), nn.ReLU(),
                                                                           nn.Linear(128, width))

    def forward(self, f):                      # (n, L, F) -> (n, width, L)
        return self.lin(f).transpose(1, 2)


class ConvFiLM(nn.Module):
    """Translation-equivariant monolithic net: token encoder, `depth` circular conv layers (kernel 3), per-context
    FiLM from a learned context embedding, per-position softmax over V. Receptive field radius = depth."""

    def __init__(self, F_in, V, width=64, depth=4, emb=16):
        super().__init__()
        self.enc = TokenEncoder(F_in, width)
        self.convs = nn.ModuleList([nn.Conv1d(width, width, 3, padding=1, padding_mode="circular")
                                    for _ in range(depth)])
        self.film = nn.Linear(emb, 2 * width * depth)
        self.inp = nn.Linear(emb, width)       # context also enters additively at the input
        self.out = nn.Conv1d(width, V, 1)
        self.emb_dim, self.width, self.depth = emb, width, depth

    def forward(self, f, e):                   # f (n, L, F); e (n, emb) -> logits (n, V, L)
        h = self.enc(f) + self.inp(e).unsqueeze(2)
        gb = self.film(e).view(len(e), self.depth, 2, self.width, 1)
        for i, c in enumerate(self.convs):
            h = F.relu(c(h)) * (1 + gb[:, i, 0]) + gb[:, i, 1]
        return self.out(h)


class MLPCtx(nn.Module):
    """Plain monolithic MLP on the flattened tape, context embedding concatenated to the input."""

    def __init__(self, F_in, V, L, hidden=256, emb=16):
        super().__init__()
        self.enc = nn.Linear(F_in, 16)
        self.net = nn.Sequential(nn.Linear(16 * L + emb, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, L * V))
        self.V, self.L, self.emb_dim = V, L, emb

    def forward(self, f, e):
        h = self.enc(f).reshape(len(f), -1)
        return self.net(torch.cat([h, e], 1)).view(len(f), self.L, self.V).transpose(1, 2)


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


class MonoLearner:
    """Monolithic network under four regimes.
       mode="fresh":  a new network per context, trained only on that context's data (plasticity reference);
       mode="joint":  one network, retrained from scratch on ALL data seen so far whenever predict() is called after
                      new data (i.i.d. multi-task upper reference; run with eval_every = stream length);
       mode="replay": one network trained sequentially; each step mixes the current task with a reservoir buffer of
                      `buffer` sequences (continual baseline, equal-memory comparator);
       mode="ft":     sequential fine-tuning without replay.
    Held-out adaptation (adapt): `adapt_mode` "emb" fits only a new context embedding (network frozen; CAVIA-style
    latent-task inference), "all" fine-tunes everything plus a new embedding."""

    def __init__(self, V, L, F_in, arch="conv", mode="replay", width=64, depth=4, steps=400, joint_steps=12000,
                 batch=32, lr=1e-3, buffer=512, adapt_mode="emb", adapt_steps=300, emb_init=1.0, seed=0):
        self.V, self.L, self.F_in, self.arch, self.mode = V, L, F_in, arch, mode
        self.kw = dict(width=width, depth=depth)
        self.steps, self.joint_steps, self.batch, self.lr = steps, joint_steps, batch, lr
        self.buffer_cap, self.adapt_mode, self.adapt_steps = buffer, adapt_mode, adapt_steps
        self.seed, self.emb_init = seed, emb_init
        self.g = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.nets, self.embs = {}, {}
        self.net = None
        self.data = {}           # joint: all data; others: current only
        self.buf = []            # reservoir of (ctx, x_row, y_row)
        self.seen = 0
        self.dirty = False

    def _new_net(self):
        torch.manual_seed(int(self.rng.integers(1 << 30)))
        if self.arch == "conv":
            return ConvFiLM(self.F_in, self.V, **self.kw)
        return MLPCtx(self.F_in, self.V, self.L)

    def _emb(self, ctx):
        if ctx not in self.embs:
            self.embs[ctx] = nn.Parameter(self.emb_init * torch.randn(16, generator=self.g))
        return self.embs[ctx]

    def _f(self, x):
        return torch.from_numpy(token_features(x, self.V))

    def _train(self, net, batches, steps, params):
        opt = torch.optim.Adam(params, lr=self.lr, foreach=False)
        for _ in range(steps):
            f, y, e = batches()
            loss = F.cross_entropy(net(f, e), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return float(loss.detach())

    def _sampler(self, items):
        """items: list of (ctx, X, Y) arrays; sample a mixed batch."""
        sizes = np.array([len(it[1]) for it in items], float)
        prob = sizes / sizes.sum()

        def batches():
            ks = self.rng.choice(len(items), self.batch, p=prob)
            fs, ys, es = [], [], []
            for k in np.unique(ks):
                m = int((ks == k).sum())
                ctx, X, Y = items[k]
                ii = self.rng.integers(0, len(X), m)
                fs.append(self._f(X[ii]))
                ys.append(torch.from_numpy(Y[ii]))
                es.append(self._emb(ctx).unsqueeze(0).expand(m, -1))
            return torch.cat(fs), torch.cat(ys), torch.cat(es)
        return batches

    def learn(self, ctx, x, y):
        if self.mode == "fresh":
            net = self.nets.get(ctx) or self._new_net()
            self.nets[ctx] = net
            X0, Y0 = self.data.get(ctx, (x[:0], y[:0]))
            self.data[ctx] = (np.concatenate([X0, x]), np.concatenate([Y0, y]))
            self._train(net, self._sampler([(ctx, *self.data[ctx])]), self.steps,
                        list(net.parameters()) + [self._emb(ctx)])
            return
        if self.net is None:
            self.net = self._new_net()
        X0, Y0 = self.data.get(ctx, (x[:0], y[:0]))
        self.data[ctx] = (np.concatenate([X0, x]), np.concatenate([Y0, y]))
        if self.mode == "joint":
            self.dirty = True
            return
        items = [(ctx, x, y)]
        if self.mode == "replay" and self.buf:
            bx = np.stack([b[1] for b in self.buf])
            by = np.stack([b[2] for b in self.buf])
            bc = [b[0] for b in self.buf]
            for c in set(bc):
                m = np.array([q == c for q in bc])
                items.append((c, bx[m], by[m]))
        self._train(self.net, self._sampler(items), self.steps,
                    list(self.net.parameters()) + [self._emb(c) for c, _, _ in items])
        if self.mode == "replay":
            for i in range(len(x)):             # reservoir sampling over sequences
                self.seen += 1
                if len(self.buf) < self.buffer_cap:
                    self.buf.append((ctx, x[i], y[i]))
                else:
                    j = int(self.rng.integers(self.seen))
                    if j < self.buffer_cap:
                        self.buf[j] = (ctx, x[i], y[i])

    def _ensure(self):
        if self.mode == "joint" and self.dirty:
            self.net = self._new_net()
            self.embs = {}
            items = [(c, X, Y) for c, (X, Y) in self.data.items()]
            self._train(self.net, self._sampler(items), self.joint_steps,
                        list(self.net.parameters()) + [self._emb(c) for c, _, _ in items])
            self.dirty = False

    def adapt(self, ctx, x, y):
        if self.mode == "fresh":
            return self.learn(ctx, x, y)
        self._ensure()
        e = self._emb(ctx)
        params = [e] if self.adapt_mode == "emb" else list(self.net.parameters()) + [e]
        self._train(self.net, self._sampler([(ctx, x, y)]), self.adapt_steps, params)

    def predict(self, ctx, x):
        self._ensure()
        net = self.nets[ctx] if self.mode == "fresh" else self.net
        with torch.no_grad():
            e = self._emb(ctx).unsqueeze(0).expand(len(x), -1)
            return net(self._f(x), e).argmax(1).numpy()

    def stats(self):
        net = next(iter(self.nets.values())) if self.mode == "fresh" else self.net
        p = n_params(net) if net is not None else 0
        tot = p * (len(self.nets) if self.mode == "fresh" else 1) + 16 * len(self.embs)
        return {"total_params": tot, "active_params": p + 16, "buffer_sequences": len(self.buf)}


# ----------------------------------------------------------------------------------------------------------------------
# ORACLE-LAYOUT modular network (program given)
# ----------------------------------------------------------------------------------------------------------------------
class Module(nn.Module):
    """A radius-1 token-distribution transformer: p (n, V, L) -> p' (n, V, L)."""

    def __init__(self, V, hidden=64):
        super().__init__()
        self.c1 = nn.Conv1d(V, hidden, 3, padding=1, padding_mode="circular")
        self.c2 = nn.Conv1d(hidden, hidden, 1)
        self.c3 = nn.Conv1d(hidden, V, 1)

    def forward(self, p):
        return self.c3(F.relu(self.c2(F.relu(self.c1(p)))))    # logits


def compose(mods, prog, p):
    logits = None
    for k in prog:
        logits = mods[k](p)
        p = F.softmax(logits, 1)
    return logits


class OracleNMN:
    """ORACLE condition: told every context's program (primitive indices and order). One module per primitive index,
    trained jointly on all stream data seen so far (retrained when predict follows new data; run with eval_every = n).
    Held-out contexts are answered zero-shot from their given program (adapt is a no-op)."""

    def __init__(self, V, L, oracle, hidden=64, steps=6000, batch=32, lr=3e-3, seed=0):
        self.V, self.oracle, self.hidden = V, oracle, hidden
        self.steps, self.batch, self.lr = steps, batch, lr
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        K = 1 + max(p for prog in oracle.values() for p in prog)
        self.mods = nn.ModuleList([Module(V, hidden) for _ in range(K)])
        self.data, self.dirty = {}, False

    def learn(self, ctx, x, y):
        X0, Y0 = self.data.get(ctx, (x[:0], y[:0]))
        self.data[ctx] = (np.concatenate([X0, x]), np.concatenate([Y0, y]))
        self.dirty = True

    def adapt(self, ctx, x, y):
        self._ensure()

    def _ensure(self):
        if not self.dirty:
            return
        opt = torch.optim.Adam(self.mods.parameters(), lr=self.lr, foreach=False)
        ctxs = list(self.data)
        for _ in range(self.steps):
            c = ctxs[int(self.rng.integers(len(ctxs)))]
            X, Y = self.data[c]
            ii = self.rng.integers(0, len(X), self.batch)
            p = torch.from_numpy(token_features(X[ii], self.V)).transpose(1, 2)
            loss = F.cross_entropy(compose(self.mods, self.oracle[c], p), torch.from_numpy(Y[ii]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.dirty = False

    def predict(self, ctx, x):
        self._ensure()
        with torch.no_grad():
            p = torch.from_numpy(token_features(x, self.V)).transpose(1, 2)
            return compose(self.mods, self.oracle[ctx], p).argmax(1).numpy()

    program_space = "true"

    def program(self, ctx):
        return self.oracle[ctx]

    def stats(self):
        return {"total_params": n_params(self.mods), "active_params_per_depth": n_params(self.mods[0]),
                "n_modules": len(self.mods), "condition": "ORACLE-LAYOUT"}


# ----------------------------------------------------------------------------------------------------------------------
# LEARNED (soft) modularity without a layout: Mendez & Eaton-style soft layer ordering
# ----------------------------------------------------------------------------------------------------------------------
class SoftModular:
    """K shared radius-1 modules (same module class, capacity bound and interface as EGL) plus an identity option;
    each context has its own structure logits psi[d, k] over (modules + identity) at each of `depth` depths:
        p_{d+1} = sum_k softmax(psi_d)_k * softmax(m_k(p_d)) + softmax(psi_d)_id * p_d
    Trained jointly (i.i.d. over all stream data: the strongest regime for gradient-learned structure).
    Held-out adaptation = assimilation: fit only a new context's psi on the k shots, modules frozen.
    This is the "learned modularity" control: it has EGL's capacity bound (C1) and interface (C2), not its
    discrete search (C3)."""

    def __init__(self, V, L, K=10, depth=4, hidden=48, steps=8000, batch=32, lr=3e-3, adapt_steps=300, seed=0):
        self.V, self.K, self.depth = V, K, depth
        self.steps, self.batch, self.lr, self.adapt_steps = steps, batch, lr, adapt_steps
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.mods = nn.ModuleList([Module(V, hidden) for _ in range(K)])
        self.psi = {}
        self.data, self.dirty = {}, False

    def _psi(self, ctx):
        if ctx not in self.psi:
            self.psi[ctx] = nn.Parameter(0.01 * torch.randn(self.depth, self.K + 1))
        return self.psi[ctx]

    def _forward(self, ctx, X):
        p = torch.from_numpy(token_features(X, self.V)).transpose(1, 2)
        psi = self._psi(ctx)
        for d in range(self.depth):
            w = F.softmax(psi[d], 0)
            q = w[self.K] * p
            for k in range(self.K):
                q = q + w[k] * F.softmax(self.mods[k](p), 1)
            p = q
        return torch.log(p + 1e-6)

    def learn(self, ctx, x, y):
        X0, Y0 = self.data.get(ctx, (x[:0], y[:0]))
        self.data[ctx] = (np.concatenate([X0, x]), np.concatenate([Y0, y]))
        self.dirty = True

    def _train(self, ctxs, params, steps):
        opt = torch.optim.Adam(params, lr=self.lr, foreach=False)
        for _ in range(steps):
            c = ctxs[int(self.rng.integers(len(ctxs)))]
            X, Y = self.data[c]
            ii = self.rng.integers(0, len(X), self.batch)
            loss = F.nll_loss(self._forward(c, X[ii]), torch.from_numpy(Y[ii]))
            opt.zero_grad()
            loss.backward()
            opt.step()

    def _ensure(self):
        if self.dirty:
            ctxs = list(self.data)
            self._train(ctxs, list(self.mods.parameters()) + [self._psi(c) for c in ctxs], self.steps)
            self.dirty = False

    def adapt(self, ctx, x, y):
        self._ensure()
        self.data[ctx] = (x, y)
        for p in self.mods.parameters():
            p.requires_grad_(False)
        self._train([ctx], [self._psi(ctx)], self.adapt_steps)
        for p in self.mods.parameters():
            p.requires_grad_(True)

    def predict(self, ctx, x):
        self._ensure()
        with torch.no_grad():
            return self._forward(ctx, x).argmax(1).numpy()

    def program(self, ctx):
        """the argmax structure (identity dropped), for the structure-recovery diagnostic only."""
        w = self._psi(ctx).detach().argmax(1).tolist()
        return tuple(k for k in w if k != self.K)

    def stats(self):
        ent = []
        for psi in self.psi.values():
            w = F.softmax(psi.detach(), 1)
            ent.append(float(-(w * torch.log(w + 1e-12)).sum(1).mean()))
        return {"total_params": n_params(self.mods) + self.depth * (self.K + 1) * len(self.psi),
                "n_modules": self.K, "mean_structure_entropy_nats": float(np.mean(ent)) if ent else None}


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------
def build(arm: str, ep: T2.Episode, seed: int):
    V, L = ep.cfg["V"], ep.cfg["L"]
    F_in = V if ep.cfg["render"] == "onehot" else 784
    n = len(ep.stream)
    if arm.startswith("knn_r"):
        return KNNWindow(V, r=int(arm[5:]), seed=seed), n
    if arm.startswith("rf_r"):
        return RFRidgeWindow(V, r=int(arm[4:]), seed=seed), n
    if arm == "rf_global":
        return RFRidgeWindow(V, r=None, seed=seed), n
    if arm == "conv_fresh":
        return MonoLearner(V, L, F_in, "conv", "fresh", steps=400, seed=seed), n
    if arm == "conv_joint":
        return MonoLearner(V, L, F_in, "conv", "joint", seed=seed), n
    if arm == "conv_joint_ftall":
        return MonoLearner(V, L, F_in, "conv", "joint", adapt_mode="all", seed=seed), n
    if arm == "conv_replay":
        return MonoLearner(V, L, F_in, "conv", "replay", seed=seed), 1
    if arm == "conv_ft":
        return MonoLearner(V, L, F_in, "conv", "ft", seed=seed), 1
    if arm == "mlp_joint":
        return MonoLearner(V, L, F_in, "mlp", "joint", seed=seed), n
    if arm == "oracle_nmn":
        return OracleNMN(V, L, ep.oracle_program, seed=seed), n
    if arm == "soft_modular_joint":
        return SoftModular(V, L, seed=seed), n
    raise KeyError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--preset", default="calib")
    ap.add_argument("--arms", default="knn_r1,knn_r2,knn_r3,rf_r1,rf_r2,rf_r3,rf_global")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for arm in a.arms.split(","):
        for s in a.seeds:
            ep = T2.make(T2.PRESETS[a.preset], s)
            L, ev = build(arm, ep, s)
            t0 = time.process_time()
            r = run(ep, L, eval_every=ev)
            r["cpu_s"] = time.process_time() - t0
            res.setdefault(arm, {})[s] = {"group_means": r["group_means"], "card": r["card"], "cpu_s": r["cpu_s"],
                                          "stats": r["stats"]}
            gm = r["group_means"]
            print(f"{arm:16s} seed {s}: " + " ".join(f"{k}={v:.3f}" for k, v in gm.items()) +
                  f"  cpu {r['cpu_s']:.0f}s", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
