"""K-D neural control for T2-TAPE: an IN-CONTEXT meta-learned tape transformer (ICM).

    (support tapes {(x_i, y_i)}_{i<=S}, query tape x_q)  ->  y_q

Architecture (translation-equivariant set transformer, no absolute positions):
  * token = E_in[x] + E_out[y] (support) or E_in[x] + E_out[UNKNOWN] (query);
  * each block: circular conv (kernel 3) inside every tape -> multi-head attention over ALL tokens of the episode
    (support tokens see support; each query tape sees support + itself) -> MLP; pre-LayerNorm residual;
  * receptive field inside a tape grows by 1 per block; attention can read any support window.
It is told nothing about programs, depth, primitives or radius. It uses the public data format (cyclic 1-D tape),
exactly as the conv controls and EGL do.

Meta-training (mode "matched"): episodes are drawn ONLY from the stream data the harness gives to learn()
(same 3,072 tapes EGL sees). Contexts become available in stream order (the curriculum EGL gets): at training
progress t the first ceil(1.25 t N) stream tasks are sampled. Model selection on the trained capabilities' VAL split
(never held-out data).
Mode "progtapes" (labelled diagnostic): the stream's OWN trained programs only, but fresh tapes from the true tables
every step (isolates "too few tapes" from "too few distinct programs").
Mode "privileged" (labelled diagnostic, NOT a fair control): episodes are generated from the generator's TRUE primitive
tables for every program of depth 1-4 over all K primitives EXCEPT the held-out programs, fresh tapes every step.
It asks: given ~all non-held-out compositions of the same primitives, can this architecture do in-context compositional
inference at all?

Held-out adaptation: support = the k = 8 adaptation tapes (pure in-context inference, no weight change). Optional TTT
(test-time training, ARC-style): fine-tune a copy on leave-one-out episodes built from the same 8 tapes.

Harness protocol: learn / predict / adapt / stats (D's harness, unmodified; run with eval_every = stream length).
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


class Block(nn.Module):
    def __init__(self, d, heads, ff=4):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, 3, padding=1, padding_mode="circular")
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))
        self.h = heads

    def forward(self, h, T, L, mask):
        B, N, d = h.shape
        x = self.ln1(h).view(B * T, L, d).transpose(1, 2)
        h = h + F.gelu(self.conv(x)).transpose(1, 2).reshape(B, N, d)
        q, k, v = self.qkv(self.ln2(h)).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        h = h + self.proj(a.transpose(1, 2).reshape(B, N, d))
        return h + self.ff(self.ln3(h))


class TapeICL(nn.Module):
    def __init__(self, V, d=64, layers=4, heads=4):
        super().__init__()
        self.V = V
        self.e_in = nn.Embedding(V, d)
        self.e_out = nn.Embedding(V + 1, d)          # index V = unknown (query)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)
        self._masks = {}

    def mask(self, S, Q, L):
        key = (S, Q, L)
        if key not in self._masks:
            T = S + Q
            tape = np.repeat(np.arange(T), L)
            allow = (tape[None, :] < S) | (tape[:, None] == tape[None, :])     # everyone sees support; own tape
            allow[: S * L] = tape[None, :] < S                                  # support rows see support only
            self._masks[key] = torch.from_numpy(allow)
        return self._masks[key]

    def forward(self, xs, ys, xq):
        """xs, ys (B, S, L) long; xq (B, Q, L) long -> logits (B, Q, L, V)."""
        B, S, L = xs.shape
        Q = xq.shape[1]
        h = torch.cat([self.e_in(xs) + self.e_out(ys),
                       self.e_in(xq) + self.e_out.weight[self.V]], 1).reshape(B, (S + Q) * L, -1)
        m = self.mask(S, Q, L)
        for b in self.blocks:
            h = b(h, S + Q, L, m)
        hq = self.ln(h[:, S * L:]).view(B, Q, L, -1)
        return self.head(hq)


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


class ICMLearner:
    def __init__(self, V, L, mode="matched", oracle_tables=None, heldout_progs=(), d=64, layers=4, heads=4,
                 budget_s=900.0, batch=16, S=8, Q=2, lr=1e-3, wd=0.01, eval_every=250, ttt_steps=0, ttt_lr=3e-4,
                 val_caps=None, seed=0, verbose=True, max_depth=4, aug=0.0, train_progs=()):
        self.V, self.L, self.mode = V, L, mode
        self.tables, self.heldout_progs = oracle_tables, set(map(tuple, heldout_progs))
        self.budget_s, self.batch, self.S, self.Q, self.lr, self.wd = budget_s, batch, S, Q, lr, wd
        self.eval_every, self.ttt_steps, self.ttt_lr = eval_every, ttt_steps, ttt_lr
        self.val_caps = val_caps or []            # [(ctx, val_x, val_y)] trained capabilities (VAL split) for selection
        self.verbose, self.max_depth, self.aug = verbose, max_depth, aug
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.net = TapeICL(V, d, layers, heads)
        self.data, self.order = {}, []            # ctx -> (X, Y); arrival order of contexts
        self.support = {}                         # ctx -> (X, Y) support used at predict time (held-out: k shots)
        self.dirty, self.trained = False, False
        self.log = []
        self.steps = 0
        if mode == "progtapes":           # privileged tapes, but ONLY the stream's own trained programs
            self.progs = sorted(set(map(tuple, train_progs)))
        if mode == "privileged":
            K = len(self.tables)
            progs = []
            for dpt in range(1, max_depth + 1):
                for p in __import__("itertools").product(range(K), repeat=dpt):
                    if all(p[i] != p[i + 1] for i in range(dpt - 1)) and tuple(p) not in self.heldout_progs:
                        progs.append(tuple(p))
            self.progs = progs

    # ------------------------------------------------------------------ data
    def learn(self, ctx, x, y):
        x, y = np.asarray(x), np.asarray(y)
        if ctx in self.data:
            X0, Y0 = self.data[ctx]
            self.data[ctx] = (np.concatenate([X0, x]), np.concatenate([Y0, y]))
        else:
            self.data[ctx] = (x, y)
            self.order.append(ctx)
        self.support[ctx] = self.data[ctx]
        self.dirty = True

    def _episode_matched(self, progress, S, Q):
        n_av = max(4, int(math.ceil(1.25 * progress * len(self.order))))
        av = self.order[:n_av]
        xs, ys, xq, yq = [], [], [], []
        for _ in range(self.batch):
            X, Y = self.data[av[int(self.rng.integers(len(av)))]]
            ii = self.rng.choice(len(X), S + Q, replace=False)
            Xe, Ye = X[ii], Y[ii]
            if self.aug and self.rng.random() < self.aug:
                # structure-preserving task augmentation from PUBLIC format symmetries only: conjugate the task by a
                # random symbol permutation (pi f pi^-1 is again a balanced permutive CA composition) and mirror the
                # tape with prob 1/2 (mirror image of a local rule is a local rule). Multiplies the number of distinct
                # meta-training functions by up to 2 * V! without touching the generator.
                pi = self.rng.permutation(self.V)
                Xe, Ye = pi[Xe], pi[Ye]
                if self.rng.random() < 0.5:
                    Xe, Ye = Xe[:, ::-1], Ye[:, ::-1]
            xs.append(Xe[:S]); ys.append(Ye[:S]); xq.append(Xe[S:]); yq.append(Ye[S:])
        return [torch.from_numpy(np.ascontiguousarray(np.stack(a))).long() for a in (xs, ys, xq, yq)]

    def _episode_privileged(self, progress, S, Q):
        from dni.teams.D.tier2.t2tape import apply_program
        maxd = 1 + min(self.max_depth - 1, int(progress * 2.5 * self.max_depth))   # depth curriculum
        by_d = {}
        for p in self.progs:
            by_d.setdefault(len(p), []).append(p)
        X = self.rng.integers(0, self.V, (self.batch, S + Q, self.L))
        Y = np.empty_like(X)
        for b in range(self.batch):
            ds = [k for k in by_d if k <= maxd] or [min(by_d)]
            cand = by_d[ds[int(self.rng.integers(len(ds)))]]          # depth uniform, then program uniform
            p = cand[int(self.rng.integers(len(cand)))]
            Y[b] = apply_program(self.tables, p, X[b])
        X, Y = torch.from_numpy(X).long(), torch.from_numpy(Y).long()
        return X[:, :S], Y[:, :S], X[:, S:], Y[:, S:]

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def _val(self):
        if not self.val_caps:
            return float("nan")
        accs = []
        for ctx, vx, vy in self.val_caps:
            X, Y = self.data[ctx]
            ii = self.rng.choice(len(X), self.S, replace=False)
            p = self._predict_with(X[ii], Y[ii], vx[:50])
            accs.append(((p == vy[:50]).mean() - 1 / self.V) / (1 - 1 / self.V))
        return float(np.mean(accs))

    def _train(self):
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        t0 = time.process_time()
        best = (-math.inf, None)
        step = 0
        while True:
            el = time.process_time() - t0
            if el > self.budget_s:
                break
            prog = el / self.budget_s
            lr = self.lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = lr
            S = int(self.rng.integers(max(2, self.S - 2), self.S + 1))
            if self.mode == "matched":
                xs, ys, xq, yq = self._episode_matched(prog, S, self.Q)
            else:
                xs, ys, xq, yq = self._episode_privileged(prog, S, self.Q)
            self.net.train()
            loss = F.cross_entropy(self.net(xs, ys, xq).reshape(-1, self.V), yq.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % self.eval_every == 0:
                self.net.eval()
                va = self._val()
                self.log.append((step, round(el, 1), round(float(loss.detach()), 4), round(va, 4)))
                if self.verbose:
                    print(f"    step {step} cpu {el:.0f}s loss {float(loss.detach()):.4f} trained-val {va:.3f}", flush=True)
                if self.mode != "matched" or va >= best[0]:
                    best = (va, copy.deepcopy(self.net.state_dict()))
        if best[1] is not None:
            self.net.load_state_dict(best[1])
        self.net.eval()
        self.steps = step
        self.dirty, self.trained = False, True

    def _ensure(self):
        if self.dirty and not self.trained:
            self._train()

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def _predict_with(self, Xs, Ys, Xq, chunk=25):
        self.net.eval()
        xs = torch.from_numpy(np.asarray(Xs)).long()[None]
        ys = torch.from_numpy(np.asarray(Ys)).long()[None]
        out = []
        for s in range(0, len(Xq), chunk):
            xq = torch.from_numpy(np.asarray(Xq[s:s + chunk])).long()[None]
            out.append(self.net(xs, ys, xq)[0].argmax(-1).numpy())
        return np.concatenate(out)

    def predict(self, ctx, x):
        self._ensure()
        X, Y = self.support[ctx]
        if len(X) > self.S:
            ii = np.random.default_rng(int(ctx)).choice(len(X), self.S, replace=False)
            X, Y = X[ii], Y[ii]
        return self._predict_with(X, Y, np.asarray(x))

    def adapt(self, ctx, x, y):
        """k-shot: the k tapes become the context's support set (no weight change unless ttt_steps > 0)."""
        x, y = np.asarray(x), np.asarray(y)
        self.support[ctx] = (x, y)
        if self.ttt_steps <= 0 or len(x) < 2:
            return
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.ttt_lr, weight_decay=0.0)
        k = len(x)
        X, Y = torch.from_numpy(x).long(), torch.from_numpy(y).long()
        self.net.train()
        for _ in range(self.ttt_steps):
            xs, ys, xq, yq = [], [], [], []
            for j in range(k):                     # leave-one-out episodes, support order shuffled
                rest = [i for i in self.rng.permutation(k) if i != j]
                xs.append(X[rest]); ys.append(Y[rest]); xq.append(X[[j]]); yq.append(Y[[j]])
            xs, ys, xq, yq = (torch.stack(a) for a in (xs, ys, xq, yq))
            loss = F.cross_entropy(self.net(xs, ys, xq).reshape(-1, self.V), yq.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.net.eval()

    def stats(self):
        return {"total_params": nparams(self.net), "active_params": nparams(self.net), "train_steps": self.steps,
                "mode": self.mode, "ttt_steps": self.ttt_steps}
