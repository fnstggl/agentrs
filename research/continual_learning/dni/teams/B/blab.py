"""Team B lab: learned cumulative-learning operators (DIRECTIVE Part 7 §13 Family 4).

A one-hidden-layer ReLU MLP is trained on a task stream by a pluggable per-parameter UPDATE OPERATOR. The training is
manual (forward / backward written out, no autograd) so one CPU thread is enough for evolution strategies (ES) over
the operator.

Operators (all share Adam moments m, v and are told task boundaries, as EWC / SI are):
  ft     Adam fine-tune
  l2     Adam + uniform pull to the last anchor:      loss + lam/2 ||theta - theta*||^2
  ewc    online EWC with accumulated Fisher importance: loss + lam/2 sum Omega (theta - theta*)^2
  si     Synaptic Intelligence (Zenke et al. 2017):    loss + c sum Omega_SI (theta - theta*)^2
  er     Adam fine-tune + reservoir replay (buffer of raw examples; current batch + replay batch per step)
  lco    the learned consolidation operator (PROPOSAL_B1.md), meta-parameters phi:
           features per parameter (all scale-free, per-tensor normalised, clipped):
             f1 = mhat / (sqrt(vhat) + eps)        Adam direction
             f2 = g / (sqrt(v) + eps)              normalised raw gradient
             f3 = d / rms_tensor(d), d = theta - theta*   deviation from the anchor
             f4 = log1p(Omega / mean_tensor(Omega))       relative consolidated importance (0 before the first anchor)
             f5 = 1[at least one anchor]
           h = tanh(F W1 + b1) (H_OP = 4 hidden), o = h W2 + b2 (3 outputs, W2 = b2 = 0 at init)
           direction = f1 + o0
           gate      = 2 sigmoid(a0 + a1 f4 + o1)                 in (0, 2): per-parameter plasticity
           kappa     = min(0.5, exp(c0 + c1 f4 + o2))             per-step pull fraction toward the anchor
           theta    <- theta - eta * gate * direction - kappa * d
         At phi's initial value LCO is Adam(eta) with a negligible importance-weighted pull.
Persistent per-parameter state beyond Adam: anchor theta*, importance Omega, within-task accumulator = 3 floats
(12 B / param) for ewc, si, lco; 1 float for l2. Replay at "equal bytes" stores that many bytes of raw examples.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # research/continual_learning
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
torch.set_num_threads(1)

# ------------------------------------------------------------------------------------------------------------ streams


def _mnist_tasks(seed, n_tasks, kind, per_task=1000, val_per_task=200):
    from dni.lab.streams import mnist_shift
    tasks = mnist_shift(seed, n_tasks=n_tasks, kind=kind, per_task=per_task, val_per_task=val_per_task)
    out = []
    for t in tasks:
        out.append({"X": torch.from_numpy(t["x_train"].astype(np.float32) / 255.0), "Y": torch.from_numpy(t["y_train"]),
                    "Xv": torch.from_numpy(t["x_val"].astype(np.float32) / 255.0), "Yv": torch.from_numpy(t["y_val"]),
                    "transform": t["transform"][0]})
    return out


_CLIP = {}


def _clip_split():
    """Frozen CLIP ViT-B/32 features of the official CIFAR-100 TRAIN rows only (the f_test array is never read),
    split by the same fixed validation hold-out as dni/lab/data.py (last 50 of each class in a fixed permutation)."""
    if "F" not in _CLIP:
        from dni.lab.data import _cifar100_arrays
        a = _cifar100_arrays()
        y, coarse = a["y_train"], a["coarse_train"]
        perm = np.random.default_rng(20261210).permutation(len(y))
        val = np.zeros(len(y), bool)
        for c in range(100):
            idx = perm[y[perm] == c]
            val[idx[-50:]] = True
        f = np.load(os.path.join(ROOT, "data", "clip_vitb32_cifar100.npz"))["f_train"]
        f = f / np.linalg.norm(f, axis=1, keepdims=True) * np.sqrt(f.shape[1])
        _CLIP.update(F=f.astype(np.float32), y=y, coarse=coarse, val=val)
    return _CLIP


def clip_dil_tasks(seed, n_tasks=5):
    """CIFAR-100 superclass DOMAIN-incremental on CLIP features: 20 superclasses x 5 fine classes; task k contains, for
    every superclass, one of its fine classes (seeded assignment); label = superclass (20-way, shared head)."""
    c = _clip_split()
    F, y, co, val = c["F"], c["y"], c["coarse"], c["val"]
    rng = np.random.default_rng([seed, 41])
    fine_of = {s: np.unique(y[co == s]) for s in range(20)}
    assign = {s: rng.permutation(fine_of[s]) for s in range(20)}
    tasks = []
    for k in range(n_tasks):
        cls = np.array([assign[s][k] for s in range(20)])
        mtr, mva = np.isin(y, cls) & ~val, np.isin(y, cls) & val
        p = np.random.default_rng([seed, 43, k]).permutation(mtr.sum())
        tasks.append({"X": torch.from_numpy(F[mtr][p]), "Y": torch.from_numpy(co[mtr][p]),
                      "Xv": torch.from_numpy(F[mva]), "Yv": torch.from_numpy(co[mva]), "transform": "clip-dil"})
    return tasks


def clip_cil_tasks(seed, n_tasks=10):
    """split CIFAR-100 class-incremental on CLIP features (same class order as dni.lab.streams.split_cifar100)."""
    c = _clip_split()
    F, y, val = c["F"], c["y"], c["val"]
    order = np.random.default_rng([seed, 13]).permutation(100)
    k = 100 // n_tasks
    tasks = []
    for t in range(n_tasks):
        cls = order[t * k:(t + 1) * k]
        mtr, mva = np.isin(y, cls) & ~val, np.isin(y, cls) & val
        p = np.random.default_rng([seed, 17, t]).permutation(mtr.sum())
        tasks.append({"X": torch.from_numpy(F[mtr][p]), "Y": torch.from_numpy(y[mtr][p]),
                      "Xv": torch.from_numpy(F[mva]), "Yv": torch.from_numpy(y[mva]), "transform": "clip-cil"})
    return tasks


FAMILIES = {
    # name: (builder(seed) -> tasks, d_in, n_out)
    "perm5": (lambda s: _mnist_tasks(s, 5, "perm"), 784, 10),
    "perm20": (lambda s: _mnist_tasks(s, 20, "perm"), 784, 10),
    "rot10": (lambda s: _mnist_tasks(s, 10, "rot"), 784, 10),
    "mix20": (lambda s: _mnist_tasks(s, 20, "mix"), 784, 10),
    "clipdil5": (lambda s: clip_dil_tasks(s, 5), 512, 20),
    "clipcil10": (lambda s: clip_cil_tasks(s, 10), 512, 100),
}

# --------------------------------------------------------------------------------------------------------------- net


def init_net(d_in, n_out, hidden, gen):
    W1 = torch.randn(d_in, hidden, generator=gen) * math.sqrt(2.0 / d_in)
    W2 = torch.randn(hidden, n_out, generator=gen) * math.sqrt(1.0 / hidden)
    return [W1, torch.zeros(hidden), W2, torch.zeros(n_out)]


def forward(P, X):
    return torch.relu(X @ P[0] + P[1]) @ P[2] + P[3]


def loss_grad(P, X, Y):
    """mean cross-entropy and its gradient, written out by hand."""
    W1, b1, W2, b2 = P
    a = X @ W1 + b1
    h = torch.relu(a)
    z = h @ W2 + b2
    z = z - z.max(1, keepdim=True).values
    ez = z.exp()
    p = ez / ez.sum(1, keepdim=True)
    n = X.shape[0]
    loss = -(z.gather(1, Y[:, None]).squeeze(1) - ez.sum(1).log()).mean()
    dz = p
    dz[torch.arange(n), Y] -= 1.0
    dz /= n
    gW2 = h.T @ dz
    gb2 = dz.sum(0)
    dh = dz @ W2.T
    dh[a <= 0] = 0.0
    gW1 = X.T @ dh
    gb1 = dh.sum(0)
    return float(loss), [gW1, gb1, gW2, gb2]


@torch.no_grad()
def accuracy(P, X, Y, chunk=4096):
    c = 0
    for i in range(0, len(Y), chunk):
        c += int((forward(P, X[i:i + chunk]).argmax(1) == Y[i:i + chunk]).sum())
    return c / len(Y)


# ---------------------------------------------------------------------------------------------------------- operators

H_OP = 4                                  # hidden units of the per-parameter operator MLP
N_META = 5 * H_OP + H_OP + H_OP * 3 + 3 + 6   # MLP 5->H->3 + a0 a1 c0 c1 log_eta reserved = 45


def lco_init_phi(log_eta=math.log(1e-3), seed=0):
    g = np.random.default_rng([seed, 7])
    W1 = g.normal(0, 1.0 / math.sqrt(5), (5, H_OP))
    b1 = np.zeros(H_OP)
    W2 = np.zeros((H_OP, 3))
    b2 = np.zeros(3)
    a0, a1, c0, c1 = 0.0, 0.0, -6.0, 1.0
    rest = np.array([a0, a1, c0, c1, log_eta, 0.0])  # last = reserved (unused, kept for layout stability)
    return np.concatenate([W1.ravel(), b1, W2.ravel(), b2, rest]).astype(np.float64)


def lco_unpack(phi):
    phi = np.asarray(phi, np.float64)
    i = 0
    H = H_OP
    W1 = phi[i:i + 5 * H].reshape(5, H); i += 5 * H
    b1 = phi[i:i + H]; i += H
    W2 = phi[i:i + 3 * H].reshape(H, 3); i += 3 * H
    b2 = phi[i:i + 3]; i += 3
    a0, a1, c0, c1, log_eta, _ = phi[i:i + 6]
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return dict(W1=t(W1), b1=t(b1), W2=t(W2), b2=t(b2), a0=float(a0), a1=float(a1), c0=float(c0), c1=float(c1),
                eta=float(math.exp(log_eta)))


class Operator:
    """Per-parameter update operator with Adam moments and task-boundary consolidation."""

    def __init__(self, method, P, hp, phi=None, ablate=None):
        self.method, self.hp = method, dict(hp)
        self.m = [torch.zeros_like(p) for p in P]
        self.v = [torch.zeros_like(p) for p in P]
        self.t = 0
        self.anchor = [p.clone() for p in P]
        self.Omega = [torch.zeros_like(p) for p in P]
        self.acc = [torch.zeros_like(p) for p in P]   # within-task accumulator (Fisher sum or SI path integral)
        self.n_acc = 0
        self.n_anchor = 0
        self.ablate = ablate or set()
        if method == "lco":
            self.L = lco_unpack(phi)
            self.eta = self.L["eta"]
        else:
            self.eta = float(hp["lr"])

    def state_floats_per_param(self):
        return {"ft": 0, "er": 0, "l2": 1, "ewc": 3, "si": 3, "lco": 3}[self.method]

    def step(self, P, G):
        b1, b2, eps = 0.9, 0.99, 1e-8
        self.t += 1
        hp = self.hp
        if self.method in ("ewc", "lco"):
            for a, g in zip(self.acc, G):
                a.add_(g * g)
            self.n_acc += 1
        if self.method in ("ewc", "l2", "si") and self.n_anchor > 0:
            lam = hp["lam"]
            for i, (p, g) in enumerate(zip(P, G)):
                d = p - self.anchor[i]
                if self.method == "ewc":
                    G[i] = g + lam * self.Omega[i] * d
                elif self.method == "si":
                    G[i] = g + 2.0 * lam * self.Omega[i] * d
                else:
                    G[i] = g + lam * d
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for i, (p, g) in enumerate(zip(P, G)):
            self.m[i].mul_(b1).add_(g, alpha=1 - b1)
            self.v[i].mul_(b2).addcmul_(g, g, value=1 - b2)
            mhat, vhat = self.m[i] / bc1, self.v[i] / bc2
            if self.method != "lco":
                delta = -self.eta * mhat / (vhat.sqrt() + eps)
                if self.method == "si":
                    # path integral of -g * delta with the UNREGULARISED gradient is standard; we use the total
                    # gradient's loss part via the stored raw gradient below (approximation noted in PROPOSAL_B1)
                    self.acc[i].add_(-self._raw[i] * delta)
                p.add_(delta)
            else:
                p.add_(self._lco_delta(i, p, g, mhat, vhat, eps))

    def _lco_delta(self, i, p, g, mhat, vhat, eps):
        L = self.L
        f1 = (mhat / (vhat.sqrt() + eps)).clamp(-5, 5)
        f2 = (g / (self.v[i].sqrt() + eps)).clamp(-5, 5)
        d = p - self.anchor[i]
        rms = d.pow(2).mean().sqrt()
        f3 = (d / (rms + 1e-12)).clamp(-5, 5) if float(rms) > 0 else torch.zeros_like(d)
        if self.n_anchor > 0 and "omega" not in self.ablate:
            om = self.Omega[i]
            f4 = torch.log1p(om / (om.mean() + 1e-30))
            f5v = 1.0
        else:
            f4 = torch.zeros_like(p)
            f5v = 1.0 if self.n_anchor > 0 else 0.0
        F = torch.stack([f1.ravel(), f2.ravel(), f3.ravel(), f4.ravel(), torch.full_like(f1.ravel(), f5v)], 1)
        h = torch.tanh(F @ L["W1"] + L["b1"])
        o = h @ L["W2"] + L["b2"]
        f4r = f4.ravel()
        direction = f1.ravel() + o[:, 0]
        gate = 2.0 * torch.sigmoid(L["a0"] + L["a1"] * f4r + o[:, 1])
        delta = -self.eta * gate * direction
        if self.n_anchor > 0 and "pull" not in self.ablate:
            kappa = torch.exp((L["c0"] + L["c1"] * f4r + o[:, 2]).clamp(max=math.log(0.5)))
            delta = delta - kappa * d.ravel()
        return delta.view_as(p)

    def boundary(self, P):
        """end of a task: consolidate importance, move the anchor."""
        if self.method in ("ewc", "lco") and self.n_acc > 0:
            for O, a in zip(self.Omega, self.acc):
                O.add_(a / self.n_acc)
        elif self.method == "si":
            xi = self.hp.get("xi", 0.1)
            for i, p in enumerate(P):
                dd = p - self.anchor[i]
                self.Omega[i].add_(self.acc[i].clamp(min=0) / (dd * dd + xi))
        for a in self.acc:
            a.zero_()
        self.n_acc = 0
        self.anchor = [p.clone() for p in P]
        self.n_anchor += 1


# ------------------------------------------------------------------------------------------------------- stream runner


def run_stream(tasks, d_in, n_out, method, hp, phi=None, seed=0, steps=100, batch=32, hidden=100, buf_items=0,
               ablate=None, eval_rows=True, P0=None):
    """Train on tasks in order. Returns dict(A=(T,T) accuracy matrix [row r = after task r], P=final params, ...)."""
    gen = torch.Generator().manual_seed(int(seed))
    P = [p.clone() for p in P0] if P0 is not None else init_net(d_in, n_out, hidden, gen)
    op = Operator(method, P, hp, phi=phi, ablate=ablate)
    T = len(tasks)
    A = np.full((T, T), np.nan)
    bufX, bufY, seen = None, None, 0
    rng = np.random.default_rng([int(seed), 3])
    for k, tk in enumerate(tasks):
        X, Y = tk["X"], tk["Y"]
        n = len(Y)
        for s in range(steps):
            idx = torch.from_numpy(rng.integers(0, n, batch))
            xb, yb = X[idx], Y[idx]
            if method == "er" and bufX is not None and min(seen, buf_items) > 0:
                j = torch.from_numpy(rng.integers(0, min(seen, buf_items), batch))
                xb = torch.cat([xb, bufX[j].float()])
                yb = torch.cat([yb, bufY[j]])
            _, G = loss_grad(P, xb, yb)
            if method == "si":
                op._raw = [g.clone() for g in G]
            op.step(P, G)
            if method == "er" and buf_items > 0:   # reservoir over the stream (one new example per step)
                if bufX is None:
                    bufX = torch.zeros(buf_items, X.shape[1], dtype=torch.float16)
                    bufY = torch.zeros(buf_items, dtype=torch.long)
                for q in range(batch):
                    e = int(idx[q])
                    if seen < buf_items:
                        bufX[seen], bufY[seen] = X[e].half(), Y[e]
                    else:
                        r = int(rng.integers(0, seen + 1))
                        if r < buf_items:
                            bufX[r], bufY[r] = X[e].half(), Y[e]
                    seen += 1
        op.boundary(P)
        if eval_rows:
            for j in range(k + 1):
                A[k, j] = accuracy(P, tasks[j]["Xv"], tasks[j]["Yv"])
    nparam = sum(p.numel() for p in P)
    return {"A": A, "P": P, "n_params": nparam, "state_floats_per_param": op.state_floats_per_param()}


def anytime_acc(A):
    """meta-objective: mean over rows r of the mean accuracy on tasks 0..r (retention + acquisition, no scalar
    is reported as THE result; this is only the ES fitness and the tuning criterion)."""
    T = A.shape[0]
    return float(np.mean([np.nanmean(A[r, :r + 1]) for r in range(T)]))


def fresh_scores(tasks, d_in, n_out, lr, seed=0, steps=100, batch=32, hidden=100):
    out = []
    for k, tk in enumerate(tasks):
        r = run_stream([tk], d_in, n_out, "ft", {"lr": lr}, seed=seed * 1000 + k, steps=steps, batch=batch,
                       hidden=hidden)
        out.append(float(r["A"][0, 0]))
    return out


def equal_bytes_items(n_params, floats_per_param, d_in, item_bytes=None):
    """replay buffer size with the same persistent bytes as `floats_per_param` fp32 values per parameter.
    MNIST items are stored as uint8 pixels (784 B + 1 B label); CLIP items as fp16 (2 B / dim + 1 B label)."""
    b = 4 * floats_per_param * n_params
    if item_bytes is None:
        item_bytes = (d_in + 1) if d_in == 784 else (2 * d_in + 1)
    return int(b // item_bytes)


class Timer:
    def __init__(self):
        self.t0 = time.process_time()

    def __call__(self):
        return time.process_time() - self.t0
