"""Vision learners for the R8 image families (E-B13 Split CIFAR-100, E-B14 long-horizon MNIST, E-B15 CLIP features).

Design (reviews/R8/PLAN.md §6.3, DIRECTIVE Part 7 §16):
  * Inputs stay uint8 end to end. The evaluator sends uint8 rows (clr.evalx.codec carries any numeric dtype), the
    wrapper keeps them as torch.uint8 tensors, and every backbone converts INSIDE its forward (x / 255, then the fixed
    public per-channel normalisation). So every existing algorithm of clr.neural_* (Replay, MIR, DER++, CLEAR-sup,
    EWC, SI, A-GEM, Shrink&Perturb, Joint, FineTune; on the MLP also GPM, OGD, ContinualBackprop, ReDo) runs
    unchanged, and their buffers store 1 byte per pixel (ReservoirBuffer allocates with the input tensor's dtype).
  * Backbones: `ConvNet` (conv3x3 - norm - ReLU - maxpool stages, global average pool, linear head; `macs()`,
    deterministic Kaiming-uniform init with the learner's torch.Generator, function-preserving `widen`) and
    `ImageMLP` (clr.neural_base.MLP with the uint8 conversion in front, so MLP-only algorithms keep working).
    Normalisation default "gn" (GroupNorm with a FIXED group size): per-sample, no running statistics, so per-sample
    functional calls (EWC Fisher via vmap, MIR's virtual step) are well defined, predictions are batch-invariant, and
    widening adds whole groups without changing the old ones. "bn" (BatchNorm2d) is available; its running
    statistics follow the most recent task (a known class-incremental confound) and it is not usable with the
    vmap-based EWC Fisher.
  * New arms: GDumb, LwF, L2-init (alone and with replay), replay combined with each plasticity method
    (ContinualBackprop / ReDo on the MLP, Shrink&Perturb, L2-init), and two expandable baselines (DIRECTIVE Part 7
    §16.1): progressive columns with lateral connections (`prog`, a new column per task, old columns frozen;
    task-agnostic read-out, with or without a replay buffer that calibrates the newest column over all classes) and
    a dynamically widened network trained with replay (`widen_replay`, function-preserving widening at task
    boundaries).
  * `build(public_spec, key, seed, **kw)` is the evalx learner factory ("clr.vision:build"). Image geometry is a
    learner kwarg (`x_shape=[3, 32, 32]`), as R6/R7 passed `x_layout`; public_spec carries in_dim / out_dim / kind
    only. Keys "ranpac", "ncm" build the exact heads of clr.analytic (E-B15 features).

Byte accounting: every persistent array is in `state_dict()` (weights, optimiser state, buffers at their stored
dtype, snapshots, masks); the evaluator measures the serialised state (clr.evalx.accounting). The L2-init anchor
theta_0 is REGENERATED from the seed and verified by a content hash at load time, and declared as
`regenerable_bytes` (E-B12 "strict" frontier counts it).
"""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .neural_base import MLP, NeuralLearner, ReservoirBuffer, feature_diagnostics, n_params, set_threads

CIFAR_MEAN, CIFAR_STD = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)


def _default_norm_stats(x_shape: Sequence[int]):
    c = int(x_shape[0]) if len(x_shape) == 3 else 1
    return (CIFAR_MEAN, CIFAR_STD) if c == 3 else (MNIST_MEAN * c, MNIST_STD * c)


def to_input_tensor(x, dtype: torch.dtype) -> torch.Tensor:
    """Integer (image) inputs stay integer tensors (1 byte / pixel in every buffer); others use the learner dtype."""
    a = np.asarray(x)
    if a.dtype.kind in "ub":
        return torch.tensor(np.ascontiguousarray(a))
    if a.dtype.kind == "i":
        return torch.tensor(np.ascontiguousarray(a, dtype=np.int64))
    return torch.as_tensor(a, dtype=dtype)


class Preproc(nn.Module):
    """x (n, prod(x_shape)) of raw pixel values (any dtype) -> float (n, *x_shape): x / 255, then (x - mean) / std
    per channel. Constants are fixed public preprocessing, not learned and not persisted."""

    def __init__(self, x_shape: Sequence[int], mean=None, std=None, normalize: bool = True,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.x_shape = tuple(int(s) for s in x_shape)
        m, s = _default_norm_stats(self.x_shape)
        m, s = (mean or m), (std or s)
        c = self.x_shape[0] if len(self.x_shape) == 3 else 1
        shp = (1, c, 1, 1) if len(self.x_shape) == 3 else (1, 1)
        self._dtype = dtype
        self._mean = torch.tensor(m[:c] if len(self.x_shape) == 3 else m[:1], dtype=dtype).reshape(shp)
        self._std = torch.tensor(s[:c] if len(self.x_shape) == 3 else s[:1], dtype=dtype).reshape(shp)
        self.normalize = bool(normalize)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.to(self._dtype) / 255.0
        h = h.reshape(len(x), *self.x_shape)
        if self.normalize:
            h = (h - self._mean) / self._std
        return h


# =====================================================================================================================
# Backbones
# =====================================================================================================================
def _norm(kind: str, c: int, group_size: int, dtype) -> nn.Module:
    if kind == "gn":
        g = max(1, c // group_size)
        if c % g:
            raise ValueError(f"width {c} not divisible into groups of {group_size}")
        return nn.GroupNorm(g, c, dtype=dtype)
    if kind == "bn":
        return nn.BatchNorm2d(c, dtype=dtype)
    if kind == "none":
        return nn.Identity()
    raise ValueError(kind)


class ConvNet(nn.Module):
    """Stages s = 0..S-1: [conv3x3(c_{s-1} -> w_s, pad 1) - norm - ReLU] x convs_per_stage - maxpool 2; then global
    average pool and a linear head. Kaiming-uniform init (bound = sqrt(2) * sqrt(3 / fan_in), head sqrt(3 / fan_in),
    the clr.neural_base convention), conv biases only without normalisation, norm affine = (1, 0)."""

    def __init__(self, x_shape: Sequence[int], widths: Sequence[int], out_dim: int, norm: str = "gn",
                 group_size: int = 8, convs_per_stage: int = 1, normalize: bool = True,
                 dtype: torch.dtype = torch.float32, gen: Optional[torch.Generator] = None):
        super().__init__()
        self.x_shape = tuple(int(s) for s in x_shape)
        if len(self.x_shape) != 3:
            raise ValueError("ConvNet needs x_shape = [C, H, W]")
        self.widths = [int(w) for w in widths]
        self.out_dim, self.norm_kind, self.group_size = int(out_dim), norm, int(group_size)
        self.convs_per_stage, self.dtype = int(convs_per_stage), dtype
        self.pre = Preproc(self.x_shape, normalize=normalize, dtype=dtype)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        cin = self.x_shape[0]
        for w in self.widths:
            for _ in range(self.convs_per_stage):
                self.convs.append(nn.Conv2d(cin, w, 3, padding=1, bias=(norm == "none"), dtype=dtype))
                self.norms.append(_norm(norm, w, self.group_size, dtype))
                cin = w
        self.head = nn.Linear(cin, self.out_dim, dtype=dtype)
        self.reset_parameters(gen)

    # -- structure ----------------------------------------------------------------------------------------------------
    def _stage_of(self, i: int) -> int:
        return i // self.convs_per_stage

    @torch.no_grad()
    def reset_parameters(self, gen: Optional[torch.Generator] = None) -> None:
        g = math.sqrt(2.0)
        for C in self.convs:
            b = g * math.sqrt(3.0 / (C.in_channels * 9))
            C.weight.copy_(torch.empty_like(C.weight).uniform_(-b, b, generator=gen))
            if C.bias is not None:
                C.bias.zero_()
        for N in self.norms:
            if isinstance(N, (nn.GroupNorm, nn.BatchNorm2d)):
                N.weight.fill_(1.0)
                N.bias.zero_()
                if isinstance(N, nn.BatchNorm2d):
                    N.reset_running_stats()
        b = math.sqrt(3.0 / self.head.in_features)
        self.head.weight.copy_(torch.empty_like(self.head.weight).uniform_(-b, b, generator=gen))
        self.head.bias.zero_()

    def trunk(self, x: torch.Tensor, collect: bool = False):
        h = self.pre(x)
        stages = []
        for i, (C, N) in enumerate(zip(self.convs, self.norms)):
            h = F.relu(N(C(h)))
            if (i + 1) % self.convs_per_stage == 0:
                h = F.max_pool2d(h, 2)
                if collect:
                    stages.append(h)
        return h, stages

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)[0].mean(dim=(2, 3))

    def forward(self, x: torch.Tensor, collect: bool = False):
        h, stages = self.trunk(x, collect)
        f = h.mean(dim=(2, 3))
        out = self.head(f)
        if collect:
            return out, [s.mean(dim=(2, 3)) for s in stages]
        return out

    def macs(self) -> int:
        H, W = self.x_shape[1], self.x_shape[2]
        tot = 0
        for i, C in enumerate(self.convs):
            tot += H * W * C.in_channels * C.out_channels * 9
            if (i + 1) % self.convs_per_stage == 0:
                H, W = H // 2, W // 2
        return int(tot + self.head.in_features * self.head.out_features)

    # -- function-preserving widening ---------------------------------------------------------------------------------
    @torch.no_grad()
    def widen(self, new_widths: Sequence[int], gen: Optional[torch.Generator] = None) -> dict:
        """Return a mapping old_param -> (new_param, slices) after widening every stage to `new_widths` (each >= the
        old width, multiple of group_size). New output channels get fresh incoming filters; their connections INTO old
        channels and their head columns are zero, and old channels keep their own GroupNorm groups, so the network
        function is unchanged (tested). With BatchNorm the old channels keep their running statistics and the new
        channels start from fresh ones."""
        new_widths = [int(w) for w in new_widths]
        if len(new_widths) != len(self.widths) or any(n < o for n, o in zip(new_widths, self.widths)):
            raise ValueError(f"cannot widen {self.widths} -> {new_widths}")
        mapping = {}
        cin_old, cin_new = self.x_shape[0], self.x_shape[0]
        g = math.sqrt(2.0)
        for i, (C, N) in enumerate(zip(list(self.convs), list(self.norms))):
            s = self._stage_of(i)
            wo, wn = C.out_channels, new_widths[s]
            C2 = nn.Conv2d(cin_new, wn, 3, padding=1, bias=C.bias is not None, dtype=self.dtype)
            b = g * math.sqrt(3.0 / (cin_new * 9))
            C2.weight.copy_(torch.empty_like(C2.weight).uniform_(-b, b, generator=gen))
            C2.weight[:wo, cin_old:] = 0.0                       # old channels never read new channels
            C2.weight[:wo, :cin_old] = C.weight
            mapping[C.weight] = (C2.weight, (slice(0, wo), slice(0, cin_old)))
            if C.bias is not None:
                C2.bias.zero_()
                C2.bias[:wo] = C.bias
                mapping[C.bias] = (C2.bias, (slice(0, wo),))
            N2 = _norm(self.norm_kind, wn, self.group_size, self.dtype)
            if isinstance(N2, (nn.GroupNorm, nn.BatchNorm2d)):
                N2.weight.fill_(1.0)
                N2.bias.zero_()
                N2.weight[:wo] = N.weight
                N2.bias[:wo] = N.bias
                mapping[N.weight] = (N2.weight, (slice(0, wo),))
                mapping[N.bias] = (N2.bias, (slice(0, wo),))
                if isinstance(N2, nn.BatchNorm2d):
                    N2.running_mean[:wo] = N.running_mean
                    N2.running_var[:wo] = N.running_var
                    N2.num_batches_tracked.copy_(N.num_batches_tracked)
            self.convs[i], self.norms[i] = C2, N2
            cin_old, cin_new = wo, wn
        H2 = nn.Linear(cin_new, self.out_dim, dtype=self.dtype)
        H2.weight.zero_()
        H2.weight[:, :cin_old] = self.head.weight
        H2.bias.copy_(self.head.bias)
        mapping[self.head.weight] = (H2.weight, (slice(None), slice(0, cin_old)))
        mapping[self.head.bias] = (H2.bias, (slice(None),))
        self.head = H2
        self.widths = new_widths
        return mapping


class ImageMLP(MLP):
    """clr.neural_base.MLP with the uint8 -> normalised float conversion in front (flat input). GPM / OGD /
    ContinualBackprop / ReDo / diagnostics see the normalised input as layer 0's input."""

    def __init__(self, in_dim: int, hidden: Sequence[int], out_dim: int, activation: str = "relu",
                 normalize: bool = True, dtype: torch.dtype = torch.float32, gen: Optional[torch.Generator] = None):
        super().__init__(in_dim, hidden, out_dim, activation, dtype=dtype, gen=gen)
        self.pre = Preproc((int(in_dim),), normalize=normalize, dtype=dtype)

    def forward(self, x: torch.Tensor, collect: bool = False):
        return super().forward(self.pre(x), collect)


# =====================================================================================================================
# Wrapper: any clr.neural learner on images
# =====================================================================================================================
class VisionMixin:
    """Mix in BEFORE a clr.neural learner class. Adds arch / x_shape / widths / norm kwargs, keeps integer inputs
    as integer tensors, builds ConvNet or ImageMLP, and extends config / diagnostics."""

    def __init__(self, in_dim, out_dim, kind="classification", *, x_shape: Optional[Sequence[int]] = None,
                 arch: str = "cnn", widths: Sequence[int] = (40, 80, 160), norm: str = "gn", group_size: int = 8,
                 convs_per_stage: int = 1, normalize: bool = True, **kw):
        self.x_shape = tuple(int(s) for s in (x_shape or (in_dim,)))
        if int(np.prod(self.x_shape)) != int(in_dim):
            raise ValueError(f"x_shape {self.x_shape} does not match in_dim {in_dim}")
        assert arch in ("cnn", "mlp")
        self.arch, self.widths = arch, tuple(int(w) for w in widths)
        self.norm, self.group_size, self.convs_per_stage = norm, int(group_size), int(convs_per_stage)
        self.normalize = bool(normalize)
        super().__init__(in_dim, out_dim, kind, **kw)

    def _new_net(self, gen: Optional[torch.Generator]) -> nn.Module:
        if self.arch == "cnn":
            return ConvNet(self.x_shape, self.widths, self.out_dim, self.norm, self.group_size, self.convs_per_stage,
                           self.normalize, self.dtype, gen)
        return ImageMLP(self.in_dim, self.hidden, self.out_dim, self.activation, self.normalize, self.dtype, gen)

    def _build_net(self) -> nn.Module:
        return self._new_net(self.gen)

    def _tensors(self, x, y=None):
        X = to_input_tensor(x, self.dtype)
        if y is None:
            return X
        if self.kind == "classification":
            Y = torch.as_tensor(np.asarray(y).astype(np.int64))
        else:
            Y = torch.as_tensor(np.asarray(y, dtype=np.float64).reshape(len(X), -1), dtype=self.dtype)
        return X, Y

    def config(self) -> dict:
        return {**super().config(), "x_shape": list(self.x_shape), "arch": self.arch, "widths": list(self.widths),
                "norm": self.norm, "group_size": self.group_size, "convs_per_stage": self.convs_per_stage,
                "normalize": self.normalize}

    # diagnostics on the CNN: per-stage pooled features (dormant / dead fraction, effective rank)
    def _diag_features(self, X):
        if isinstance(self.net, ConvNet):
            self.net.eval()
            _, hs = self.net(X, collect=True)
            return [(hs, [C.weight for C in self.net.convs] + [self.net.head.weight])]
        return super()._diag_features(X)

    def resources(self) -> dict:
        r = super().resources()
        r["arch"] = self.arch
        r["macs_per_query"] = int(self._macs())
        return r

    def _macs(self) -> int:
        return int(self.net.macs()) if hasattr(self.net, "macs") else n_params(self.net)


# =====================================================================================================================
# Replay as a mixin (for combinations with plasticity methods)
# =====================================================================================================================
class ReplayAug:
    """Experience replay with a reservoir buffer as a MIXIN (same semantics as clr.neural_replay.Replay: each step
    trains on the incoming batch + `replay_batch` uniform buffer samples, the batch is inserted after the update).
    Place it first in the bases so it wraps the partner's loss (e.g. ContinualBackprop sees the joint batch)."""

    def __init__(self, in_dim, out_dim, kind="classification", budget: int = 200, replay_batch: int = 0, **kw):
        self.budget, self.replay_batch = int(budget), int(replay_batch)
        self.buffer = ReservoirBuffer(self.budget, dedupe=False)
        self._rows = 0
        super().__init__(in_dim, out_dim, kind, **kw)

    def _loss(self, X, Y, task_id):
        idx = self.buffer.sample_idx(self.replay_batch or len(X), self.rng)
        if len(idx):
            X = torch.cat([X, self.buffer.x[idx]])
            Y = torch.cat([Y, self.buffer.y[idx]])
        self._rows = len(X)
        return super()._loss(X, Y, task_id)

    def _batch_rows(self, X) -> int:
        return self._rows

    def _after_batch(self, X, Y, task_id):
        super()._after_batch(X, Y, task_id)
        self.buffer.add(X, Y, self.rng, task=self.n_boundaries)

    def stored_samples(self) -> int:
        return self.buffer.size

    def _extra_state(self) -> dict:
        return {**super()._extra_state(), "buffer": self.buffer.state()}

    def _load_extra(self, d):
        super()._load_extra(d)
        self.buffer.load(d["buffer"])

    def config(self) -> dict:
        return {**super().config(), "budget": self.budget, "replay_batch": self.replay_batch}


# =====================================================================================================================
# L2-init (Kumar et al. 2023, "Maintaining plasticity in continual learning via regenerative regularization")
# =====================================================================================================================
def _params_digest(ps: Sequence[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for p in ps:
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()[:32]


class L2InitMixin:
    """Adds l2init_lam * ||theta - theta_0||^2 to the loss (gradient added analytically: 2 lam (theta - theta_0)),
    theta_0 = the network's own initialisation. theta_0 is regenerated from the seed (a fresh generator seeded like
    the learner's draws the identical initial network) and checked against the digest stored in the state at load
    time; its bytes are declared as `regenerable_bytes`. Fixed-architecture learners only."""

    def __init__(self, *a, l2init_lam: float = 1e-2, **kw):
        self.l2init_lam = float(l2init_lam)
        super().__init__(*a, **kw)
        self._theta0 = [p.detach().clone() for p in self._init_net().parameters()]
        self._theta0_digest = _params_digest(self._theta0)

    def _init_net(self) -> nn.Module:
        return self._new_net(torch.Generator().manual_seed(self.seed)) if hasattr(self, "_new_net") else \
            MLP(self.in_dim, self.hidden, self.out_dim, self.activation, dtype=self.dtype,
                gen=torch.Generator().manual_seed(self.seed))

    def _grad_hook(self, task_id):
        super()._grad_hook(task_id)
        if self.l2init_lam <= 0:
            return
        for p, p0 in zip(self.net.parameters(), self._theta0):
            if p.requires_grad and p.grad is not None:
                p.grad.add_(p.detach() - p0, alpha=2.0 * self.l2init_lam)

    def _extra_state(self) -> dict:
        return {**super()._extra_state(), "theta0_digest": self._theta0_digest}

    def _load_extra(self, d):
        super()._load_extra(d)
        if str(d["theta0_digest"]) != self._theta0_digest:
            raise RuntimeError("L2-init anchor regenerated with a different digest: refusing to load")

    def resources(self) -> dict:
        r = super().resources()
        r["regenerable_bytes"] = int(sum(p.numel() * p.element_size() for p in self._theta0))
        return r

    def config(self) -> dict:
        return {**super().config(), "l2init_lam": self.l2init_lam}


# =====================================================================================================================
# GDumb (Prabhu, Torr & Dokania, ECCV 2020)
# =====================================================================================================================
class GDumb(NeuralLearner):
    """Greedy class-balanced sampler + a network retrained FROM SCRATCH on the memory only. Sampler (paper Alg. 1 and
    the official code [CODE drimpossible/GDumb/src/class_balanced_sampler]): while the memory has room every sample
    is stored; when full, a sample of class y is stored only if count[y] < capacity / n_seen_classes, replacing a
    random sample of the currently largest class. Training: at every task boundary (every `retrain_every`-th; under
    task-free use pseudo_boundary_every) the network is re-initialised (fresh draw from the shared init distribution
    with the learner's generator) and trained for `epochs` passes over the memory with mini-batches of `train_batch`,
    SGD(momentum) with cosine learning-rate decay from lr to lr * lr_min_frac. Nothing is trained on the stream
    itself. Deviations from the paper: no CutMix, no SGDR warm restarts (one cosine cycle), fixed epochs."""

    def __init__(self, in_dim, out_dim, kind="classification", budget: int = 500, epochs: int = 10,
                 train_batch: int = 32, retrain_every: int = 1, lr_min_frac: float = 0.01, name=None, **kw):
        assert kind == "classification"
        self.budget, self.epochs, self.train_batch = int(budget), int(epochs), int(train_batch)
        self.retrain_every, self.lr_min_frac = int(retrain_every), float(lr_min_frac)
        self.mx: Optional[torch.Tensor] = None
        self.my: Optional[torch.Tensor] = None
        self.count = np.zeros(int(out_dim), np.int64)
        self.size = 0
        self.n_retrains = 0
        super().__init__(in_dim, out_dim, kind, name=name or f"gdumb[M={budget},e={epochs}]", **kw)

    def _is_frozen(self) -> bool:
        return True

    def _after_batch(self, X, Y, task_id):
        if self.budget <= 0:
            return
        if self.mx is None:
            self.mx = torch.zeros((self.budget, *X.shape[1:]), dtype=X.dtype)
            self.my = torch.zeros(self.budget, dtype=Y.dtype)
        for i in range(len(X)):
            y = int(Y[i])
            if self.size < self.budget:
                j = self.size
                self.size += 1
            else:
                seen = int((self.count > 0).sum()) + (0 if self.count[y] > 0 else 1)
                if self.count[y] >= self.budget / max(seen, 1):
                    continue
                big = int(np.argmax(self.count))
                cand = np.flatnonzero(self.my[:self.size].numpy() == big)
                j = int(cand[int(self.rng.integers(0, len(cand)))])
                self.count[big] -= 1
            self.mx[j] = X[i]
            self.my[j] = Y[i]
            self.count[y] += 1

    def _consolidate(self, task_id):
        if self.size == 0 or (self.n_boundaries + 1) % self.retrain_every:
            return
        self.net.reset_parameters(self.gen)
        self.opt = self._make_opt()
        X, Y = self.mx[:self.size], self.my[:self.size]
        n_b = math.ceil(self.size / self.train_batch)
        total = max(1, self.epochs * n_b)
        k = 0
        for _ in range(self.epochs):
            order = self.rng.permutation(self.size)
            for s in range(0, self.size, self.train_batch):
                lr = self.lr * (self.lr_min_frac + (1 - self.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * k / total)))
                for g in self.opt.param_groups:
                    g["lr"] = lr
                idx = torch.as_tensor(order[s:s + self.train_batch])
                self._step(X[idx], Y[idx], None)
                k += 1
        for g in self.opt.param_groups:
            g["lr"] = self.lr
        self.n_retrains += 1

    def stored_samples(self) -> int:
        return self.size

    def _extra_state(self) -> dict:
        return {"mx": self.mx, "my": self.my, "count": self.count, "size": self.size, "n_retrains": self.n_retrains}

    def _load_extra(self, d):
        self.mx, self.my = d["mx"], d["my"]
        self.count = np.asarray(d["count"], np.int64).copy()
        self.size, self.n_retrains = int(d["size"]), int(d["n_retrains"])

    def config(self) -> dict:
        return {**super().config(), "budget": self.budget, "epochs": self.epochs, "train_batch": self.train_batch,
                "retrain_every": self.retrain_every, "lr_min_frac": self.lr_min_frac}

    def notes(self) -> str:
        return f"class-balanced memory of {self.budget} raw samples; network retrained from scratch on it"


# =====================================================================================================================
# LwF (Li & Hoiem, ECCV 2016), class-incremental form
# =====================================================================================================================
class LwF(NeuralLearner):
    """Learning without Forgetting, class-incremental form (as in mammoth's lwf and van de Ven et al. 2022): at each
    boundary the network is snapshotted (frozen copy, persisted) together with the set of classes seen so far.
    Loss = CE over the classes seen so far (logits of never-seen classes masked out) + alpha * T^2 *
    KL(softmax(old(x)[old] / T) || softmax(f(x)[old] / T)) on the incoming batch, old = classes seen before the last
    boundary. No stored samples. Regression: alpha * MSE(f(x), old(x))."""

    def __init__(self, in_dim, out_dim, kind="classification", alpha: float = 1.0, T: float = 2.0, name=None, **kw):
        self.alpha, self.T = float(alpha), float(T)
        self.old: Optional[nn.Module] = None
        self.seen = torch.zeros(int(out_dim), dtype=torch.bool)
        self.old_seen = torch.zeros(int(out_dim), dtype=torch.bool)
        super().__init__(in_dim, out_dim, kind, name=name or f"lwf[a={alpha:g},T={T:g}]", **kw)

    def _before_batch(self, X, Y, task_id):
        if self.kind == "classification":
            self.seen[Y] = True

    def _loss(self, X, Y, task_id):
        out = self._forward(X, task_id)
        if self.kind != "classification":
            loss = self._data_loss(out, Y)
            if self.old is not None:
                with torch.no_grad():
                    o = self.old(X)
                loss = loss + self.alpha * F.mse_loss(out, o)
            return loss
        masked = out.masked_fill(~self.seen, -1e9)
        loss = F.cross_entropy(masked, Y)
        if self.old is not None and bool(self.old_seen.any()):
            with torch.no_grad():
                o = self.old(X)[:, self.old_seen]
            q = F.log_softmax(out[:, self.old_seen] / self.T, 1)
            p = F.softmax(o / self.T, 1)
            loss = loss + self.alpha * self.T ** 2 * F.kl_div(q, p, reduction="batchmean")
            self.train_flops += 2.0 * self._fwd_flops() * len(X)
        return loss

    def _predict_tensor(self, X, task_id):
        out = self._forward(X, task_id)
        if self.kind == "classification" and bool(self.seen.any()):
            out = out.masked_fill(~self.seen, -1e4)          # never-seen classes were never trained (masked CE)
        return out

    def _consolidate(self, task_id):
        self.old = copy.deepcopy(self.net).eval()
        for p in self.old.parameters():
            p.requires_grad_(False)
        self.old_seen = self.seen.clone()

    def _extra_state(self) -> dict:
        return {"old": None if self.old is None else self.old.state_dict(), "seen": self.seen,
                "old_seen": self.old_seen}

    def _load_extra(self, d):
        self.seen, self.old_seen = d["seen"].bool(), d["old_seen"].bool()
        if d["old"] is not None:
            self.old = copy.deepcopy(self.net).eval()
            self.old.load_state_dict(d["old"])
            for p in self.old.parameters():
                p.requires_grad_(False)
        else:
            self.old = None

    def config(self) -> dict:
        return {**super().config(), "alpha": self.alpha, "T": self.T}

    def notes(self) -> str:
        return "persists one frozen snapshot of the network (distillation teacher); no stored samples"


# =====================================================================================================================
# Expandable baseline 1: progressive columns with lateral connections (Rusu et al. 2016), task-agnostic read-out
# =====================================================================================================================
class ProgColumn(nn.Module):
    """One column: ConvNet-like stages; stage s >= 1 additionally receives a 1x1-conv lateral from the concatenated
    stage-(s-1) outputs of all previous columns (added before the norm), and the head receives a linear lateral from
    their pooled features. Deviation from Rusu et al.: linear laterals (no non-linear adapters)."""

    def __init__(self, x_shape, widths, out_dim, prev_widths: list, norm, group_size, dtype, gen):
        super().__init__()
        self.widths = [int(w) for w in widths]
        self.convs, self.norms, self.lat = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        cin = int(x_shape[0])
        g = math.sqrt(2.0)
        with torch.no_grad():
            for s, w in enumerate(self.widths):
                C = nn.Conv2d(cin, w, 3, padding=1, bias=(norm == "none"), dtype=dtype)
                b = g * math.sqrt(3.0 / (cin * 9))
                C.weight.copy_(torch.empty_like(C.weight).uniform_(-b, b, generator=gen))
                if C.bias is not None:
                    C.bias.zero_()
                self.convs.append(C)
                N = _norm(norm, w, group_size, dtype)
                self.norms.append(N)
                pin = sum(pw[s - 1] for pw in prev_widths) if s >= 1 else 0
                if pin:
                    U = nn.Conv2d(pin, w, 1, bias=False, dtype=dtype)
                    b = g * math.sqrt(3.0 / pin)
                    U.weight.copy_(torch.empty_like(U.weight).uniform_(-b, b, generator=gen))
                    self.lat.append(U)
                else:
                    self.lat.append(nn.Identity())
                cin = w
            self.head = nn.Linear(cin, out_dim, dtype=dtype)
            b = math.sqrt(3.0 / cin)
            self.head.weight.copy_(torch.empty_like(self.head.weight).uniform_(-b, b, generator=gen))
            self.head.bias.zero_()
            pin = sum(pw[-1] for pw in prev_widths)
            self.head_lat = nn.Linear(pin, out_dim, bias=False, dtype=dtype) if pin else None
            if self.head_lat is not None:
                self.head_lat.weight.zero_()
        self._hw = None

    def forward(self, h0: torch.Tensor, prev: list):
        """h0: preprocessed input; prev[j] = list of stage outputs of column j. Returns (logits, own stage outputs)."""
        h, outs = h0, []
        for s, (C, N, U) in enumerate(zip(self.convs, self.norms, self.lat)):
            z = C(h)
            if s >= 1 and prev:
                z = z + U(torch.cat([p[s - 1] for p in prev], 1))
            h = F.max_pool2d(F.relu(N(z)), 2)
            outs.append(h)
        f = h.mean(dim=(2, 3))
        out = self.head(f)
        if self.head_lat is not None and prev:
            out = out + self.head_lat(torch.cat([p[-1].mean(dim=(2, 3)) for p in prev], 1))
        return out, outs

    def macs(self, x_shape) -> int:
        H, W = x_shape[1], x_shape[2]
        tot = 0
        for C, U in zip(self.convs, self.lat):
            tot += H * W * C.in_channels * C.out_channels * 9
            if isinstance(U, nn.Conv2d):
                tot += H * W * U.in_channels * U.out_channels
            H, W = H // 2, W // 2
        tot += self.head.in_features * self.head.out_features
        if self.head_lat is not None:
            tot += self.head_lat.in_features * self.head_lat.out_features
        return int(tot)


class ProgNet(nn.Module):
    def __init__(self, x_shape, col_widths, out_dim, norm, group_size, normalize, dtype, gen):
        super().__init__()
        self.x_shape, self.col_widths, self.out_dim = tuple(x_shape), [int(w) for w in col_widths], int(out_dim)
        self.norm_kind, self.group_size, self.dtype = norm, int(group_size), dtype
        self.pre = Preproc(self.x_shape, normalize=normalize, dtype=dtype)
        self.cols = nn.ModuleList()
        self.add_column(gen)

    def add_column(self, gen) -> None:
        prev = [c.widths for c in self.cols]
        self.cols.append(ProgColumn(self.x_shape, self.col_widths, self.out_dim, prev, self.norm_kind,
                                    self.group_size, self.dtype, gen))

    def run(self, x: torch.Tensor, upto: Optional[int] = None):
        h0 = self.pre(x)
        k = len(self.cols) - 1 if upto is None else upto
        prev: list = []
        logits = []
        for j in range(k + 1):
            if j < len(self.cols) - 1:
                with torch.no_grad():
                    o, hs = self.cols[j](h0, prev)
            else:
                o, hs = self.cols[j](h0, prev)
            logits.append(o)
            prev.append(hs)
        return logits, prev

    def forward(self, x: torch.Tensor):
        return self.run(x)[0][-1]

    def macs(self) -> int:
        return int(sum(c.macs(self.x_shape) for c in self.cols))

    @torch.no_grad()
    def reset_parameters(self, gen=None) -> None:  # pragma: no cover - not used (columns are never re-drawn)
        raise RuntimeError("ProgNet columns are not re-initialised")


class ProgColumns(VisionMixin, NeuralLearner):
    """Progressive columns (Rusu et al. 2016) for class-incremental images WITHOUT task identity at test.
    A new column is created lazily at the first batch after each boundary; all earlier columns are frozen
    (requires_grad False, excluded from the optimiser -> bit-identical, verifiable). Each class is OWNED by the column
    that was training when the class first appeared (public labels).
      replay_budget = 0 ("per-column heads"): the training column's CE is restricted to the classes of its own segment
        (seen since its creation); prediction: logit[c] = logit of class c from its owner column, never-seen classes
        get -1e4. Old columns' logits are bit-identical forever; cross-column calibration is the weak point.
      replay_budget > 0 ("prog + replay"): a reservoir buffer of raw samples; the training column is trained with CE
        over ALL classes seen so far on incoming + replayed samples (laterals give it every old column's features);
        prediction = the newest column's logits (never-seen classes -1e4).
    The task-incremental read-out (argmax inside the true task's classes) is computed offline from the stored outputs
    as a diagnostic, never by the learner."""

    def __init__(self, in_dim, out_dim, kind="classification", col_widths: Sequence[int] = (16, 32, 64),
                 replay_budget: int = 0, replay_batch: int = 0, name=None, **kw):
        assert kind == "classification"
        self.col_widths = tuple(int(w) for w in col_widths)
        self.replay_budget, self.replay_batch = int(replay_budget), int(replay_batch)
        self.buffer = ReservoirBuffer(self.replay_budget, dedupe=False)
        self.owner = torch.full((int(out_dim),), -1, dtype=torch.long)
        self.pending_new = False
        self._rows = 0
        kw.setdefault("arch", "cnn")
        super().__init__(in_dim, out_dim, kind, name=name or f"prog[{list(col_widths)},M={replay_budget}]", **kw)

    def _new_net(self, gen):
        return ProgNet(self.x_shape, self.col_widths, self.out_dim, self.norm, self.group_size, self.normalize,
                       self.dtype, gen)

    def _trainable(self):
        return [p for p in self.net.cols[-1].parameters() if p.requires_grad]

    def _add_column(self) -> None:
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.add_column(self.gen)
        self.opt = self._make_opt()

    def _before_batch(self, X, Y, task_id):
        if self.pending_new:
            self._add_column()
            self.pending_new = False
        k = len(self.net.cols) - 1
        new = Y[self.owner[Y] < 0]
        if len(new):
            self.owner[new] = k

    def _loss(self, X, Y, task_id):
        k = len(self.net.cols) - 1
        if self.replay_budget > 0:
            idx = self.buffer.sample_idx(self.replay_batch or len(X), self.rng)
            if len(idx):
                X = torch.cat([X, self.buffer.x[idx]])
                Y = torch.cat([Y, self.buffer.y[idx]])
            mask = self.owner >= 0
        else:
            mask = self.owner == k
        self._rows = len(X)
        out = self.net(X)
        return F.cross_entropy(out.masked_fill(~mask, -1e9), Y)

    def _batch_rows(self, X) -> int:
        return self._rows

    def _after_batch(self, X, Y, task_id):
        if self.replay_budget > 0:
            self.buffer.add(X, Y, self.rng, task=self.n_boundaries)

    def _consolidate(self, task_id):
        self.pending_new = True

    def _predict_tensor(self, X, task_id):
        logits, _ = self.net.run(X)
        if self.replay_budget > 0:
            out = logits[-1].clone()
        else:
            out = torch.full_like(logits[-1], -1e4)
            for j, o in enumerate(logits):
                m = self.owner == j
                out[:, m] = o[:, m]
        return out.masked_fill(self.owner < 0, -1e4)

    def _forward(self, X, task_id=None):
        return self.net(X)

    def stored_samples(self) -> int:
        return self.buffer.size

    def n_params_active(self) -> int:
        return n_params(self.net)

    def _macs(self) -> int:
        return self.net.macs()

    def _fwd_flops(self) -> float:
        return 2.0 * self.net.macs()

    def _diag_features(self, X):
        return []

    def _extra_state(self) -> dict:
        return {"n_cols": len(self.net.cols), "owner": self.owner, "pending_new": self.pending_new,
                "buffer": self.buffer.state()}

    def _restore_structure(self, extra):
        while len(self.net.cols) < int(extra["n_cols"]):
            self._add_column()

    def _load_extra(self, d):
        self.owner = d["owner"].long()
        self.pending_new = bool(d["pending_new"])
        self.buffer.load(d["buffer"])

    def config(self) -> dict:
        return {**super().config(), "col_widths": list(self.col_widths), "replay_budget": self.replay_budget,
                "replay_batch": self.replay_batch}

    def notes(self) -> str:
        return (f"{len(self.net.cols)} frozen-or-training columns, {n_params(self.net)} params; "
                f"{'newest column over all classes with replay' if self.replay_budget else 'per-column class heads'}")


# =====================================================================================================================
# Expandable baseline 2: dynamically widened network trained with replay
# =====================================================================================================================
def _transplant_opt_state(old_opt, new_opt, mapping: dict, old_params: list, new_params: list) -> None:
    """Copy per-parameter optimiser state (momentum / Adam moments, step) of the old parameters into the matching
    slices of the widened parameters; new entries start at zero."""
    for po, pn in zip(old_params, new_params):
        st = old_opt.state.get(po)
        if not st:
            continue
        target, sl = mapping[po] if po in mapping else (pn, tuple(slice(None) for _ in po.shape))
        ns = {}
        for k, v in st.items():
            if isinstance(v, torch.Tensor) and v.shape == po.shape:
                z = torch.zeros_like(pn)
                z[sl] = v
                ns[k] = z
            else:
                ns[k] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        new_opt.state[pn] = ns


class WidenReplay(ReplayAug, VisionMixin, NeuralLearner):
    """Reservoir replay on a ConvNet that is WIDENED at task boundaries: every `widen_every`-th boundary each stage
    grows by `widen_add[s]` channels (capped at `max_widths`), function-preservingly (ConvNet.widen: new channels get
    fresh incoming filters, zero connections into old channels and zero head columns), and the optimiser state is
    transplanted. All parameters stay trainable. Bytes and parameters grow; the evaluator measures them per row."""

    def __init__(self, in_dim, out_dim, kind="classification", widen_every: int = 1,
                 widen_add: Sequence[int] = (8, 16, 32), max_widths: Optional[Sequence[int]] = None, name=None, **kw):
        self.widen_every = int(widen_every)
        self.widen_add = tuple(int(a) for a in widen_add)
        self.max_widths = tuple(int(m) for m in max_widths) if max_widths else None
        self.n_widen = 0
        self.pending_widen = False
        kw.setdefault("arch", "cnn")
        if kw["arch"] != "cnn":
            raise ValueError("WidenReplay is implemented for the ConvNet backbone")
        super().__init__(in_dim, out_dim, kind, name=name or f"widen-replay[M={kw.get('budget', 200)}]", **kw)

    def _target_widths(self, n: int) -> list:
        w = [b + n * a for b, a in zip(self.widths, self.widen_add)]
        if self.max_widths:
            w = [min(x, m) for x, m in zip(w, self.max_widths)]
        return w

    def _widen_to(self, widths, with_opt: bool) -> None:
        old_params = list(self.net.parameters())
        mapping = self.net.widen(widths, self.gen)
        new_params = list(self.net.parameters())
        old_opt = self.opt
        self.opt = self._make_opt()
        if with_opt:
            _transplant_opt_state(old_opt, self.opt, mapping, old_params, new_params)

    def _consolidate(self, task_id):
        super()._consolidate(task_id)
        if (self.n_boundaries + 1) % self.widen_every == 0:
            self.pending_widen = True                  # applied lazily at the next task's first batch (no growth
                                                       # after the last task)

    def _before_batch(self, X, Y, task_id):
        super()._before_batch(X, Y, task_id)
        if self.pending_widen:
            self.pending_widen = False
            w = self._target_widths(self.n_widen + 1)
            if w != self.net.widths:
                self._widen_to(w, with_opt=True)
                self.n_widen += 1

    def _extra_state(self) -> dict:
        return {**super()._extra_state(), "cur_widths": list(self.net.widths), "n_widen": self.n_widen,
                "pending_widen": self.pending_widen}

    def _restore_structure(self, extra):
        w = [int(v) for v in extra["cur_widths"]]
        if w != self.net.widths:
            self._widen_to(w, with_opt=False)

    def _load_extra(self, d):
        super()._load_extra(d)
        self.n_widen = int(d["n_widen"])
        self.pending_widen = bool(d["pending_widen"])

    def config(self) -> dict:
        return {**super().config(), "widen_every": self.widen_every, "widen_add": list(self.widen_add),
                "max_widths": list(self.max_widths) if self.max_widths else None}

    def notes(self) -> str:
        return f"widths now {self.net.widths} ({n_params(self.net)} params); reservoir replay of {self.budget} samples"


# =====================================================================================================================
# No-feature-learning baseline: fixed random conv features declared at t = 0 + exact cumulative ridge head
# =====================================================================================================================
class RandFamily(nn.Module):
    """One random 3-conv feature family as in dni/teams/RD/rdlib.Family (K-RD critique F-K-3): conv3x3(C -> c) - ReLU -
    maxpool 2 - conv3x3(c -> 2c) - ReLU - maxpool 2 - conv3x3(2c -> 4c) - ReLU - adaptive avg pool (pool x pool),
    flattened: 4c * pool^2 features. Weights and biases U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (PyTorch's default conv
    init) drawn from the learner's generator; never trained."""

    def __init__(self, cin: int, c: int, pool: int, gen: torch.Generator):
        super().__init__()
        self.pool = int(pool)
        self.convs = nn.ModuleList([nn.Conv2d(cin, c, 3, padding=1), nn.Conv2d(c, 2 * c, 3, padding=1),
                                    nn.Conv2d(2 * c, 4 * c, 3, padding=1)])
        with torch.no_grad():
            for C in self.convs:
                b = 1.0 / math.sqrt(C.in_channels * 9)
                C.weight.copy_(torch.empty_like(C.weight).uniform_(-b, b, generator=gen))
                C.bias.copy_(torch.empty_like(C.bias).uniform_(-b, b, generator=gen))
        for p in self.parameters():
            p.requires_grad_(False)
        self.dim = 4 * c * self.pool * self.pool

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = F.max_pool2d(F.relu(self.convs[0](h)), 2)
        h = F.max_pool2d(F.relu(self.convs[1](h)), 2)
        h = F.relu(self.convs[2](h))
        return F.adaptive_avg_pool2d(h, self.pool).flatten(1)


def _randconv_ridge_class():
    from .analytic import RanPACLearner

    class RandConvRidge(RanPACLearner):
        """THE no-feature-learning baseline for Tier-1 feature-learning claims (coordinator request, F-K-3): K random
        conv families (RandFamily; default 8 x c=16 x pool 2 = 2,048 features, the K-RD critic's construction) fixed
        at t = 0 from the seed, each family's output divided by its RMS on the FIRST observed batch (frozen
        afterwards, persisted), plus a constant feature, and the exact cumulative ridge head of RanPACLearner
        (auto lam by hash hold-out, a fixed lam, or lam = lam_per_sample x n as the critic's n / 1000 rule). Exact
        joint ridge over everything seen at every point; zero training of features; no stored samples. The family
        weights are regenerated from the seed and checked by content hash at load (regenerable bytes)."""

        name = "randconv-ridge"

        def __init__(self, in_dim, out_dim, kind="classification", x_shape=(3, 32, 32), n_families: int = 8,
                     c: int = 16, pool: int = 2, seed: int = 0, lam="auto", name=None, **kw):
            assert kind == "classification"
            self.x_shape = tuple(int(v) for v in x_shape)
            self.n_families, self.c, self.pool = int(n_families), int(c), int(pool)
            self.pre = Preproc(self.x_shape)
            self.fam_scale: Optional[np.ndarray] = None
            width = self.n_families * 4 * self.c * self.pool * self.pool
            super().__init__(in_dim, out_dim, width=width, lam=lam, seed=seed, normalize_input=False,
                             name=name or f"randconv-ridge[{n_families}x{c},p{pool},lam={lam}]", **kw)

        def _projection(self):
            gen = torch.Generator().manual_seed(int(self.seed))
            self.fams = [RandFamily(self.x_shape[0], self.c, self.pool, gen) for _ in range(self.n_families)]
            return None

        def _w_digest(self) -> str:
            h = hashlib.sha256()
            for f in self.fams:
                for p in f.parameters():
                    h.update(p.detach().contiguous().numpy().tobytes())
            return h.hexdigest()[:32]

        def _fixed_params(self) -> int:
            return int(sum(p.numel() for f in self.fams for p in f.parameters()))

        @torch.no_grad()
        def _h(self, x) -> np.ndarray:
            X = to_input_tensor(x, torch.float32)
            h0 = self.pre(X)
            zs = [f(h0).double().numpy() for f in self.fams]
            if self.fam_scale is None:              # fixed on the first observed (or queried) batch, then frozen
                self.fam_scale = np.array([max(float(np.sqrt((z ** 2).mean())), 1e-12) for z in zs])
            z = np.concatenate([zz / s for zz, s in zip(zs, self.fam_scale)], 1)
            return np.concatenate([z, np.ones((len(z), 1))], 1)

        def observe(self, x, y, task_id=None):
            super().observe(x, y, task_id)
            self.train_flops += 2.0 * len(x) * self._macs_per_image()

        def _macs_per_image(self) -> int:
            H, W = self.x_shape[1], self.x_shape[2]
            c = self.c
            return self.n_families * (H * W * self.x_shape[0] * c * 9 + (H // 2) * (W // 2) * c * 2 * c * 9
                                      + (H // 4) * (W // 4) * 2 * c * 4 * c * 9)

        def predict(self, x, task_id=None):
            if self.fam_scale is None:
                # never trained: a query must not fix the scale (evaluation must not change the state)
                return np.zeros((len(x), self.out_dim))
            return super().predict(x, task_id)

        def state_dict(self) -> dict:
            sd = super().state_dict()
            sd["fam_scale"] = None if self.fam_scale is None else np.asarray(self.fam_scale)
            sd["config"].update({"x_shape": list(self.x_shape), "n_families": self.n_families, "c": self.c,
                                 "pool": self.pool})
            return sd

        def load_state_dict(self, sd: dict) -> None:
            super().load_state_dict(sd)
            self.fam_scale = None if sd.get("fam_scale") is None else np.asarray(sd["fam_scale"], np.float64)

        def resources(self) -> dict:
            r = super().resources()
            r["macs_per_query"] = int(self._macs_per_image() + (self.width + 1) * self.out_dim)
            r["notes"] = ("NO feature learning: random conv families fixed at t = 0 (scale frozen on the first batch) "
                          "+ exact cumulative ridge head (fit + hash-held-out statistics)")
            return r

    return RandConvRidge


# =====================================================================================================================
# Registry
# =====================================================================================================================
def _vision_classes() -> dict:
    from .neural_basic import FineTune, FrozenRetrieval, Joint
    from .neural_constrained import AGEM, EWC, GPM, OGD, SI
    from .neural_plastic import ContinualBackprop, ReDo, ShrinkPerturb
    from .neural_replay import MIR, CLEARSup, DERpp, Replay

    class VFineTune(VisionMixin, FineTune):
        pass

    class VJoint(VisionMixin, Joint):
        """Joint reference; `retrain_every` k: retrain on all stored data only at every k-th boundary (k = n_tasks:
        only at the end, the offline multi-epoch reference)."""

        def __init__(self, *a, retrain_every: int = 1, **kw):
            self.retrain_every = int(retrain_every)
            super().__init__(*a, **kw)

        def _consolidate(self, task_id):
            if (self.n_boundaries + 1) % self.retrain_every == 0:
                super()._consolidate(task_id)

        def config(self):
            return {**super().config(), "retrain_every": self.retrain_every}

    class VReplay(VisionMixin, Replay):
        pass

    class VMIR(VisionMixin, MIR):
        pass

    class VDERpp(VisionMixin, DERpp):
        pass

    class VCLEARSup(VisionMixin, CLEARSup):
        pass

    class VSI(VisionMixin, SI):
        pass

    class VAGEM(VisionMixin, AGEM):
        pass

    class VGDumb(VisionMixin, GDumb):
        pass

    class VLwF(VisionMixin, LwF):
        pass

    class VShrinkPerturb(VisionMixin, ShrinkPerturb):
        @torch.no_grad()
        def _consolidate(self, task_id):
            if self.mode != "boundary":
                return
            fresh = self._new_net(self.gen)
            for p, q in zip(self.net.parameters(), fresh.parameters()):
                p.copy_(self.shrink * p + self.perturb * q)
            if self.reset_opt:
                self.opt = self._make_opt()

    class VL2Init(L2InitMixin, VisionMixin, FineTune):
        pass

    class VReplayL2Init(ReplayAug, L2InitMixin, VisionMixin, FineTune):
        pass

    class VReplaySnP(ReplayAug, VShrinkPerturb):
        pass

    class VFrozenRetrieval(VisionMixin, FrozenRetrieval):
        def _encode(self, X):
            if self.encoder == "identity":
                return X.double()
            if isinstance(self.net, ConvNet):
                return self.net.features(X)
            return super()._encode(X)

        def resources(self):
            r = NeuralLearner.resources(self)
            r["n_params_active"] = 0 if self.encoder == "identity" else n_params(self.net)
            r["arch"] = self.arch
            return r

    class VEWC(VisionMixin, EWC):
        """EWC on images. fisher_mode "exact" = the parent's exact expected-Fisher diagonal (out_dim backward passes
        per sample: 100x the cost on 100 classes); "sampled" (default here) = unbiased Monte-Carlo estimate of the
        same expected Fisher, one label y~p(y|x) per input and one per-sample gradient of log p(y|x) (vmap)."""

        def __init__(self, *a, fisher_mode: str = "sampled", **kw):
            assert fisher_mode in ("exact", "sampled")
            self.fisher_mode = fisher_mode
            super().__init__(*a, **kw)

        def fisher(self, X):
            if self.fisher_mode == "exact" or self.kind != "classification":
                return super().fisher(X)
            from torch.func import functional_call, grad, vmap
            net = self.net
            named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
            params = {n: p.detach() for n, p in net.named_parameters()}
            with torch.no_grad():
                logits = net(X)
                ys = torch.multinomial(torch.softmax(logits.double(), 1), 1, generator=self.gen).squeeze(1)

            def lp(ptr, x, y):
                o = functional_call(net, {**params, **ptr}, (x.unsqueeze(0),))
                return F.log_softmax(o, 1).squeeze(0).gather(0, y.reshape(1)).squeeze(0)

            g = vmap(grad(lp), in_dims=(None, 0, 0))({n: p.detach() for n, p in named}, X, ys)
            Fd = torch.cat([(g[n].double() ** 2).sum(0).reshape(-1) for n, _ in named])
            self.train_flops += 3.0 * self._fwd_flops() * len(X)
            return (Fd / len(X)).clamp_min(0).to(self.dtype)

        def config(self):
            return {**super().config(), "fisher_mode": self.fisher_mode}

    # MLP-only (they reach into net.layers / collect=True of the MLP)
    class VGPM(VisionMixin, GPM):
        pass

    class VOGD(VisionMixin, OGD):
        pass

    class VCBP(VisionMixin, ContinualBackprop):
        pass

    class VReDo(VisionMixin, ReDo):
        pass

    class VReplayCBP(ReplayAug, VCBP):
        pass

    class VReplayReDo(ReplayAug, VReDo):
        pass

    return {
        "finetune": VFineTune, "joint": VJoint, "replay": VReplay, "mir": VMIR, "derpp": VDERpp,
        "clear_sup": VCLEARSup, "ewc": VEWC, "si": VSI, "agem": VAGEM, "gdumb": VGDumb, "lwf": VLwF,
        "snp": VShrinkPerturb, "l2init": VL2Init, "replay_l2init": VReplayL2Init, "replay_snp": VReplaySnP,
        "knn": VFrozenRetrieval, "prog": ProgColumns, "widen_replay": WidenReplay,
        "gpm_grad": lambda *a, **k: VGPM(*a, proj="grad", **k), "ogd_grad": lambda *a, **k: VOGD(*a, proj="grad", **k),
        "cbp": VCBP, "redo": VReDo, "replay_cbp": VReplayCBP, "replay_redo": VReplayReDo,
    }


MLP_ONLY = {"gpm_grad", "ogd_grad", "cbp", "redo", "replay_cbp", "replay_redo"}
_REG: Optional[dict] = None


def registry() -> dict:
    global _REG
    if _REG is None:
        _REG = _vision_classes()
    return _REG


def build(public_spec: dict, key: str, seed: int = 0, **kw):
    """evalx learner factory: "clr.vision:build". kw: x_shape, arch ("cnn" | "mlp"), widths, hidden, norm, optimizer,
    lr, momentum, ... plus the arm's own knobs. "ranpac" / "ncm": exact heads over the (frozen) input features;
    "randconv_ridge": random conv families fixed at t = 0 + exact ridge head (no feature learning; F-K-3)."""
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    if key == "ranpac":
        from .analytic import RanPACLearner
        return RanPACLearner(in_dim, out_dim, seed=seed, **kw)
    if key == "ncm":
        from .analytic import NCMLearner
        return NCMLearner(in_dim, out_dim, **kw)
    if key == "randconv_ridge":
        set_threads(1)
        return _randconv_ridge_class()(in_dim, out_dim, kind, seed=seed, **kw)
    set_threads(1)
    kw = dict(kw)
    for k in ("hidden", "widths", "col_widths", "x_shape", "widen_add", "max_widths"):
        if k in kw and kw[k] is not None:
            kw[k] = tuple(kw[k])
    if key in MLP_ONLY and kw.get("arch", "cnn") != "mlp":
        raise ValueError(f"{key} is implemented for the MLP backbone only (arch='mlp')")
    return registry()[key](in_dim, out_dim, kind, seed=seed, **kw)


__all__ = ["ConvNet", "GDumb", "ImageMLP", "L2InitMixin", "LwF", "MLP_ONLY", "Preproc", "ProgColumns", "ReplayAug",
           "VisionMixin", "WidenReplay", "build", "registry", "feature_diagnostics"]
