"""Shared torch-CPU machinery for the neural baselines (IMPL-N): MLP backbone, optimisers, buffers, persistence,
resource accounting and plasticity diagnostics.

Every neural learner in clr.neural_* derives from `NeuralLearner`, so all of them share
  * one configurable MLP backbone (in_dim, hidden sizes, out_dim, activation), single head over all outputs,
    regression -> MSE, classification -> cross-entropy over ALL classes (task-agnostic unless a learner documents
    otherwise);
  * deterministic behaviour given `seed` (torch.Generator for weights/noise, numpy Generator for buffers);
  * `state_dict()` made only of numpy arrays / python scalars (weights, optimiser state, buffers, RNG states), so that
    save -> fresh process -> load reproduces predictions AND subsequent training bit-for-bit;
  * `resources()` (n_params_total, n_params_active, persistent_bytes, stored_samples, train_flops, notes) and
    `diagnostics(x)` (dormant/dead units, effective rank per hidden layer, weight norms, last gradient norm).

Initialisation follows the Kaiming-uniform bounds of the loss-of-plasticity code (Dohare et al. 2024), hidden layer
bound = gain * sqrt(3 / fan_in), output bound = sqrt(3 / fan_in), biases 0
[CODE loss-of-plasticity/lop/algos/gnt.py:compute_bounds@3138c55]; the same distribution is used whenever a unit is
re-initialised (ContinualBackprop, ReDo) or a fresh network is drawn (Shrink&Perturb, Joint from scratch).

FLOP accounting convention: a dense layer costs 2*in*out FLOPs per sample forward; a training step costs
3x forward (forward + backward wrt activations and weights). Extra passes (replay, virtual steps, memory gradients,
Fisher Jacobians, projections) are added by each learner. These are estimates, not measurements.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import Array, BaseLearner, nbytes_of


def set_threads(n: int = 1) -> None:
    """Lab rule: at most 2 threads per process on the shared research CPUs. Default 1: on the oversubscribed research
    lane (load ~100 on 16 logical CPUs) 2 OpenMP threads made small-MLP steps ~5x SLOWER than 1 thread (barrier waits;
    measured on Joint, results/baselines_sanity/REPORT.md). Thread count changes floating-point bits (kb C-RETG-9), so
    save and reload under the same setting when bit-identity matters."""
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already initialised
        pass


_DTYPES = {"float32": torch.float32, "float64": torch.float64}
_GAINS = {"relu": math.sqrt(2.0), "leaky_relu": math.sqrt(2.0 / (1 + 0.01 ** 2)), "tanh": 5.0 / 3.0,
          "gelu": math.sqrt(2.0), "linear": 1.0, "sigmoid": 1.0}


def activation_fn(name: str):
    return {"relu": torch.relu, "tanh": torch.tanh, "gelu": F.gelu, "sigmoid": torch.sigmoid,
            "leaky_relu": lambda h: F.leaky_relu(h, 0.01), "linear": lambda h: h}[name]


# ---------------------------------------------------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------------------------------------------------
class MLP(nn.Module):
    """Plain MLP. hidden=() gives a linear model. forward(x, collect=True) also returns each layer's input and each
    hidden layer's post-activation features (used by GPM, ContinualBackprop, ReDo and diagnostics)."""

    def __init__(self, in_dim: int, hidden: Sequence[int], out_dim: int, activation: str = "relu", bias: bool = True,
                 dtype: torch.dtype = torch.float32, gen: Optional[torch.Generator] = None):
        super().__init__()
        sizes = [int(in_dim), *[int(h) for h in hidden], int(out_dim)]
        self.sizes = sizes
        self.activation = activation
        self.act = activation_fn(activation)
        self.layers = nn.ModuleList([nn.Linear(a, b, bias=bias, dtype=dtype) for a, b in zip(sizes[:-1], sizes[1:])])
        self.reset_parameters(gen)

    @property
    def n_hidden(self) -> int:
        return len(self.layers) - 1

    def bound(self, i: int) -> float:
        fan_in = self.layers[i].in_features
        g = _GAINS[self.activation] if i < self.n_hidden else 1.0
        return g * math.sqrt(3.0 / fan_in)

    @torch.no_grad()
    def reset_parameters(self, gen: Optional[torch.Generator] = None) -> None:
        for i, L in enumerate(self.layers):
            b = self.bound(i)
            L.weight.copy_(torch.empty_like(L.weight).uniform_(-b, b, generator=gen))
            if L.bias is not None:
                L.bias.zero_()

    def forward(self, x: torch.Tensor, collect: bool = False):
        ins, hs = [], []
        h = x
        for i, L in enumerate(self.layers):
            if collect:
                ins.append(h)
            h = L(h)
            if i < self.n_hidden:
                h = self.act(h)
                if collect:
                    hs.append(h)
        return (h, ins, hs) if collect else h

    def macs(self) -> int:
        return sum(L.in_features * L.out_features for L in self.layers)


def n_params(module: nn.Module, trainable_only: bool = False) -> int:
    return int(sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only)))


# ---------------------------------------------------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------------------------------------------------
class AdamGnT(torch.optim.Optimizer):
    """Adam with a per-ELEMENT step counter, so that re-initialised weights restart Adam's bias correction.
    Follows AdamGnT of the loss-of-plasticity code [CODE loss-of-plasticity/lop/utils/AdamGnT.py@3138c55]
    (amsgrad omitted)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if group["weight_decay"]:
                    g = g.add(p, alpha=group["weight_decay"])
                st = self.state[p]
                if not st:
                    st["step"] = torch.zeros_like(p)
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                st["exp_avg"].mul_(b1).add_(g, alpha=1 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1 - b2)
                bc1 = 1 - torch.pow(torch.tensor(b1, dtype=p.dtype), st["step"])
                bc2 = 1 - torch.pow(torch.tensor(b2, dtype=p.dtype), st["step"])
                step_size = group["lr"] * bc2.sqrt() / bc1
                p.add_(-(st["exp_avg"] / (st["exp_avg_sq"].sqrt() + group["eps"])) * step_size)
        return None


def make_optimizer(name: str, params, lr: float, momentum: float = 0.0, weight_decay: float = 0.0):
    params = list(params)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, foreach=False)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, foreach=False)
    if name == "adam_gnt":
        return AdamGnT(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(name)


# ---------------------------------------------------------------------------------------------------------------------
# (de)serialisation of nested structures holding tensors
# ---------------------------------------------------------------------------------------------------------------------
def to_numpy_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().copy()
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, dict):
        return {k: to_numpy_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_numpy_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_numpy_tree(v) for v in obj)
    return copy.deepcopy(obj)


def to_torch_tree(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(np.array(obj, copy=True))
    if isinstance(obj, dict):
        return {k: to_torch_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_torch_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_torch_tree(v) for v in obj)
    return copy.deepcopy(obj)


# ---------------------------------------------------------------------------------------------------------------------
# Sample stores
# ---------------------------------------------------------------------------------------------------------------------
def row_keys(X: torch.Tensor, Y: torch.Tensor) -> list[bytes]:
    """Exact content keys of (x, y) rows (used to recognise the same sample presented again in a later epoch)."""
    xb = X.detach().contiguous().numpy().reshape(len(X), -1)
    yb = Y.detach().contiguous().numpy().reshape(len(X), -1)
    return [xb[i].tobytes() + yb[i].tobytes() for i in range(len(xb))]


class ReservoirBuffer:
    """Fixed-budget reservoir sample of the stream (Vitter's algorithm R): after n insertions every sample is held with
    probability budget/n. Optional per-sample extras (logits for DER++, the learner's own task counter for MIR).
    dedupe=True ignores a sample that is bit-identical to one already held (multi-epoch streams present every sample
    `epochs` times); the rehearsal baselines keep dedupe=False, as in the reference implementations."""

    def __init__(self, budget: int, dedupe: bool = False):
        self.budget = int(budget)
        self.dedupe = bool(dedupe)
        self._keys: list = []
        self._keyset: set = set()
        self.x: Optional[torch.Tensor] = None
        self.y: Optional[torch.Tensor] = None
        self.z: Optional[torch.Tensor] = None      # stored outputs (logits) at insertion time
        self.t: Optional[torch.Tensor] = None      # learner-side task counter at insertion
        self.size = 0
        self.n_seen = 0

    def _alloc(self, x, y, z):
        B = self.budget
        self.x = torch.zeros((B, *x.shape[1:]), dtype=x.dtype)
        self.y = torch.zeros((B, *y.shape[1:]), dtype=y.dtype)
        self.z = None if z is None else torch.zeros((B, *z.shape[1:]), dtype=z.dtype)
        self.t = torch.zeros(B, dtype=torch.long)

    def add(self, x: torch.Tensor, y: torch.Tensor, rng: np.random.Generator, z: Optional[torch.Tensor] = None,
            task: int = 0) -> None:
        if self.budget <= 0:
            return
        if self.x is None:
            self._alloc(x, y, z)
        keys = row_keys(x, y) if self.dedupe else None
        for i in range(len(x)):
            if keys is not None and keys[i] in self._keyset:
                continue
            self.n_seen += 1
            if self.size < self.budget:
                j = self.size
                self.size += 1
                if keys is not None:
                    self._keys.append(None)
            else:
                j = int(rng.integers(0, self.n_seen))
                if j >= self.budget:
                    continue
            if keys is not None:
                if self._keys[j] is not None:
                    self._keyset.discard(self._keys[j])
                self._keys[j] = keys[i]
                self._keyset.add(keys[i])
            self.x[j] = x[i]
            self.y[j] = y[i]
            if self.z is not None and z is not None:
                self.z[j] = z[i]
            self.t[j] = task

    def sample_idx(self, n: int, rng: np.random.Generator, exclude_task: Optional[int] = None) -> np.ndarray:
        if self.size == 0:
            return np.zeros(0, dtype=np.int64)
        pool = np.arange(self.size)
        if exclude_task is not None:
            pool = pool[self.t[:self.size].numpy() != exclude_task]
        if len(pool) == 0:
            return np.zeros(0, dtype=np.int64)
        return rng.choice(pool, size=min(n, len(pool)), replace=False)

    def state(self) -> dict:
        return {"budget": self.budget, "size": self.size, "n_seen": self.n_seen, "x": self.x, "y": self.y,
                "z": self.z, "t": self.t, "dedupe": self.dedupe}

    def load(self, d: dict) -> None:
        self.budget, self.size, self.n_seen = int(d["budget"]), int(d["size"]), int(d["n_seen"])
        self.x, self.y, self.z, self.t = d["x"], d["y"], d["z"], d["t"]
        self.dedupe = bool(d.get("dedupe", False))
        self._keys = row_keys(self.x[:self.size], self.y[:self.size]) if (self.dedupe and self.size) else []
        self._keyset = set(self._keys)


class TaskMemory:
    """Per-task episodic memory as in GEM/A-GEM: the slot of the current task is a ring buffer holding its most recent
    `per_task` samples [CODE GradientEpisodicMemory/model/gem.py:observe@34c6b8e]; at a boundary the slot is committed.
    Only committed (past-task) slots are used for constraints."""

    def __init__(self, per_task: int):
        self.per_task = int(per_task)
        self.xs: list[torch.Tensor] = []
        self.ys: list[torch.Tensor] = []
        self.cur_x: Optional[torch.Tensor] = None
        self.cur_y: Optional[torch.Tensor] = None
        self.cur_n = 0
        self.cur_ptr = 0

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if self.cur_x is None:
            self.cur_x = torch.zeros((self.per_task, *x.shape[1:]), dtype=x.dtype)
            self.cur_y = torch.zeros((self.per_task, *y.shape[1:]), dtype=y.dtype)
        for i in range(len(x)):
            self.cur_x[self.cur_ptr] = x[i]
            self.cur_y[self.cur_ptr] = y[i]
            self.cur_ptr = (self.cur_ptr + 1) % self.per_task
            self.cur_n = min(self.cur_n + 1, self.per_task)

    def commit(self) -> None:
        if self.cur_n > 0:
            self.xs.append(self.cur_x[:self.cur_n].clone())
            self.ys.append(self.cur_y[:self.cur_n].clone())
        self.cur_x = self.cur_y = None
        self.cur_n = self.cur_ptr = 0

    @property
    def n_tasks(self) -> int:
        return len(self.xs)

    def all(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.cat(self.xs), torch.cat(self.ys)

    @property
    def size(self) -> int:
        return int(sum(len(a) for a in self.xs)) + self.cur_n

    def state(self) -> dict:
        return {"per_task": self.per_task, "xs": list(self.xs), "ys": list(self.ys), "cur_x": self.cur_x,
                "cur_y": self.cur_y, "cur_n": self.cur_n, "cur_ptr": self.cur_ptr}

    def load(self, d: dict) -> None:
        self.per_task = int(d["per_task"])
        self.xs, self.ys = list(d["xs"]), list(d["ys"])
        self.cur_x, self.cur_y, self.cur_n, self.cur_ptr = d["cur_x"], d["cur_y"], int(d["cur_n"]), int(d["cur_ptr"])


class CurrentTaskSample:
    """Transient reservoir sample of the CURRENT task only (cleared at every boundary). Used by methods that consolidate
    at a boundary from the task just finished (EWC Fisher, OGD gradients, GPM representation matrices), which is what
    the original algorithms do with the task's training set. Reported separately from long-term stored samples."""

    def __init__(self, budget: int):
        self.buf = ReservoirBuffer(budget, dedupe=True)

    def add(self, x, y, rng):
        self.buf.add(x, y, rng)

    def get(self) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.buf.size == 0:
            return None, None
        return self.buf.x[:self.buf.size], self.buf.y[:self.buf.size]

    def clear(self) -> None:
        self.buf = ReservoirBuffer(self.buf.budget, dedupe=True)

    @property
    def size(self) -> int:
        return self.buf.size


# ---------------------------------------------------------------------------------------------------------------------
# Diagnostics (directive §10)
# ---------------------------------------------------------------------------------------------------------------------
def effective_rank(H: torch.Tensor) -> float:
    """Roy & Vetterli (2007) effective rank exp(entropy of normalised singular values), the measure used by
    Dohare et al. 2024 for representation collapse."""
    s = torch.linalg.svdvals(H.double())
    if float(s.sum()) <= 0:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def stable_rank_delta(H: torch.Tensor, delta: float = 0.01) -> int:
    """srank_delta (Kumar et al. 2021): smallest k with sum_{i<=k} s_i >= (1 - delta) sum_i s_i."""
    s = torch.linalg.svdvals(H.double())
    tot = float(s.sum())
    if tot <= 0:
        return 0
    c = torch.cumsum(s, 0) / tot
    return int((c < 1 - delta).sum().item() + 1)


def redo_scores(H: torch.Tensor) -> torch.Tensor:
    """ReDo neuron score s_i = E|h_i| / mean_j E|h_j| (Sokar et al. 2023) [CODE dopamine/labs/redo/
    weight_recyclers.py:estimate_neuron_score@master 2026-12-08]."""
    a = H.abs().mean(0)
    return a / (a.mean() + 1e-9)


def feature_diagnostics(hs: Sequence[torch.Tensor], tau: float = 0.1) -> dict:
    out = {"dormant_frac": [], "dead_frac": [], "eff_rank": [], "srank": [], "feat_norm": []}
    for H in hs:
        if not bool(torch.isfinite(H).all()):           # diverged network: report NaN rather than crash
            for k in ("dormant_frac", "dead_frac", "eff_rank", "srank", "feat_norm"):
                out[k].append(float("nan"))
            continue
        out["dormant_frac"].append(float((redo_scores(H) <= tau).double().mean()))
        out["dead_frac"].append(float((H.abs().max(0).values <= 0).double().mean()))
        out["eff_rank"].append(effective_rank(H))
        out["srank"].append(stable_rank_delta(H))
        out["feat_norm"].append(float(H.double().norm(dim=1).mean()))
    out["dormant_tau"] = tau
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Base learner
# ---------------------------------------------------------------------------------------------------------------------
class NeuralLearner(BaseLearner):
    """Shared training loop: observe -> `steps_per_batch` x (loss -> backward -> grad hook -> optimiser step ->
    displacement hook -> post-step hook). Subclasses override the hooks.

    pseudo_boundary_every > 0 lets boundary-based methods consolidate every N samples on task-free streams (the
    framework never calls end_task under TASK_FREE); 0 (default) = consolidate only at real boundaries."""

    name = "neural"
    uses_task_id_at_test = False

    def __init__(self, in_dim: int, out_dim: int, kind: str = "classification", hidden: Sequence[int] = (128, 128),
                 activation: str = "relu", optimizer: str = "adam", lr: float = 1e-3, momentum: float = 0.0,
                 weight_decay: float = 0.0, steps_per_batch: int = 1, seed: int = 0, dtype: str = "float32",
                 pseudo_boundary_every: int = 0, name: Optional[str] = None):
        super().__init__()
        assert kind in ("classification", "regression")
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.hidden, self.activation = tuple(int(h) for h in hidden), activation
        self.optimizer_name, self.lr, self.momentum, self.weight_decay = optimizer, float(lr), float(momentum), \
            float(weight_decay)
        self.steps_per_batch, self.seed, self.dtype_name = int(steps_per_batch), int(seed), dtype
        self.dtype = _DTYPES[dtype]
        self.pseudo_boundary_every = int(pseudo_boundary_every)
        self.gen = torch.Generator().manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed + 7919)
        self.net = self._build_net()
        self.opt = self._make_opt()
        self.n_steps = 0
        self.n_boundaries = 0                 # learner-side task counter (incremented at each boundary)
        self.samples_since_boundary = 0
        self.last_grad_norm = float("nan")
        self.last_loss = float("nan")
        if name:
            self.name = name

    # ---- construction --------------------------------------------------------------------------------------------
    def _build_net(self) -> nn.Module:
        return MLP(self.in_dim, self.hidden, self.out_dim, self.activation, dtype=self.dtype, gen=self.gen)

    def _trainable(self) -> list[torch.nn.Parameter]:
        return [p for p in self.net.parameters() if p.requires_grad]

    def _make_opt(self):
        return make_optimizer(self.optimizer_name, self._trainable(), self.lr, self.momentum, self.weight_decay)

    # ---- tensors / loss ------------------------------------------------------------------------------------------
    def _tensors(self, x: Array, y: Optional[Array] = None):
        X = torch.as_tensor(np.asarray(x), dtype=self.dtype)
        if y is None:
            return X
        if self.kind == "classification":
            Y = torch.as_tensor(np.asarray(y).astype(np.int64))
        else:
            Y = torch.as_tensor(np.asarray(y, dtype=np.float64).reshape(len(X), -1), dtype=self.dtype)
        return X, Y

    def _data_loss(self, out: torch.Tensor, Y: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        if self.kind == "classification":
            return F.cross_entropy(out, Y, reduction=reduction)
        if reduction == "none":
            return ((out - Y) ** 2).mean(dim=1)
        return F.mse_loss(out, Y)

    def _forward(self, X: torch.Tensor, task_id: Optional[int] = None) -> torch.Tensor:
        return self.net(X)

    def _loss(self, X: torch.Tensor, Y: torch.Tensor, task_id: Optional[int]) -> torch.Tensor:
        return self._data_loss(self._forward(X, task_id), Y)

    # ---- hooks (override) ----------------------------------------------------------------------------------------
    def _before_batch(self, X, Y, task_id) -> None: ...

    def _after_batch(self, X, Y, task_id) -> None: ...

    def _grad_hook(self, task_id) -> None: ...

    def _needs_displacement(self) -> bool:
        return False

    def _displacement_hook(self, before: list[torch.Tensor]) -> None: ...

    def _post_step(self, X, Y, task_id) -> None: ...

    def _consolidate(self, task_id: Optional[int]) -> None: ...

    def _is_frozen(self) -> bool:
        return False

    # ---- protocol ------------------------------------------------------------------------------------------------
    def observe(self, x: Array, y: Array, task_id: Optional[int] = None) -> None:
        X, Y = self._tensors(x, y)
        self._before_batch(X, Y, task_id)
        if not self._is_frozen():
            for _ in range(self.steps_per_batch):
                self._step(X, Y, task_id)
        self._after_batch(X, Y, task_id)
        self.n_observed += len(X)
        self.samples_since_boundary += len(X)
        if self.pseudo_boundary_every and self.samples_since_boundary >= self.pseudo_boundary_every:
            self._boundary(None)

    def _step(self, X, Y, task_id) -> None:
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        loss = self._loss(X, Y, task_id)
        loss.backward()
        self._grad_hook(task_id)
        self.last_grad_norm = self._grad_norm()
        self.last_loss = float(loss.detach())
        before = [p.detach().clone() for p in self._trainable()] if self._needs_displacement() else None
        self.opt.step()
        if before is not None:
            self._displacement_hook(before)
        self._post_step(X, Y, task_id)
        self.n_steps += 1
        self.train_flops += 3.0 * self._fwd_flops() * self._batch_rows(X)

    def _batch_rows(self, X) -> int:
        """Rows that went through forward+backward in the last step (replay methods add their replay rows)."""
        return len(X)

    def end_task(self, task_id: Optional[int] = None) -> None:
        self._boundary(task_id)

    def _boundary(self, task_id: Optional[int]) -> None:
        self._consolidate(task_id)
        self.n_boundaries += 1
        self.samples_since_boundary = 0

    @torch.no_grad()
    def predict(self, x: Array, task_id: Optional[int] = None) -> Array:
        self.net.eval()
        X = self._tensors(x)
        return self._predict_tensor(X, task_id).double().numpy()

    def _predict_tensor(self, X: torch.Tensor, task_id: Optional[int]) -> torch.Tensor:
        return self._forward(X, task_id)

    # ---- accounting ----------------------------------------------------------------------------------------------
    def _fwd_flops(self) -> float:
        return 2.0 * self.net.macs() if hasattr(self.net, "macs") else 2.0 * n_params(self.net)

    def _grad_norm(self) -> float:
        s = 0.0
        for p in self._trainable():
            if p.grad is not None:
                s += float((p.grad.double() ** 2).sum())
        return math.sqrt(s)

    def _flat_grad(self) -> torch.Tensor:
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                          for p in self._trainable()])

    def _set_flat_grad(self, g: torch.Tensor) -> None:
        i = 0
        for p in self._trainable():
            n = p.numel()
            p.grad = g[i:i + n].view_as(p).clone()
            i += n

    def _flat_params(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self._trainable()])

    def stored_samples(self) -> int:
        return 0

    def transient_samples(self) -> int:
        return 0

    def notes(self) -> str:
        return ""

    def n_params_active(self) -> int:
        return n_params(self.net)

    def resources(self) -> dict:
        return {"n_params_total": n_params(self.net), "n_params_active": self.n_params_active(),
                "persistent_bytes": int(nbytes_of(self._persist_view())),
                "stored_samples": int(self.stored_samples()), "transient_samples": int(self.transient_samples()),
                "train_flops": float(self.train_flops), "notes": self.notes()}

    # ---- persistence ---------------------------------------------------------------------------------------------
    def config(self) -> dict:
        return {"class": type(self).__name__, "in_dim": self.in_dim, "out_dim": self.out_dim, "kind": self.kind,
                "hidden": list(self.hidden), "activation": self.activation, "optimizer": self.optimizer_name,
                "lr": self.lr, "momentum": self.momentum, "weight_decay": self.weight_decay,
                "steps_per_batch": self.steps_per_batch, "seed": self.seed, "dtype": self.dtype_name,
                "pseudo_boundary_every": self.pseudo_boundary_every, "name": self.name}

    def _extra_state(self) -> dict:
        """Method-specific persistent state (tensors by reference; converted to numpy by state_dict)."""
        return {}

    def _load_extra(self, d: dict) -> None: ...

    def _restore_structure(self, extra: dict) -> None:
        """Rebuild dynamic structure (new columns / experts) before parameters are loaded."""

    def _persist_view(self) -> dict:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict() if self.opt is not None else {},
                "extra": self._extra_state()}

    def state_dict(self) -> dict:
        v = self._persist_view()
        return {"config": self.config(), "net": to_numpy_tree(dict(v["net"])), "opt": to_numpy_tree(v["opt"]),
                "extra": to_numpy_tree(v["extra"]),
                "counters": {"n_steps": self.n_steps, "n_boundaries": self.n_boundaries,
                             "samples_since_boundary": self.samples_since_boundary, "n_observed": self.n_observed,
                             "train_flops": self.train_flops, "last_grad_norm": self.last_grad_norm,
                             "last_loss": self.last_loss},
                "rng": copy.deepcopy(self.rng.bit_generator.state), "gen": self.gen.get_state().numpy().copy()}

    def load_state_dict(self, sd: dict) -> None:
        extra = to_torch_tree(sd["extra"])
        self._restore_structure(extra)
        self.net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in sd["net"].items()})
        self.opt = self._make_opt()
        if sd["opt"]:
            self.opt.load_state_dict(to_torch_tree(sd["opt"]))
        self._load_extra(extra)
        c = sd["counters"]
        self.n_steps, self.n_boundaries = int(c["n_steps"]), int(c["n_boundaries"])
        self.samples_since_boundary, self.n_observed = int(c["samples_since_boundary"]), int(c["n_observed"])
        self.train_flops, self.last_grad_norm, self.last_loss = float(c["train_flops"]), float(c["last_grad_norm"]), \
            float(c["last_loss"])
        self.rng.bit_generator.state = copy.deepcopy(sd["rng"])
        self.gen.set_state(torch.from_numpy(np.array(sd["gen"], dtype=np.uint8)))

    # ---- diagnostics (directive §10) -----------------------------------------------------------------------------
    def _diag_modules(self) -> list[MLP]:
        return [self.net] if isinstance(self.net, MLP) else []

    def _diag_features(self, X: torch.Tensor) -> list[tuple[list[torch.Tensor], list[torch.Tensor]]]:
        """[(hidden features per layer, weight matrices per layer)] for each network (oldest first)."""
        out = []
        for m in self._diag_modules():
            m.eval()
            _, _, hs = m(X, collect=True)
            out.append((hs, [L.weight for L in m.layers]))
        return out

    @torch.no_grad()
    def diagnostics(self, x: Array, tau: float = 0.1) -> dict:
        """Dormant fraction (ReDo score <= tau), dead fraction (never active on x), effective rank (Roy & Vetterli)
        and srank_0.01 of each hidden layer's features on x; per-layer weight Frobenius norms and mean |w|; last
        gradient norm (after any projection) and last training loss. For multi-network learners the most recent
        network is reported under the plain keys and all networks under 'per_module'."""
        X = self._tensors(x)
        per = []
        for hs, ws in self._diag_features(X):
            d = feature_diagnostics(hs, tau)
            d["weight_norm"] = [float(W.double().norm()) for W in ws]
            d["weight_mean_abs"] = [float(W.double().abs().mean()) for W in ws]
            per.append(d)
        out = dict(per[-1]) if per else {}
        out["grad_norm"] = self.last_grad_norm
        out["last_loss"] = self.last_loss
        out["n_steps"] = self.n_steps
        if len(per) > 1:
            out["per_module"] = per
        out.update(self._extra_diagnostics())
        return out

    def _extra_diagnostics(self) -> dict:
        return {}
