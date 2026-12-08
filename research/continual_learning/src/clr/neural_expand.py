"""Expandable baselines: Progressive Neural Networks (oracle task id at test) and unconstrained expandable experts with a
learned task-agnostic router."""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .neural_base import MLP, NeuralLearner, _GAINS, n_params


class PNNColumn(nn.Module):
    """One PNN column: an MLP whose layer l >= 1 also receives linear lateral connections from the layer-(l-1) hidden
    activations of every previous column, h_l^(k) = f(W_l^(k) h_{l-1}^(k) + sum_{j<k} U_l^(k:j) h_{l-1}^(j))
    (Rusu et al. 2016, arXiv:1606.04671, Eq. 1). Deviation: no non-linear "adapters" (the paper's Eq. 2 adapters with
    learned scalars and dimensionality reduction); lateral weights are drawn from U(-b, b), b = gain*sqrt(3/F) with F
    the total lateral fan-in into the unit (implementation choice; the paper does not specify MLP initialisation)."""

    def __init__(self, in_dim: int, hidden: Sequence[int], out_dim: int, activation: str,
                 prev_hidden: list[Sequence[int]], dtype, gen):
        super().__init__()
        self.mlp = MLP(in_dim, hidden, out_dim, activation, dtype=dtype, gen=gen)
        sizes = self.mlp.sizes
        self.lat = nn.ModuleList()
        with torch.no_grad():
            for l in range(1, len(self.mlp.layers)):
                mods = nn.ModuleList([nn.Linear(ph[l - 1], sizes[l + 1], bias=False, dtype=dtype) for ph in prev_hidden])
                fan = sum(ph[l - 1] for ph in prev_hidden)
                g = _GAINS[activation] if l < self.mlp.n_hidden else 1.0
                b = g * math.sqrt(3.0 / max(fan, 1))
                for U in mods:
                    U.weight.copy_(torch.empty_like(U.weight).uniform_(-b, b, generator=gen))
                self.lat.append(mods)

    def forward(self, x, prev_hs: list[list[torch.Tensor]]):
        h, hs = x, []
        for l, L in enumerate(self.mlp.layers):
            z = L(h)
            if l >= 1:
                for j, U in enumerate(self.lat[l - 1]):
                    z = z + U(prev_hs[j][l - 1])
            if l < self.mlp.n_hidden:
                h = self.mlp.act(z)
                hs.append(h)
            else:
                h = z
        return h, hs

    def macs(self) -> int:
        return self.mlp.macs() + sum(U.in_features * U.out_features for mods in self.lat for U in mods)


class PNN(NeuralLearner):
    """Progressive Neural Networks: a new column per task (created lazily at the first batch after a boundary), all
    previous columns frozen (requires_grad=False, excluded from the optimiser -> bit-identical), lateral connections
    from all previous columns. Prediction for task i uses column(i) and therefore NEEDS THE TASK ID AT TEST: results
    are valid only under ORACLE (setting.task_id_test). Without an id (or for an unseen id) the newest column is used,
    which is reported but is not the PNN algorithm. Parameters grow per task (quadratically through laterals)."""

    uses_task_id_at_test = True

    def __init__(self, in_dim, out_dim, kind="classification", col_hidden: Optional[Sequence[int]] = None, name=None,
                 **kw):
        self.col_hidden = tuple(col_hidden) if col_hidden else None
        self.task_to_col: dict[int, int] = {}
        self.pending_new = False
        super().__init__(in_dim, out_dim, kind, name=name or "pnn", **kw)

    def _col_hidden(self):
        return self.col_hidden or self.hidden

    def _build_net(self):
        return nn.ModuleList([PNNColumn(self.in_dim, self._col_hidden(), self.out_dim, self.activation, [],
                                        self.dtype, self.gen)])

    def _add_column(self):
        for p in self.net.parameters():
            p.requires_grad_(False)
        prev = [c.mlp.sizes[1:-1] for c in self.net]
        self.net.append(PNNColumn(self.in_dim, self._col_hidden(), self.out_dim, self.activation, prev, self.dtype,
                                  self.gen))
        self.opt = self._make_opt()

    def _run(self, X, k: int):
        hs_all: list[list[torch.Tensor]] = []
        out = None
        for j in range(k + 1):
            out, hs = self.net[j](X, hs_all)
            hs_all.append(hs)
        return out, hs_all

    def _col_index(self, task_id) -> int:
        if task_id is not None and int(task_id) in self.task_to_col:
            return self.task_to_col[int(task_id)]
        return len(self.net) - 1

    def _before_batch(self, X, Y, task_id):
        if self.pending_new:
            self._add_column()
            self.pending_new = False

    def _forward(self, X, task_id=None):
        return self._run(X, len(self.net) - 1)[0]

    def _predict_tensor(self, X, task_id):
        return self._run(X, self._col_index(task_id))[0]

    def _consolidate(self, task_id):
        key = int(task_id) if task_id is not None else -1 - self.n_boundaries
        self.task_to_col[key] = len(self.net) - 1
        self.pending_new = True

    def _fwd_flops(self) -> float:
        return 2.0 * sum(c.macs() for c in self.net)

    def _extra_state(self):
        return {"n_cols": len(self.net), "task_to_col": dict(self.task_to_col), "pending_new": self.pending_new}

    def _restore_structure(self, extra):
        while len(self.net) < int(extra["n_cols"]):
            self._add_column()

    def _load_extra(self, d):
        self.task_to_col = {int(k): int(v) for k, v in d["task_to_col"].items()}
        self.pending_new = bool(d["pending_new"])

    def _diag_features(self, X):
        _, hs_all = self._run(X, len(self.net) - 1)
        return [(hs_all[j], [L.weight for L in self.net[j].mlp.layers]) for j in range(len(self.net))]

    def config(self):
        return {**super().config(), "col_hidden": list(self.col_hidden) if self.col_hidden else None}

    def notes(self):
        return (f"{len(self.net)} columns; REQUIRES TASK ID AT TEST (valid only under ORACLE); without an id the "
                "newest column predicts")


class Experts(NeuralLearner):
    """Unconstrained expandable experts: a fresh MLP expert per task (created lazily after each boundary; older experts
    frozen), plus a learned TASK-AGNOSTIC router. router="gauss": one diagonal Gaussian density per expert over the
    raw inputs (Welford statistics of the inputs the expert was trained on; no stored samples); prediction routes each
    input to argmax log-likelihood (hard routing) and returns that expert's output. Under ORACLE a known task id
    overrides the router. Routing accuracy can be measured externally with `route(x)` (expert e = the learner's e-th
    task). Parameters grow linearly with the number of tasks."""

    def __init__(self, in_dim, out_dim, kind="classification", expert_hidden: Optional[Sequence[int]] = None,
                 warm_start: bool = False, var_floor: float = 1e-3, name=None, **kw):
        self.expert_hidden = tuple(expert_hidden) if expert_hidden else None
        self.warm_start, self.var_floor = bool(warm_start), float(var_floor)
        self.task_to_expert: dict[int, int] = {}
        self.pending_new = False
        super().__init__(in_dim, out_dim, kind, name=name or "experts[gauss-router]", **kw)
        self.cnt = [0.0]
        self.mu = [torch.zeros(in_dim, dtype=torch.float64)]
        self.m2 = [torch.zeros(in_dim, dtype=torch.float64)]

    def _new_expert(self) -> MLP:
        return MLP(self.in_dim, self.expert_hidden or self.hidden, self.out_dim, self.activation, dtype=self.dtype,
                   gen=self.gen)

    def _build_net(self):
        return nn.ModuleList([self._new_expert()])

    def _add_expert(self, with_stats: bool = True):
        for p in self.net.parameters():
            p.requires_grad_(False)
        e = self._new_expert()
        if self.warm_start:
            e.load_state_dict(self.net[-1].state_dict())
        for p in e.parameters():
            p.requires_grad_(True)
        self.net.append(e)
        if with_stats:
            self.cnt.append(0.0)
            self.mu.append(torch.zeros(self.in_dim, dtype=torch.float64))
            self.m2.append(torch.zeros(self.in_dim, dtype=torch.float64))
        self.opt = self._make_opt()

    def _before_batch(self, X, Y, task_id):
        if self.pending_new:
            self._add_expert()
            self.pending_new = False
        # Chan et al. parallel Welford update of the current expert's input statistics
        x = X.double()
        nb = float(len(x))
        mb = x.mean(0)
        m2b = ((x - mb) ** 2).sum(0)
        na = self.cnt[-1]
        n = na + nb
        delta = mb - self.mu[-1]
        self.mu[-1] = self.mu[-1] + delta * (nb / n)
        self.m2[-1] = self.m2[-1] + m2b + delta ** 2 * (na * nb / n)
        self.cnt[-1] = n

    def _forward(self, X, task_id=None):
        return self.net[-1](X)

    @torch.no_grad()
    def route_tensor(self, X: torch.Tensor) -> torch.Tensor:
        E = len(self.net)
        valid = [e for e in range(E) if self.cnt[e] > 0]
        if len(valid) <= 1:
            return torch.full((len(X),), valid[0] if valid else E - 1, dtype=torch.long)
        x = X.double()
        lls = []
        for e in valid:
            var = self.m2[e] / max(self.cnt[e], 1.0) + self.var_floor
            lls.append(-0.5 * (((x - self.mu[e]) ** 2) / var + var.log()).sum(1))
        best = torch.stack(lls, 1).argmax(1)
        return torch.as_tensor(valid)[best]

    def route(self, x) -> np.ndarray:
        return self.route_tensor(self._tensors(x)).numpy()

    def _predict_tensor(self, X, task_id):
        if task_id is not None and int(task_id) in self.task_to_expert:
            return self.net[self.task_to_expert[int(task_id)]](X)
        r = self.route_tensor(X)
        out = torch.zeros(len(X), self.out_dim, dtype=self.dtype)
        for e in torch.unique(r).tolist():
            m = r == e
            out[m] = self.net[e](X[m])
        return out

    def _consolidate(self, task_id):
        key = int(task_id) if task_id is not None else -1 - self.n_boundaries
        self.task_to_expert[key] = len(self.net) - 1
        self.pending_new = True

    def _fwd_flops(self) -> float:
        return 2.0 * self.net[-1].macs()

    def n_params_active(self) -> int:
        return n_params(self.net[-1]) + 2 * self.in_dim * len(self.net)

    def _extra_state(self):
        return {"n_experts": len(self.net), "task_to_expert": dict(self.task_to_expert), "pending_new": self.pending_new,
                "cnt": list(self.cnt), "mu": list(self.mu), "m2": list(self.m2)}

    def _restore_structure(self, extra):
        while len(self.net) < int(extra["n_experts"]):
            self._add_expert(with_stats=False)

    def _load_extra(self, d):
        self.task_to_expert = {int(k): int(v) for k, v in d["task_to_expert"].items()}
        self.pending_new = bool(d["pending_new"])
        self.cnt = [float(c) for c in d["cnt"]]
        self.mu, self.m2 = list(d["mu"]), list(d["m2"])

    def _diag_modules(self):
        return list(self.net)

    def config(self):
        return {**super().config(), "expert_hidden": list(self.expert_hidden) if self.expert_hidden else None,
                "warm_start": self.warm_start, "var_floor": self.var_floor}

    def notes(self):
        return (f"{len(self.net)} experts (one per task, older frozen); task-agnostic diagonal-Gaussian router over raw "
                "inputs; active params = one expert + router stats")
