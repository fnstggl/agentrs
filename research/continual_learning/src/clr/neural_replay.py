"""Rehearsal baselines on the shared MLP: experience replay (reservoir), MIR, DER++ and a CLEAR-style supervised
analogue. All store raw samples; `budget` is the number of stored samples (persistent memory is reported)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from .neural_base import NeuralLearner, ReservoirBuffer


class Replay(NeuralLearner):
    """Experience replay with a reservoir buffer (Vitter's algorithm R; as used for ER in Chaudhry et al. 2019,
    "On Tiny Episodic Memories in Continual Learning", and Rolnick et al. 2019). Each step trains on the incoming
    batch concatenated with `replay_batch` samples drawn uniformly from the buffer (0 = same size as the incoming
    batch); the incoming batch is inserted into the buffer after the update. Task-free: needs no ids or boundaries.
    dedupe=False (default, as in reference implementations): with multi-epoch presentation the reservoir counts every
    presentation, so a sample can occasionally occupy two slots."""

    def __init__(self, in_dim, out_dim, kind="classification", budget: int = 200, replay_batch: int = 0,
                 dedupe: bool = False, name=None, **kw):
        self.budget, self.replay_batch, self.dedupe = int(budget), int(replay_batch), bool(dedupe)
        self.buffer = ReservoirBuffer(self.budget, dedupe=self.dedupe)
        self._rows = 0
        super().__init__(in_dim, out_dim, kind, name=name or f"replay[M={budget}]", **kw)

    def _rb(self, X) -> int:
        return self.replay_batch or len(X)

    def _loss(self, X, Y, task_id):
        idx = self.buffer.sample_idx(self._rb(X), self.rng)
        if len(idx):
            X = torch.cat([X, self.buffer.x[idx]])
            Y = torch.cat([Y, self.buffer.y[idx]])
        self._rows = len(X)
        return self._data_loss(self._forward(X, task_id), Y)

    def _batch_rows(self, X) -> int:
        return self._rows

    def _after_batch(self, X, Y, task_id):
        self.buffer.add(X, Y, self.rng, task=self.n_boundaries)

    def stored_samples(self) -> int:
        return self.buffer.size

    def _extra_state(self) -> dict:
        return {"buffer": self.buffer.state()}

    def _load_extra(self, d):
        self.buffer.load(d["buffer"])

    def config(self) -> dict:
        return {**super().config(), "budget": self.budget, "replay_batch": self.replay_batch, "dedupe": self.dedupe}

    def notes(self) -> str:
        return f"stores up to {self.budget} raw samples (reservoir)"


class MIR(Replay):
    """Maximally Interfered Retrieval (Aljundi et al., NeurIPS 2019), ER-MIR variant, following the official code
    [CODE optimass/Maximally_Interfered_Retrieval/mir.py:retrieve_replay_update@master 2026-12-08]:
    gradient g of the incoming-batch loss -> virtual SGD step theta' = theta - virtual_lr * g -> score `n_candidates`
    random buffer samples (excluding the current task when boundaries are known) by loss(theta') - loss(theta) ->
    replay the top `replay_batch`; the update uses loss(incoming) + loss(retrieved).
    Deviation: the official code always uses an SGD optimiser with lr = virtual_lr (0.1); here the real optimiser is
    configurable (Adam by default) while the virtual step stays plain SGD with `virtual_lr`. During the very first task
    (no boundary seen yet) candidates are not excluded (the official code does not rehearse during task 0)."""

    def __init__(self, in_dim, out_dim, kind="classification", n_candidates: int = 50, virtual_lr: float = 0.1,
                 name=None, **kw):
        self.n_candidates, self.virtual_lr = int(n_candidates), float(virtual_lr)
        kw.setdefault("replay_batch", 10)
        super().__init__(in_dim, out_dim, kind, name=name or f"mir[M={kw.get('budget', 200)}]", **kw)

    def _loss(self, X, Y, task_id):
        out = self._forward(X, task_id)
        loss = self._data_loss(out, Y)
        self._rows = len(X)
        excl = self.n_boundaries if self.n_boundaries > 0 else None
        cand = self.buffer.sample_idx(self.n_candidates, self.rng, exclude_task=excl)
        if len(cand) == 0:
            return loss
        names = [n for n, p in self.net.named_parameters() if p.requires_grad]
        params = [p for p in self.net.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, params, retain_graph=True)
        with torch.no_grad():
            virt = {n: p - self.virtual_lr * g for n, p, g in zip(names, params, grads)}
            Xc, Yc = self.buffer.x[cand], self.buffer.y[cand]
            pre = self._data_loss(self.net(Xc), Yc, reduction="none")
            post = self._data_loss(functional_call(self.net, virt, (Xc,)), Yc, reduction="none")
            score = (post - pre).double()
            top = torch.as_tensor(np.argsort(-score.numpy(), kind="stable")[:self._rb(X)])
        self.train_flops += 2.0 * self._fwd_flops() * len(cand) + 3.0 * self._fwd_flops() * len(X)
        loss = loss + self._data_loss(self._forward(Xc[top], task_id), Yc[top])
        self._rows = len(X) + len(top)
        return loss

    def config(self) -> dict:
        return {**super().config(), "n_candidates": self.n_candidates, "virtual_lr": self.virtual_lr}


class DERpp(Replay):
    """DER++ (Buzzega et al., NeurIPS 2020) following the official mammoth code
    [CODE aimagelab/mammoth/models/derpp.py:observe@master 2026-12-08]: the buffer (reservoir) stores (x, y, z) where
    z are the network outputs computed on x at insertion time (before the update); loss = L(incoming)
    + alpha * MSE(f(x'), z') + beta * L(f(x''), y'') with two independent buffer mini-batches. For regression the
    "logits" are the network outputs and L is the MSE."""

    def __init__(self, in_dim, out_dim, kind="classification", alpha: float = 0.5, beta: float = 0.5, name=None,
                 **kw):
        self.alpha, self.beta = float(alpha), float(beta)
        self._z: Optional[torch.Tensor] = None
        super().__init__(in_dim, out_dim, kind, name=name or f"derpp[M={kw.get('budget', 200)}]", **kw)

    def _before_batch(self, X, Y, task_id):
        self._z = None

    def _replay_terms(self, task_id) -> torch.Tensor:
        n = self._rb_cur
        i1 = self.buffer.sample_idx(n, self.rng)
        out1 = self._forward(self.buffer.x[i1], task_id)
        t = self.alpha * F.mse_loss(out1, self.buffer.z[i1])
        i2 = self.buffer.sample_idx(n, self.rng)
        t = t + self.beta * self._data_loss(self._forward(self.buffer.x[i2], task_id), self.buffer.y[i2])
        self._rows += len(i1) + len(i2)
        return t

    def _loss(self, X, Y, task_id):
        out = self._forward(X, task_id)
        if self._z is None:
            self._z = out.detach().clone()
        loss = self._data_loss(out, Y)
        self._rows = len(X)
        self._rb_cur = self._rb(X)
        if self.buffer.size > 0:
            loss = loss + self._replay_terms(task_id)
        return loss

    def _after_batch(self, X, Y, task_id):
        self.buffer.add(X, Y, self.rng, z=self._z, task=self.n_boundaries)

    def config(self) -> dict:
        return {**super().config(), "alpha": self.alpha, "beta": self.beta}

    def notes(self) -> str:
        return f"stores up to {self.budget} raw samples + their outputs at insertion (reservoir)"


class CLEARSup(DERpp):
    """Supervised analogue of CLEAR (Rolnick et al., NeurIPS 2019: replay + behavioural cloning of the stored policy
    + value cloning). Mapping: policy -> class distribution, behavioural cloning -> KL(stored softmax || current
    softmax), value cloning -> (regression) MSE to stored outputs; each step mixes incoming and replayed samples 50/50
    and uses the SAME replayed samples for the cloning and the label terms. Differences from DER++: KL on softmax
    (shift-invariant) instead of MSE on logits, one shared replay batch. For REGRESSION it reduces to DER++ with a
    shared batch (not meaningfully different) — only the classification variant is reported as CLEAR-sup."""

    def __init__(self, in_dim, out_dim, kind="classification", name=None, **kw):
        kw.setdefault("alpha", 1.0)
        kw.setdefault("beta", 1.0)
        super().__init__(in_dim, out_dim, kind, name=name or f"clear-sup[M={kw.get('budget', 200)}]", **kw)

    def _replay_terms(self, task_id):
        i = self.buffer.sample_idx(self._rb_cur, self.rng)
        out = self._forward(self.buffer.x[i], task_id)
        if self.kind == "classification":
            clone = F.kl_div(F.log_softmax(out, 1), F.softmax(self.buffer.z[i], 1), reduction="batchmean")
        else:
            clone = F.mse_loss(out, self.buffer.z[i])
        self._rows += len(i)
        return self.alpha * clone + self.beta * self._data_loss(out, self.buffer.y[i])
