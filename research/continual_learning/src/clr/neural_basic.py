"""Reference neural baselines: sequential fine-tuning, frozen networks, frozen network + episodic retrieval (kNN),
and joint retraining on all data seen so far (the upper-bound reference; it STORES ALL DATA)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .neural_base import MLP, NeuralLearner, ReservoirBuffer, n_params, row_keys


class FineTune(NeuralLearner):
    """Sequential fine-tuning of the shared MLP (SGD or Adam): the lower-bound reference for forgetting."""

    name = "finetune"

    def __init__(self, in_dim, out_dim, kind="classification", name=None, **kw):
        super().__init__(in_dim, out_dim, kind, name=name or f"finetune-{kw.get('optimizer', 'adam')}", **kw)

    def notes(self) -> str:
        return "sequential fine-tuning, no protection; task-agnostic single head"


class Frozen(NeuralLearner):
    """train_first_task=False: the randomly initialised network, nothing is ever trained (and nothing else is learned
    either: no readout, no memory) -> chance-level reference that trivially has zero forgetting.
    train_first_task=True: fine-tune on the first task only (until the first boundary / pseudo-boundary), then freeze
    every parameter -> zero forgetting by construction and zero plasticity afterwards (directive §10: an architecture
    must not pass by freezing everything)."""

    def __init__(self, in_dim, out_dim, kind="classification", train_first_task: bool = False, name=None, **kw):
        self.train_first_task = bool(train_first_task)
        self.frozen = not self.train_first_task
        super().__init__(in_dim, out_dim, kind,
                         name=name or ("frozen-after-t0" if train_first_task else "frozen-random"), **kw)

    def _is_frozen(self) -> bool:
        return self.frozen

    def _consolidate(self, task_id):
        if self.train_first_task:
            self.frozen = True

    def _extra_state(self) -> dict:
        return {"frozen": self.frozen}

    def _load_extra(self, d: dict) -> None:
        self.frozen = bool(d["frozen"])

    def config(self) -> dict:
        return {**super().config(), "train_first_task": self.train_first_task}

    def notes(self) -> str:
        return ("trained on the first task only, then all weights frozen" if self.train_first_task
                else "random init, nothing trained")


class FrozenRetrieval(NeuralLearner):
    """Frozen encoder + episodic memory with k-nearest-neighbour readout (the directive's "frozen network with
    episodic retrieval" baseline). It is NON-PARAMETRIC: knowledge lives in stored samples, not in weights.

    encoder: "random" (frozen random MLP, features = last hidden layer), "identity" (raw inputs),
             "first_task" (encoder+head fine-tuned on the first task, then frozen; features = last hidden layer).
    budget:  0 = store every distinct sample; >0 = reservoir sample of that many distinct samples (a sample presented
             again in a later epoch is recognised by its exact content and not stored twice).
    Prediction: distance-weighted kNN (weights 1/(d+1e-6)); classification -> per-class vote scores (n, n_classes),
    regression -> weighted mean target. Raw inputs are stored (features recomputed at prediction) so that a
    "first_task" encoder that changes during task 0 does not leave stale keys."""

    def __init__(self, in_dim, out_dim, kind="classification", encoder: str = "random", k: int = 5, budget: int = 0,
                 name=None, **kw):
        assert encoder in ("random", "identity", "first_task")
        self.encoder, self.k, self.budget = encoder, int(k), int(budget)
        self.frozen = encoder != "first_task"
        self.mem_x: list[torch.Tensor] = []
        self.mem_y: list[torch.Tensor] = []
        self._keys: set = set()
        self.res = ReservoirBuffer(self.budget, dedupe=True) if self.budget > 0 else None
        super().__init__(in_dim, out_dim, kind, name=name or f"frozen-knn[{encoder},k={k}]", **kw)

    def _is_frozen(self) -> bool:
        return self.frozen

    def _consolidate(self, task_id):
        self.frozen = True

    def _after_batch(self, X, Y, task_id):
        if self.res is not None:
            self.res.add(X, Y, self.rng)
            self.mem_x, self.mem_y = [self.res.x[:self.res.size]], [self.res.y[:self.res.size]]
            return
        keys = row_keys(X, Y)
        new = [i for i, k in enumerate(keys) if k not in self._keys]
        if new:
            idx = torch.as_tensor(new)
            self.mem_x.append(X[idx].clone())
            self.mem_y.append(Y[idx].clone())
            self._keys.update(keys[i] for i in new)

    def _encode(self, X: torch.Tensor) -> torch.Tensor:
        if self.encoder == "identity" or self.net.n_hidden == 0:
            return X
        _, _, hs = self.net(X, collect=True)
        return hs[-1]

    def _predict_tensor(self, X, task_id):
        if not self.mem_x:
            return self.net(X)
        MX, MY = torch.cat(self.mem_x), torch.cat(self.mem_y)
        Zq, Zm = self._encode(X).double(), self._encode(MX).double()
        D = torch.cdist(Zq, Zm)
        k = min(self.k, len(MX))
        d, idx = torch.topk(D, k, dim=1, largest=False, sorted=True)
        w = 1.0 / (d + 1e-6)
        if self.kind == "classification":
            S = torch.zeros(len(X), self.out_dim, dtype=torch.float64)
            S.scatter_add_(1, MY[idx], w)
            return S / w.sum(1, keepdim=True)
        Yn = MY.double()[idx]                         # (n, k, out)
        return (Yn * w[..., None]).sum(1) / w.sum(1, keepdim=True)

    def stored_samples(self) -> int:
        return int(sum(len(a) for a in self.mem_x))

    def _extra_state(self) -> dict:
        if self.res is not None:
            return {"res": self.res.state(), "frozen": self.frozen}
        return {"mem_x": list(self.mem_x), "mem_y": list(self.mem_y), "frozen": self.frozen}

    def _load_extra(self, d):
        self.frozen = bool(d["frozen"])
        if self.res is not None:
            self.res.load(d["res"])
            self.mem_x = [self.res.x[:self.res.size]] if self.res.size else []
            self.mem_y = [self.res.y[:self.res.size]] if self.res.size else []
            return
        self.mem_x, self.mem_y = list(d["mem_x"]), list(d["mem_y"])
        self._keys = set(k for a, b in zip(self.mem_x, self.mem_y) for k in row_keys(a, b))

    def config(self) -> dict:
        return {**super().config(), "encoder": self.encoder, "k": self.k, "budget": self.budget}

    def resources(self) -> dict:
        r = super().resources()
        n = self.stored_samples()
        r["n_params_active"] = (n_params(self.net) if self.encoder != "identity" else 0)
        r["inference_flops_per_query"] = float(2 * n * (self.net.sizes[-2] if self.encoder != "identity"
                                                        else self.in_dim) + 2 * self.net.macs())
        return r

    def notes(self) -> str:
        return (f"NON-PARAMETRIC episodic retrieval: stores {'all' if self.budget <= 0 else self.budget} raw samples; "
                f"encoder={self.encoder} frozen")


class Joint(NeuralLearner):
    """Joint training on ALL data seen so far, retrained at every boundary (or every `retrain_every` samples on
    task-free streams). The upper-bound reference, NOT a continual learner: it stores every sample.

    Within a task it fine-tunes online on the incoming batches (so its within-task curves are comparable); at each
    boundary it (by default) re-initialises the network from the shared init distribution and trains for
    `joint_epochs` passes over the union of all stored data with mini-batches of `joint_batch` samples (0 = the size of
    the last observed batch). "Matched epochs": set joint_epochs = the stream's RunConfig.epochs so every stored sample
    receives the same number of passes as in the sequential learners' training of its own task. Each distinct sample
    is stored once (repeated presentations across epochs are recognised by exact content)."""

    def __init__(self, in_dim, out_dim, kind="classification", joint_epochs: int = 1, joint_batch: int = 0,
                 from_scratch: bool = True, name=None, **kw):
        self.joint_epochs, self.joint_batch, self.from_scratch = int(joint_epochs), int(joint_batch), bool(from_scratch)
        self.data_x: list[torch.Tensor] = []
        self.data_y: list[torch.Tensor] = []
        self._keys: set = set()
        self.last_bs = 32
        self.n_retrains = 0
        super().__init__(in_dim, out_dim, kind, name=name or f"joint[e={joint_epochs}]", **kw)

    def _after_batch(self, X, Y, task_id):
        """Store each DISTINCT sample once (multi-epoch streams present it `epochs` times)."""
        keys = row_keys(X, Y)
        new = [i for i, k in enumerate(keys) if k not in self._keys]
        if new:
            idx = torch.as_tensor(new)
            self.data_x.append(X[idx].clone())
            self.data_y.append(Y[idx].clone())
            self._keys.update(keys[i] for i in new)
        self.last_bs = len(X)

    def _consolidate(self, task_id):
        if not self.data_x:
            return
        X, Y = torch.cat(self.data_x), torch.cat(self.data_y)
        self.data_x, self.data_y = [X], [Y]
        if self.from_scratch:
            self.net.reset_parameters(self.gen)
            self.opt = self._make_opt()
        bs = self.joint_batch or self.last_bs
        for _ in range(self.joint_epochs):
            order = self.rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = torch.as_tensor(order[s:s + bs])
                self._step(X[idx], Y[idx], None)
        self.n_retrains += 1

    def stored_samples(self) -> int:
        return int(sum(len(a) for a in self.data_x))

    def _extra_state(self) -> dict:
        return {"data_x": list(self.data_x), "data_y": list(self.data_y), "last_bs": self.last_bs,
                "n_retrains": self.n_retrains}

    def _load_extra(self, d):
        self.data_x, self.data_y = list(d["data_x"]), list(d["data_y"])
        self.last_bs, self.n_retrains = int(d["last_bs"]), int(d["n_retrains"])
        self._keys = set(k for a, b in zip(self.data_x, self.data_y) for k in row_keys(a, b))

    def config(self) -> dict:
        return {**super().config(), "joint_epochs": self.joint_epochs, "joint_batch": self.joint_batch,
                "from_scratch": self.from_scratch}

    def notes(self) -> str:
        return ("UPPER-BOUND REFERENCE: stores ALL data seen and retrains "
                f"{'from scratch' if self.from_scratch else 'warm-started'} at each boundary; not a continual learner")
