"""Baselines for H2: a trainable product-key memory (faithful to facebookresearch/memory HashingMemory core, minus
swilu/gating), a dense MLP with reservoir replay, and a 'fresh learner' wrapper (re-initialised at every task) for
plasticity / forward-transfer references."""
from __future__ import annotations

import math
import os
import sys
from typing import Callable, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from clr.core import BaseLearner  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


# ---------------------------------------------------------------------------------------------------------------------
# Trainable product-key memory (V0 family)
# ---------------------------------------------------------------------------------------------------------------------
class PKMTorch(BaseLearner):
    """q = Linear(x); product keys; exact top-k; softmax over the k scores; y = sum alpha * V[idx] (summed over heads).
    Mirrors memory.py:261-380@7f85280 (query MLP, keys init U(-1/sqrt(dk), 1/sqrt(dk)), values N(0, v_dim^-1/2),
    softmax re-scoring) without the swilu/value projection. `train`: "all" | "values". `opt`: "adamw" | "sgd"."""

    def __init__(self, in_dim: int, out_dim: int, classification: bool = False, n_sub: int = 128, heads: int = 2,
                 k: int = 4, dk: int = 32, train: str = "all", opt: str = "adamw", lr: float = 1e-3,
                 value_lr: Optional[float] = None, wd: float = 0.1, steps: int = 1, seed: int = 0,
                 zero_values: bool = False, name: Optional[str] = None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.in_dim, self.out_dim, self.classification = in_dim, out_dim, classification
        self.n_sub, self.heads, self.k, self.dk, self.steps = n_sub, heads, k, dk, steps
        self.N = n_sub * n_sub
        self.q = nn.Linear(in_dim, heads * dk).double()
        nn.init.xavier_uniform_(self.q.weight, generator=g)
        nn.init.zeros_(self.q.bias)
        b = 1.0 / math.sqrt(dk)
        self.keys = nn.Parameter((torch.rand(heads, 2, n_sub, dk // 2, generator=g, dtype=torch.float64) * 2 - 1) * b)
        v0 = torch.zeros(self.N, out_dim, dtype=torch.float64) if zero_values else \
            torch.randn(self.N, out_dim, generator=g, dtype=torch.float64) * out_dim ** -0.5
        self.values = nn.Parameter(v0)
        params = [self.values] if train == "values" else [self.values, self.keys] + list(self.q.parameters())
        if train == "values":
            self.keys.requires_grad_(False)
            for p in self.q.parameters():
                p.requires_grad_(False)
        vlr = value_lr if value_lr is not None else lr
        if opt == "adamw":
            groups = [{"params": [self.values], "lr": vlr}]
            if train == "all":
                groups.append({"params": [self.keys] + list(self.q.parameters()), "lr": lr})
            self.opt = torch.optim.AdamW(groups, weight_decay=wd)
        else:
            self.opt = torch.optim.SGD(params, lr=vlr, weight_decay=wd)
        self.train_mode, self.opt_name = train, opt
        self.name = name or f"PKM[{train},{opt},lr={lr},wd={wd}]"
        self.offfoot_changes: list[int] = []     # value rows changed outside the batch footprint, per step
        self.track_offfoot = False
        self.prot_mask = torch.zeros(self.N, dtype=torch.bool)   # value rows frozen by 'protect_rows'
        self.prot_vals = self.values.detach().clone()

    def protect_rows(self, X: np.ndarray) -> None:
        """Freeze the CURRENT footprint rows of X (values only; keys/query keep training): the 'frozen slot values'
        strawman of protection."""
        with torch.no_grad():
            idx, _ = self._address(torch.as_tensor(np.asarray(X, np.float64)))
            self.prot_mask[idx.reshape(-1)] = True
            self.prot_vals[self.prot_mask] = self.values.detach()[self.prot_mask]

    def _address(self, x: torch.Tensor):
        B = x.shape[0]
        H, k, n, half = self.heads, self.k, self.n_sub, self.dk // 2
        q = self.q(x).view(B, H, self.dk)
        q1, q2 = q[..., :half], q[..., half:]
        s1 = torch.einsum("bhd,hnd->bhn", q1, self.keys[:, 0])
        s2 = torch.einsum("bhd,hnd->bhn", q2, self.keys[:, 1])
        t1, i1 = s1.topk(k, dim=2)
        t2, i2 = s2.topk(k, dim=2)
        cs = (t1[..., :, None] + t2[..., None, :]).reshape(B, H, k * k)
        ci = (i1[..., :, None] * n + i2[..., None, :]).reshape(B, H, k * k)
        sc, o = cs.topk(k, dim=2)
        idx = ci.gather(2, o)
        return idx, F.softmax(sc, dim=-1)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        idx, a = self._address(x)
        v = self.values[idx]                        # (B, H, k, out)
        return (a[..., None] * v).sum(dim=(1, 2))

    def address_np(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            idx, _ = self._address(torch.as_tensor(np.asarray(X, np.float64)))
        return np.sort(idx.numpy().reshape(len(X), -1), axis=1)

    def observe(self, x, y, task_id=None):
        xt = torch.as_tensor(np.asarray(x, np.float64))
        if self.classification:
            yt = torch.as_tensor(np.asarray(y).astype(np.int64))
        else:
            yt = torch.as_tensor(np.asarray(y, np.float64).reshape(len(x), -1))
        for _ in range(self.steps):
            before = self.values.detach().clone() if self.track_offfoot else None
            out = self._forward(xt)
            loss = F.cross_entropy(out, yt) if self.classification else 0.5 * ((out - yt) ** 2).sum(1).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            if bool(self.prot_mask.any()):
                with torch.no_grad():
                    self.values[self.prot_mask] = self.prot_vals[self.prot_mask]
            if before is not None:
                with torch.no_grad():
                    idx, _ = self._address(xt)
                foot = torch.zeros(self.N, dtype=torch.bool)
                foot[idx.reshape(-1)] = True
                changed = (self.values.detach() != before).any(1)
                self.offfoot_changes.append(int((changed & ~foot).sum()))
        self.n_observed += len(x)
        self.train_flops += 6.0 * len(x) * self.steps * (self.in_dim * self.heads * self.dk + self.heads * self.n_sub
                                                         * self.dk + self.heads * self.k * self.out_dim)

    def predict(self, x, task_id=None):
        with torch.no_grad():
            return self._forward(torch.as_tensor(np.asarray(x, np.float64))).numpy()

    def state_dict(self) -> dict:
        return {"q_w": self.q.weight.detach().numpy(), "q_b": self.q.bias.detach().numpy(),
                "keys": self.keys.detach().numpy(), "values": self.values.detach().numpy()}

    def load_state_dict(self, sd: dict) -> None:
        with torch.no_grad():
            self.q.weight.copy_(torch.as_tensor(sd["q_w"]))
            self.q.bias.copy_(torch.as_tensor(sd["q_b"]))
            self.keys.copy_(torch.as_tensor(sd["keys"]))
            self.values.copy_(torch.as_tensor(sd["values"]))

    def resources(self) -> dict:
        n_addr = self.q.weight.numel() + self.q.bias.numel() + self.keys.numel()
        n_tot = n_addr + self.values.numel()
        opt_mult = 3 if self.opt_name == "adamw" else 1
        return {"n_params_total": n_tot, "n_params_active": n_addr + self.heads * self.k * self.out_dim,
                "persistent_bytes": 8 * n_tot * opt_mult, "stored_samples": 0, "train_flops": self.train_flops,
                "active_flops": 2 * (self.in_dim * self.heads * self.dk + self.heads * self.n_sub * self.dk
                                     + self.heads * self.k * self.out_dim)}


# ---------------------------------------------------------------------------------------------------------------------
# Dense MLP + reservoir replay
# ---------------------------------------------------------------------------------------------------------------------
class MLPReplay(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, classification: bool = False, hidden: int = 256, depth: int = 2,
                 buffer: int = 1000, lr: float = 1e-3, steps: int = 1, replay_bs: int = 32, seed: int = 0,
                 name: Optional[str] = None):
        super().__init__()
        torch.manual_seed(seed)
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.classification, self.in_dim, self.out_dim = classification, in_dim, out_dim
        self.cap, self.steps, self.replay_bs = buffer, steps, replay_bs
        self.bx = np.zeros((buffer, in_dim), np.float32)
        self.by = np.zeros((buffer,) if classification else (buffer, out_dim), np.float32)
        self.nb = 0
        self.seen = 0
        self.rng = np.random.default_rng(seed)
        self.name = name or f"MLP+replay[h={hidden}x{depth},buf={buffer}]"

    def _loss(self, xb, yb):
        out = self.net(torch.as_tensor(xb, dtype=torch.float32))
        if self.classification:
            return F.cross_entropy(out, torch.as_tensor(yb, dtype=torch.long))
        return F.mse_loss(out, torch.as_tensor(yb, dtype=torch.float32))

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float32)
        y = np.asarray(y, np.float32) if not self.classification else np.asarray(y).astype(np.float32)
        if not self.classification:
            y = y.reshape(len(x), -1)
        for _ in range(self.steps):
            if self.nb > 0:
                j = self.rng.integers(0, self.nb, min(self.replay_bs, self.nb))
                xb = np.concatenate([x, self.bx[j]])
                yb = np.concatenate([y, self.by[j]])
            else:
                xb, yb = x, y
            loss = self._loss(xb, yb)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        for i in range(len(x)):          # reservoir sampling
            if self.nb < self.cap:
                self.bx[self.nb], self.by[self.nb] = x[i], y[i]
                self.nb += 1
            else:
                j = self.rng.integers(0, self.seen + 1)
                if j < self.cap:
                    self.bx[j], self.by[j] = x[i], y[i]
            self.seen += 1
        n_p = sum(p.numel() for p in self.net.parameters())
        self.train_flops += 6.0 * n_p * len(x) * 2 * self.steps
        self.n_observed += len(x)

    def predict(self, x, task_id=None):
        with torch.no_grad():
            return self.net(torch.as_tensor(np.asarray(x, np.float32))).double().numpy()

    def state_dict(self) -> dict:
        return {k: v.detach().numpy() for k, v in self.net.state_dict().items()} | {"bx": self.bx, "by": self.by}

    def load_state_dict(self, sd: dict) -> None:
        self.net.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items() if k not in ("bx", "by")})

    def resources(self) -> dict:
        n_p = sum(p.numel() for p in self.net.parameters())
        return {"n_params_total": n_p, "n_params_active": n_p,
                "persistent_bytes": 4 * n_p * 3 + self.bx.nbytes + self.by.nbytes,
                "stored_samples": int(self.nb), "train_flops": self.train_flops, "active_flops": 2 * n_p}

    @staticmethod
    def size_for_bytes(in_dim: int, out_dim: int, target_bytes: int, depth: int = 2, buffer_frac: float = 0.5,
                       classification: bool = False) -> tuple[int, int]:
        """(hidden, buffer) such that params*12 bytes ~ (1-buffer_frac)*target and buffer ~ buffer_frac*target."""
        pb = (1 - buffer_frac) * target_bytes / 12.0
        h = 8
        while True:
            n = in_dim * (h + 1) + (depth - 1) * h * (h + 1) + (h + 1) * out_dim
            if n > pb:
                break
            h += 8
        h = max(8, h - 8)
        per = 4 * (in_dim + (1 if classification else out_dim))
        return h, max(1, int(buffer_frac * target_bytes / per))


# ---------------------------------------------------------------------------------------------------------------------
# Fresh-learner reference
# ---------------------------------------------------------------------------------------------------------------------
class Fresh(BaseLearner):
    """Re-creates the learner from `factory` at the start of every task (after each end_task)."""

    def __init__(self, factory: Callable[[], object]):
        super().__init__()
        self.factory = factory
        self.inner = factory()
        self.name = "fresh:" + getattr(self.inner, "name", "?")

    def observe(self, x, y, task_id=None):
        self.inner.observe(x, y, task_id)

    def end_task(self, task_id=None):
        self.inner = self.factory()

    def predict(self, x, task_id=None):
        return self.inner.predict(x, task_id)

    def state_dict(self):
        return {}

    def load_state_dict(self, sd):
        pass

    def resources(self):
        return self.inner.resources()
