"""H3 core: exact layer-wise null-space-constrained learning (family A) and context-keyed superposition (family B).

Network: h_0 = x;  for l = 1..L:  hb_{l-1} = key_l[ctx] * [h_{l-1}; 1]   (bias absorbed, optional binding key)
                                   a_l = W_l hb_{l-1}
                                   h_l = act(a_l)  (optionally k-winners-take-all; last layer linear)
Protector (per layer): orthonormal basis Q_l of the span of protected bound inputs hb_{l-1}(p), p in P, or a set of
frozen input columns (slot mode). Any optimiser proposes a displacement D_l; the committed displacement is
D_l (I - Q_l Q_l^T) (mode "disp"), which annihilates every protected input: by induction over layers the protected
activations, hence outputs, are unchanged at any step size (PROPOSAL.md Thm A1). Mode "grad" projects only the raw
gradient (insufficient for Adam / momentum / weight decay, Prop. A2).

All tensors float64 unless dtype is given. Everything is deterministic in the seed.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

torch.set_num_threads(1)


# ---------------------------------------------------------------------------------------------------------------------
# Keys (regenerated from seed; nothing stored)
# ---------------------------------------------------------------------------------------------------------------------
def make_keys(dims: Sequence[int], n_ctx: int, kind: str, seed: int, dtype=torch.float64) -> list[torch.Tensor]:
    """Per layer: (n_ctx, d_l + 1) binding keys; the bias coordinate always has key 1.
    kind: "binary" (iid Rademacher, Cheung et al. 2019 binary contexts), "none" (all ones)."""
    keys = []
    for l, d in enumerate(dims):
        g = torch.Generator().manual_seed(seed * 7919 + l)
        if kind == "binary":
            k = (torch.randint(0, 2, (n_ctx, d + 1), generator=g) * 2 - 1).to(dtype)
        elif kind == "none":
            k = torch.ones(n_ctx, d + 1, dtype=dtype)
        else:
            raise ValueError(kind)
        k[:, -1] = 1.0
        keys.append(k)
    return keys


# ---------------------------------------------------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------------------------------------------------
class Net:
    def __init__(self, in_dim: int, out_dim: int, hidden: Sequence[int] = (256, 256), act: str = "relu",
                 seed: int = 0, kwta: int = 0, key_kind: str = "none", n_ctx: int = 1, dtype=torch.float64,
                 init_scale: float = 1.0):
        self.dims_in = [in_dim] + list(hidden)          # input width of each layer (without bias)
        self.dims_out = list(hidden) + [out_dim]
        self.act, self.kwta, self.dtype = act, kwta, dtype
        g = torch.Generator().manual_seed(seed)
        self.W: list[torch.Tensor] = []
        for di, do in zip(self.dims_in, self.dims_out):
            w = torch.randn(do, di + 1, generator=g, dtype=dtype) * (init_scale * math.sqrt(2.0 / di) if act == "relu"
                                                                    else init_scale / math.sqrt(di))
            w[:, -1] = 0.0
            self.W.append(w.requires_grad_(True))
        self.key_kind = key_kind
        self.keys = make_keys(self.dims_in, n_ctx, key_kind, seed + 101, dtype) if key_kind != "none" else None

    @property
    def L(self) -> int:
        return len(self.W)

    def n_params(self) -> int:
        return sum(w.numel() for w in self.W)

    def _act(self, a: torch.Tensor) -> torch.Tensor:
        if self.act == "relu":
            h = torch.relu(a)
        elif self.act == "tanh":
            h = torch.tanh(a)
        else:
            raise ValueError(self.act)
        if self.kwta and self.kwta < h.shape[1]:
            thr = torch.topk(a, self.kwta, dim=1).values[:, -1:]
            h = torch.where(a >= thr, h, torch.zeros_like(h))
        return h

    def forward(self, x, ctx=None, return_inputs: bool = False):
        """x: (n, in) array/tensor. ctx: None, int, or (n,) int array of context ids (binding keys)."""
        h = torch.as_tensor(np.asarray(x), dtype=self.dtype) if not torch.is_tensor(x) else x.to(self.dtype)
        n = h.shape[0]
        ins = []
        for l, W in enumerate(self.W):
            hb = torch.cat([h, torch.ones(n, 1, dtype=self.dtype)], 1)
            if self.keys is not None and ctx is not None:
                k = self.keys[l][torch.as_tensor(ctx).long()] if not isinstance(ctx, int) else self.keys[l][ctx][None]
                hb = hb * k
            ins.append(hb)
            a = hb @ W.T
            h = self._act(a) if l < self.L - 1 else a
        return (h, ins) if return_inputs else h

    def state(self) -> list[np.ndarray]:
        return [w.detach().numpy().copy() for w in self.W]

    def load(self, ws: list[np.ndarray]) -> None:
        for w, a in zip(self.W, ws):
            with torch.no_grad():
                w.copy_(torch.as_tensor(a))


# ---------------------------------------------------------------------------------------------------------------------
# Protector
# ---------------------------------------------------------------------------------------------------------------------
class Protector:
    """Per-layer protected input structure.

    mode "exact": orthonormal basis of span{hb(p)} (two-pass Gram-Schmidt + SVD rank decision, rel. tol `tol`).
    mode "gpm":   Saha et al. 2021 energy criterion on the residual after projecting out the existing basis.
    mode "slot":  axis-aligned: freeze every input column that is non-zero on any protected sample.
    """

    def __init__(self, dims_in: Sequence[int], mode: str = "exact", eps_th: float = 0.97, tol: float = 1e-10,
                 dtype=torch.float64):
        self.mode, self.eps_th, self.tol, self.dtype = mode, eps_th, tol, dtype
        self.Q = [torch.zeros(d + 1, 0, dtype=dtype) for d in dims_in]
        self.frozen = [torch.zeros(d + 1, dtype=torch.bool) for d in dims_in]

    def rank(self) -> list[int]:
        if self.mode == "slot":
            return [int(f.sum()) for f in self.frozen]
        return [q.shape[1] for q in self.Q]

    def nullity(self) -> list[int]:
        return [q.shape[0] - r for q, r in zip(self.Q, self.rank())]

    def add(self, ins: list[torch.Tensor]) -> list[int]:
        """ins[l]: (n, d_l + 1) protected bound inputs of layer l. Returns the number of directions added per layer."""
        added = []
        for l, H in enumerate(ins):
            H = H.detach().to(self.dtype)
            if self.mode == "slot":
                before = int(self.frozen[l].sum())
                self.frozen[l] |= (H != 0).any(dim=0)
                added.append(int(self.frozen[l].sum()) - before)
                continue
            Q = self.Q[l]
            R = H - (H @ Q) @ Q.T
            R = R - (R @ Q) @ Q.T                         # re-orthogonalise ("twice is enough")
            if R.shape[0] == 0:
                added.append(0)
                continue
            _, s, Vt = torch.linalg.svd(R, full_matrices=False)
            if self.mode == "exact":
                ref = max(float(torch.linalg.norm(H, dim=1).max()), 1e-300)
                k = int((s > self.tol * ref).sum())
            elif self.mode == "gpm":
                tot = float((H * H).sum())
                proj = tot - float((R * R).sum())
                if tot <= 0 or proj >= self.eps_th * tot:
                    k = 0
                else:
                    cum = proj + torch.cumsum(s * s, 0)
                    k = int((cum < self.eps_th * tot).sum()) + 1
                    k = min(k, int((s > 1e-12 * max(float(s[0]), 1e-300)).sum()))
            else:
                raise ValueError(self.mode)
            V = Vt[:k].T
            if Q.shape[1]:
                V = V - Q @ (Q.T @ V)
                V, _ = torch.linalg.qr(V)
            self.Q[l] = torch.cat([Q, V], 1)
            added.append(k)
        return added

    def project(self, l: int, M: torch.Tensor) -> torch.Tensor:
        """Right-project an (out, d_l + 1) matrix onto the protected null space of layer l."""
        if self.mode == "slot":
            return M * (~self.frozen[l]).to(M.dtype)
        Q = self.Q[l].to(M.dtype)
        if Q.shape[1] == 0:
            return M
        return M - (M @ Q) @ Q.T

    def residual_fraction(self, l: int, H: torch.Tensor) -> float:
        """Fraction of the energy of rows of H outside the protected span (the 'available plasticity')."""
        H = H.detach().to(self.dtype)
        tot = float((H * H).sum())
        if tot == 0:
            return 0.0
        if self.mode == "slot":
            R = H * (~self.frozen[l]).to(H.dtype)
        else:
            R = H - (H @ self.Q[l]) @ self.Q[l].T
        return float((R * R).sum()) / tot

    def nbytes(self) -> int:
        if self.mode == "slot":
            return sum(int(f.numel()) // 8 + 1 for f in self.frozen)
        return sum(q.numel() * q.element_size() for q in self.Q)


# ---------------------------------------------------------------------------------------------------------------------
# Optimiser with explicit displacement (so that the committed displacement can be projected)
# ---------------------------------------------------------------------------------------------------------------------
class Opt:
    """kind: sgd | momentum | adam | adamw.  proj: none | grad | disp | both."""

    def __init__(self, params: list[torch.Tensor], kind: str = "adam", lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8, wd: float = 0.0, proj: str = "disp"):
        self.p, self.kind, self.lr, self.b1, self.b2, self.eps, self.wd, self.proj = params, kind, lr, beta1, beta2, eps, wd, proj
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = 0

    def reset(self) -> None:
        self.m = [torch.zeros_like(p) for p in self.p]
        self.v = [torch.zeros_like(p) for p in self.p]
        self.t = 0

    def step(self, protector: Optional[Protector]) -> list[torch.Tensor]:
        self.t += 1
        disps = []
        with torch.no_grad():
            for l, p in enumerate(self.p):
                g = p.grad.detach().clone()
                if protector is not None and self.proj in ("grad", "both"):
                    g = protector.project(l, g)
                if self.kind == "sgd":
                    d = -self.lr * g
                elif self.kind == "momentum":
                    self.m[l].mul_(self.b1).add_(g)
                    d = -self.lr * self.m[l]
                elif self.kind in ("adam", "adamw"):
                    self.m[l].mul_(self.b1).add_((1 - self.b1) * g)
                    self.v[l].mul_(self.b2).add_((1 - self.b2) * g * g)
                    mh = self.m[l] / (1 - self.b1 ** self.t)
                    vh = self.v[l] / (1 - self.b2 ** self.t)
                    d = -self.lr * mh / (vh.sqrt() + self.eps)
                else:
                    raise ValueError(self.kind)
                if self.wd:
                    d = d - self.lr * self.wd * p        # decoupled weight decay (AdamW) / L2-decay for the others
                if protector is not None and self.proj in ("disp", "both"):
                    d = protector.project(l, d)
                p.add_(d)
                p.grad = None
                disps.append(d)
        return disps


def loss_fn(out: torch.Tensor, y, classification: bool) -> torch.Tensor:
    if classification:
        return torch.nn.functional.cross_entropy(out, torch.as_tensor(np.asarray(y)).long())
    yt = torch.as_tensor(np.asarray(y), dtype=out.dtype).reshape(out.shape)
    return ((out - yt) ** 2).mean()
