"""Constrained shared-weight updates (directive §8): EWC (online), SI, A-GEM, GEM, OGD, GPM.

OGD and GPM come in two variants (directive §8: "projecting the raw gradient alone may not constrain the final Adam
or momentum update"):
  proj="grad": project the raw gradient, then let the optimiser (SGD/Adam/momentum) take its step — the published
               algorithms, which used plain SGD, where this equals projecting the displacement;
  proj="disp": let the optimiser compute its step, then project the actual parameter displacement before applying it.
               The optimiser moments are fed the RAW gradient; only the applied step is projected.
  proj="both": project the gradient before the optimiser (moments only see allowed directions) AND project the
               displacement (exactness). With Adam, "disp" alone can stall learning because the moments are dominated
               by protected-direction gradients that are then removed from the step (results/baselines_sanity).
Both variants log the measured component of the ACTUAL applied displacement inside the protected subspace
(`protected_log`: per boundary-interval mean / max of ||P_S d|| / ||d||) and the protected-subspace saturation
(fraction of dimensions used, per layer for GPM) after every boundary (`saturation_log`).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
from scipy.optimize import nnls
from torch.func import functional_call, jacrev, vmap

from .neural_base import CurrentTaskSample, NeuralLearner, TaskMemory


# ---------------------------------------------------------------------------------------------------------------------
# Per-sample output Jacobians (EWC Fisher, OGD gradient memory)
# ---------------------------------------------------------------------------------------------------------------------
def output_jacobians(learner: NeuralLearner, X: torch.Tensor, max_floats: float = 4e6):
    """Yields (X_chunk, logits_chunk, J_chunk) with J of shape (b, out_dim, P) over the trainable parameters in
    `learner._trainable()` order."""
    net = learner.net
    named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    names = [n for n, _ in named]
    P = sum(p.numel() for _, p in named)
    params = {n: p.detach() for n, p in net.named_parameters()}

    def f(pd, x):
        return functional_call(net, pd, (x.unsqueeze(0),)).squeeze(0)

    def f_tr(ptr, x):
        return f({**params, **ptr}, x)

    jf = vmap(jacrev(f_tr), in_dims=(None, 0))
    chunk = max(1, int(max_floats // max(1, learner.out_dim * P)))
    ptr = {n: params[n] for n in names}
    for s in range(0, len(X), chunk):
        xb = X[s:s + chunk]
        with torch.no_grad():
            out = net(xb)
        J = jf(ptr, xb)
        Jf = torch.cat([J[n].reshape(len(xb), learner.out_dim, -1) for n in names], dim=2)
        learner.train_flops += 3.0 * learner._fwd_flops() * len(xb) * learner.out_dim
        yield xb, out, Jf


# ---------------------------------------------------------------------------------------------------------------------
# EWC (online)
# ---------------------------------------------------------------------------------------------------------------------
class EWC(NeuralLearner):
    """Online EWC: penalty (lam/2) * sum_j F*_j (theta_j - theta*_j)^2 with F* <- gamma F* + F_t and theta* <- theta_t
    at every boundary (Kirkpatrick et al., PNAS 2017; online form of Schwarz et al., ICML 2018 "Progress & Compress";
    gamma = 1 gives the plain sum of per-task Fishers with a single anchor).
    F_t is the EXACT diagonal of the expected (true) Fisher of the model's predictive distribution on up to
    `fisher_samples` samples of the task just finished (transient reservoir, cleared at the boundary):
      classification: F_j = E_x [sum_c p_c (d log p_c / d theta_j)^2] = E_x [sum_c p_c J_cj^2 - (sum_c p_c J_cj)^2]
      regression (unit-variance Gaussian): F_j = E_x [sum_k (d f_k / d theta_j)^2].
    Deviation note: mammoth's ewc_on uses an empirical-Fisher variant weighted by p(y_true); we use the exact
    expected Fisher (the quantity defined in the EWC paper). The penalty gradient is added analytically."""

    def __init__(self, in_dim, out_dim, kind="classification", lam: float = 100.0, gamma: float = 1.0,
                 fisher_samples: int = 200, name=None, **kw):
        self.lam, self.gamma, self.fisher_samples = float(lam), float(gamma), int(fisher_samples)
        self.cur = CurrentTaskSample(self.fisher_samples)
        self.F: Optional[torch.Tensor] = None
        self.theta_star: Optional[torch.Tensor] = None
        super().__init__(in_dim, out_dim, kind, name=name or f"ewc[lam={lam:g},g={gamma:g}]", **kw)

    def _before_batch(self, X, Y, task_id):
        self.cur.add(X, Y, self.rng)

    def _grad_hook(self, task_id):
        if self.F is None:
            return
        g = self._flat_grad() + self.lam * self.F * (self._flat_params() - self.theta_star)
        self._set_flat_grad(g)

    def fisher(self, X: torch.Tensor) -> torch.Tensor:
        P = sum(p.numel() for p in self._trainable())
        Fd = torch.zeros(P, dtype=torch.float64)
        for _, out, J in output_jacobians(self, X, max_floats=2.5e7):
            if self.kind == "classification":
                p = torch.softmax(out, 1)
                Jc = J - torch.einsum("bc,bcp->bp", p, J).unsqueeze(1)     # d log p_c / d theta
                Fd += torch.einsum("bc,bcp->p", p, Jc * Jc).double()
            else:
                Fd += (J * J).sum((0, 1)).double()
        return (Fd / len(X)).clamp_min(0).to(self.dtype)

    def _consolidate(self, task_id):
        X, _ = self.cur.get()
        if X is None:
            return
        Ft = self.fisher(X)
        self.F = Ft if self.F is None else self.gamma * self.F + Ft
        self.theta_star = self._flat_params().clone()
        self.cur.clear()

    def transient_samples(self) -> int:
        return self.cur.size

    def _extra_state(self):
        return {"F": self.F, "theta_star": self.theta_star, "cur": self.cur.buf.state()}

    def _load_extra(self, d):
        self.F, self.theta_star = d["F"], d["theta_star"]
        self.cur.buf.load(d["cur"])

    def config(self):
        return {**super().config(), "lam": self.lam, "gamma": self.gamma, "fisher_samples": self.fisher_samples}

    def notes(self):
        return "persists diag Fisher + anchor (2P floats); transient current-task sample for the Fisher"


# ---------------------------------------------------------------------------------------------------------------------
# SI
# ---------------------------------------------------------------------------------------------------------------------
class SI(NeuralLearner):
    """Synaptic Intelligence (Zenke, Poole & Ganguli, ICML 2017). Path integral omega_j += -g_j * d theta_j where g is
    the gradient of the UNREGULARISED data loss and d theta the actually applied update (as in the official pathint
    code, 'unreg_grads' x 'deltas', and mammoth si.py). At a boundary Omega += omega / ((theta - theta_start)^2 + xi),
    omega <- 0, theta_start <- theta. Surrogate loss adds c * sum_j Omega_j (theta_j - theta_start_j)^2 (gradient added
    analytically). Deviation: mammoth additionally clips gradients by value 1; we do not."""

    def __init__(self, in_dim, out_dim, kind="classification", c: float = 0.1, xi: float = 1e-3, name=None, **kw):
        self.c, self.xi = float(c), float(xi)
        super().__init__(in_dim, out_dim, kind, name=name or f"si[c={c:g}]", **kw)
        P = sum(p.numel() for p in self._trainable())
        self.omega = torch.zeros(P, dtype=self.dtype)
        self.Omega = torch.zeros(P, dtype=self.dtype)
        self.theta_start = self._flat_params().clone()
        self._gdata: Optional[torch.Tensor] = None

    def _grad_hook(self, task_id):
        g = self._flat_grad()
        self._gdata = g.clone()
        if self.n_boundaries > 0:
            self._set_flat_grad(g + 2.0 * self.c * self.Omega * (self._flat_params() - self.theta_start))

    def _needs_displacement(self) -> bool:
        return True

    def _displacement_hook(self, before):
        d = self._flat_params() - torch.cat([b.reshape(-1) for b in before])
        self.omega -= self._gdata * d

    def _consolidate(self, task_id):
        th = self._flat_params()
        self.Omega += self.omega / ((th - self.theta_start) ** 2 + self.xi)
        self.omega.zero_()
        self.theta_start = th.clone()

    def _extra_state(self):
        return {"omega": self.omega, "Omega": self.Omega, "theta_start": self.theta_start}

    def _load_extra(self, d):
        self.omega, self.Omega, self.theta_start = d["omega"], d["Omega"], d["theta_start"]

    def config(self):
        return {**super().config(), "c": self.c, "xi": self.xi}

    def notes(self):
        return "persists omega, Omega, anchor (3P floats); no stored samples"


# ---------------------------------------------------------------------------------------------------------------------
# A-GEM / GEM
# ---------------------------------------------------------------------------------------------------------------------
class _EpisodicMixin:
    mem: TaskMemory

    def _after_batch(self, X, Y, task_id):
        self.mem.add(X, Y)

    def _consolidate(self, task_id):
        self.mem.commit()

    def stored_samples(self) -> int:
        return self.mem.size

    def _extra_state(self):
        return {"mem": self.mem.state(), "n_projections": self.n_projections}

    def _load_extra(self, d):
        self.mem.load(d["mem"])
        self.n_projections = int(d["n_projections"])

    def _mem_grad(self, X, Y) -> torch.Tensor:
        params = self._trainable()
        loss = self._data_loss(self.net(X), Y)
        g = torch.autograd.grad(loss, params, allow_unused=True)
        self.train_flops += 3.0 * self._fwd_flops() * len(X)
        return torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1) for gi, p in zip(g, params)])


class AGEM(_EpisodicMixin, NeuralLearner):
    """A-GEM (Chaudhry et al., ICLR 2019): if g . g_ref < 0, g <- g - (g . g_ref / g_ref . g_ref) g_ref, where g_ref
    is the gradient on a random batch of `ref_batch` samples from the episodic memory of PAST tasks
    [CODE aimagelab/mammoth/models/agem.py:observe@master 2026-12-08]. Memory: per-task ring buffer of `mem_per_task`
    samples (GEM-style), committed at boundaries."""

    def __init__(self, in_dim, out_dim, kind="classification", mem_per_task: int = 10, ref_batch: int = 256,
                 name=None, **kw):
        self.mem_per_task, self.ref_batch = int(mem_per_task), int(ref_batch)
        self.mem = TaskMemory(self.mem_per_task)
        self.n_projections = 0
        super().__init__(in_dim, out_dim, kind, name=name or f"agem[m={mem_per_task}/task]", **kw)

    def _grad_hook(self, task_id):
        if self.mem.n_tasks == 0:
            return
        Xm, Ym = self.mem.all()
        idx = torch.as_tensor(self.rng.choice(len(Xm), size=min(self.ref_batch, len(Xm)), replace=False))
        gref = self._mem_grad(Xm[idx], Ym[idx])
        g = self._flat_grad()
        dot = float((g.double() * gref.double()).sum())
        if dot < 0:
            g = g - (dot / float((gref.double() ** 2).sum())) * gref
            self._set_flat_grad(g)
            self.n_projections += 1

    def config(self):
        return {**super().config(), "mem_per_task": self.mem_per_task, "ref_batch": self.ref_batch}

    def notes(self):
        return f"stores {self.mem_per_task} raw samples per task"


def gem_project(g: np.ndarray, G: np.ndarray, margin: float = 0.5, eps: float = 1e-3) -> np.ndarray:
    """GEM dual QP exactly as the official code's project2cone2 (quadprog) [CODE GradientEpisodicMemory/model/gem.py:
    project2cone2@34c6b8e]: min_v 1/2 v^T P v + (G g)^T v s.t. v >= margin, P = G G^T + eps I; return G^T v + g.
    Solved without quadprog: substitute u = v - margin >= 0 and P = L L^T, giving the NNLS problem
    min_u>=0 ||L^T u + L^{-1} c||^2 with c = P margin 1 + G g (Lawson-Hanson active set via scipy.optimize.nnls)."""
    G = np.asarray(G, np.float64)
    g = np.asarray(g, np.float64)
    t = G.shape[0]
    P = G @ G.T
    P = 0.5 * (P + P.T) + eps * np.eye(t)
    c = P @ (margin * np.ones(t)) + G @ g
    L = np.linalg.cholesky(P)
    b = -np.linalg.solve(L, c)
    u, _ = nnls(L.T, b, maxiter=50 * t + 100)
    v = u + margin
    return G.T @ v + g


class GEM(_EpisodicMixin, NeuralLearner):
    """GEM (Lopez-Paz & Ranzato, NeurIPS 2017): one gradient per past task on its full episodic memory; if any
    g . g_k < 0, replace g by the solution of the dual QP with margin (memory_strength) 0.5 and eps 1e-3, as in the
    official code; per-task ring-buffer memory of `mem_per_task` samples. QP solved by `gem_project` (no quadprog)."""

    def __init__(self, in_dim, out_dim, kind="classification", mem_per_task: int = 10, margin: float = 0.5,
                 eps: float = 1e-3, name=None, **kw):
        self.mem_per_task, self.margin, self.eps = int(mem_per_task), float(margin), float(eps)
        self.mem = TaskMemory(self.mem_per_task)
        self.n_projections = 0
        super().__init__(in_dim, out_dim, kind, name=name or f"gem[m={mem_per_task}/task]", **kw)

    def _grad_hook(self, task_id):
        if self.mem.n_tasks == 0:
            return
        G = torch.stack([self._mem_grad(x, y) for x, y in zip(self.mem.xs, self.mem.ys)])
        g = self._flat_grad()
        if bool(((G.double() @ g.double()) < 0).any()):
            gt = gem_project(g.double().numpy(), G.double().numpy(), self.margin, self.eps)
            self._set_flat_grad(torch.as_tensor(gt, dtype=self.dtype))
            self.n_projections += 1

    def config(self):
        return {**super().config(), "mem_per_task": self.mem_per_task, "margin": self.margin, "eps": self.eps}

    def notes(self):
        return f"stores {self.mem_per_task} raw samples per task; one memory gradient per past task per step"


# ---------------------------------------------------------------------------------------------------------------------
# Shared logging for projection methods
# ---------------------------------------------------------------------------------------------------------------------
class _ProjectionLog:
    """Running stats of r = ||P_S d|| / ||d|| for the actually applied displacement d (per boundary interval)."""

    def _log_init(self):
        self.protected_log: list[dict] = []       # one entry per closed interval
        self._r_sum, self._r_max, self._r_n, self._abs_max = 0.0, 0.0, 0, 0.0
        self.saturation_log: list = []

    def _log_ratio(self, num: float, den: float) -> None:
        if den <= 0:
            return
        r = num / den
        self._r_sum += r
        self._r_n += 1
        self._r_max = max(self._r_max, r)
        self._abs_max = max(self._abs_max, num)

    def _log_close(self) -> None:
        self.protected_log.append({"boundary": self.n_boundaries, "steps": self._r_n,
                                   "ratio_mean": self._r_sum / max(self._r_n, 1), "ratio_max": self._r_max,
                                   "abs_max": self._abs_max})
        self._r_sum, self._r_max, self._r_n, self._abs_max = 0.0, 0.0, 0, 0.0

    def _log_state(self):
        return {"protected_log": [dict(d) for d in self.protected_log],
                "running": [self._r_sum, self._r_max, self._r_n, self._abs_max],
                "saturation_log": [list(s) if isinstance(s, (list, tuple)) else s for s in self.saturation_log]}

    def _log_load(self, d):
        self.protected_log = [dict(x) for x in d["protected_log"]]
        self._r_sum, self._r_max, self._r_n, self._abs_max = d["running"]
        self._r_n = int(self._r_n)
        self.saturation_log = list(d["saturation_log"])

    def _extra_diagnostics(self) -> dict:
        cur = {"steps": self._r_n, "ratio_mean": self._r_sum / max(self._r_n, 1), "ratio_max": self._r_max}
        return {"protected_component_current": cur,
                "protected_component_last": self.protected_log[-1] if self.protected_log else None,
                "saturation": self.saturation_log[-1] if self.saturation_log else None}


# ---------------------------------------------------------------------------------------------------------------------
# OGD
# ---------------------------------------------------------------------------------------------------------------------
class OGD(_ProjectionLog, NeuralLearner):
    """Orthogonal Gradient Descent (Farajtabar et al., AISTATS 2020). After each task, the gradients of the network
    outputs w.r.t. all parameters on `ogd_samples` samples of that task are Gram-Schmidt-orthonormalised into a global
    basis B (rows); later updates are made orthogonal to span(B). outputs="gtl": ground-truth-logit gradient only
    (OGD-GTL, default for classification); "all": every output (OGD-ALL, default for regression).
    proj="grad": g <- g - B^T B g before the optimiser (the paper; it used SGD). proj="disp": project the optimiser's
    displacement d <- d - B^T B d (exact first-order output preservation on the stored samples whatever the optimiser).
    Saturation = rank(B) / P (global; the OGD subspace is not layer-separable), also reported per layer as the share
    of basis energy ||B[:, layer]||_F^2 / rank(B). No official code was available to check against."""

    def __init__(self, in_dim, out_dim, kind="classification", proj: str = "grad", ogd_samples: int = 20,
                 outputs: Optional[str] = None, max_basis: int = 0, name=None, **kw):
        assert proj in ("grad", "disp", "both")
        self.proj, self.ogd_samples = proj, int(ogd_samples)
        self.outputs = outputs or ("gtl" if kind == "classification" else "all")
        self.max_basis = int(max_basis)
        self.cur = CurrentTaskSample(self.ogd_samples)
        self.B: Optional[torch.Tensor] = None
        self._log_init()
        super().__init__(in_dim, out_dim, kind, name=name or f"ogd-{proj}[{kw.get('optimizer', 'adam')}]", **kw)
        self._P = sum(p.numel() for p in self._trainable())

    def _before_batch(self, X, Y, task_id):
        self.cur.add(X, Y, self.rng)

    def _grad_hook(self, task_id):
        if self.proj in ("grad", "both") and self.B is not None:
            g = self._flat_grad()
            self._set_flat_grad(g - self.B.T @ (self.B @ g))
            self.train_flops += 4.0 * self.B.numel()

    def _needs_displacement(self) -> bool:
        return self.B is not None

    def _displacement_hook(self, before):
        b = torch.cat([x.reshape(-1) for x in before])
        d = self._flat_params() - b
        if self.proj in ("disp", "both"):
            d = d - self.B.T @ (self.B @ d)
            i = 0
            with torch.no_grad():
                for p in self._trainable():
                    n = p.numel()
                    p.copy_((b[i:i + n] + d[i:i + n]).view_as(p))
                    i += n
            self.train_flops += 4.0 * self.B.numel()
        self._log_ratio(float((self.B @ d).double().norm()), float(d.double().norm()))

    def _consolidate(self, task_id):
        self._log_close()
        X, Y = self.cur.get()
        if X is not None:
            J = torch.cat([Jc for _, _, Jc in output_jacobians(self, X)])     # (n, out, P)
            if self.outputs == "gtl" and self.kind == "classification":
                V = J[torch.arange(len(X)), Y]                     # (n, P)
            else:
                V = J.reshape(-1, J.shape[-1])
            self._extend_basis(V.to(self.dtype))
        self.cur.clear()
        self.saturation_log.append(self.saturation())

    def _extend_basis(self, V: torch.Tensor) -> None:
        """Block Gram-Schmidt: two passes of W <- W - (W B^T) B against the old basis (BLAS-3), then classical
        Gram-Schmidt with re-orthogonalisation inside the new block; a vector is dropped when its residual norm is
        below 1e-6 of its original norm (already in the span)."""
        B = self.B
        m0 = 0 if B is None else len(B)
        cap = (self.max_basis or self._P) - m0
        if cap <= 0 or len(V) == 0:
            return
        v0 = V.double().norm(dim=1)
        W = V.clone()
        if B is not None:
            for _ in range(2):
                W = W - (W @ B.T) @ B
            self.train_flops += 8.0 * len(W) * m0 * W.shape[1]
        new = torch.zeros((min(len(W), cap), W.shape[1]), dtype=V.dtype)
        k = 0
        for j in range(len(W)):
            if k >= len(new):
                break
            if float(v0[j]) == 0:
                continue
            w = W[j]
            for _ in range(2):
                if k:
                    Q = new[:k]
                    w = w - Q.T @ (Q @ w)
            nw = float(w.double().norm())
            if nw > 1e-6 * float(v0[j]):
                new[k] = w / nw
                k += 1
        self.train_flops += 8.0 * len(W) * len(new) * W.shape[1]
        if k:
            self.B = new[:k].clone() if B is None else torch.cat([B, new[:k]])

    def saturation(self) -> dict:
        m = 0 if self.B is None else len(self.B)
        per = []
        i = 0
        for p in self._trainable():
            n = p.numel()
            per.append(0.0 if m == 0 else float((self.B[:, i:i + n] ** 2).sum().double()) / m)
            i += n
        return {"boundary": self.n_boundaries, "rank": m, "frac_global": m / self._P, "energy_share_per_param": per}

    def transient_samples(self) -> int:
        return self.cur.size

    def _extra_state(self):
        return {"B": self.B, "cur": self.cur.buf.state(), "log": self._log_state()}

    def _load_extra(self, d):
        self.B = d["B"]
        self.cur.buf.load(d["cur"])
        self._log_load(d["log"])

    def config(self):
        return {**super().config(), "proj": self.proj, "ogd_samples": self.ogd_samples, "outputs": self.outputs,
                "max_basis": self.max_basis}

    def notes(self):
        m = 0 if self.B is None else len(self.B)
        return f"persists orthonormal gradient basis ({m} x {self._P}); proj={self.proj}"


# ---------------------------------------------------------------------------------------------------------------------
# GPM
# ---------------------------------------------------------------------------------------------------------------------
def gpm_update_basis(M: Optional[np.ndarray], R: np.ndarray, th: float) -> np.ndarray:
    """GPM basis update for one layer (Saha, Garg & Roy, ICLR 2021, Eq. 5 / 8 / 9; official code update_GPM
    [CODE sahagobinda/GPM/main_pmnist.py:update_GPM@main 2026-12-08]). R: (d, n) representation matrix.
    First task: keep the minimal k with ||R_k||_F^2 >= th ||R||_F^2 (the paper's criterion; the code's
    np.sum(cumsum < th) keeps one fewer vector — we follow the paper so that th = 1 is exact). Later tasks: residual
    R_hat = R - M M^T R, add directions of R_hat until the captured energy (of R) reaches th. New vectors are
    re-orthogonalised against M (two Gram-Schmidt passes + QR) so M stays orthonormal to ~1e-15 (needed for exact
    displacement projection)."""
    R = np.asarray(R, np.float64)
    tol = 1e-12
    tot = float((R * R).sum())
    if tot <= 0:
        return M if M is not None else np.zeros((R.shape[0], 0))
    if M is None or M.shape[1] == 0:
        U, S, _ = np.linalg.svd(R, full_matrices=False)
        ratio = np.cumsum(S ** 2) / tot
        r = min(len(S), int(np.searchsorted(ratio, th - tol, side="left")) + 1)
        return U[:, :r].copy()
    Rh = R - M @ (M.T @ R)
    U, S, _ = np.linalg.svd(Rh, full_matrices=False)
    acc = (tot - float((S ** 2).sum())) / tot
    r = 0
    for s in S:
        if acc < th - tol:
            acc += s * s / tot
            r += 1
        else:
            break
    if r == 0:
        return M
    Un = U[:, :r]
    for _ in range(2):
        Un = Un - M @ (M.T @ Un)
    Q, Rq = np.linalg.qr(Un)
    keep = np.abs(np.diag(Rq)) > 1e-8
    Mn = np.hstack([M, Q[:, keep]])
    return Mn[:, :Mn.shape[0]]


class GPM(_ProjectionLog, NeuralLearner):
    """Gradient Projection Memory (Saha, Garg & Roy, ICLR 2021). For every layer l a basis M_l of the space spanned by
    that layer's INPUTS on past tasks (representation matrices from up to `gpm_samples` samples per task — 300 as in the
    official PMNIST code — energy threshold `threshold`, per layer or scalar). Updates of W_l are restricted to the
    orthogonal complement: dW_l <- dW_l - dW_l M_l M_l^T, so dW_l x = 0 for every protected layer input x.
    Biases: the official code uses bias-free layers; we keep biases and treat them as weights on a constant-1 input
    (augmented input [x, 1]), which makes the projection exact for affine layers.
    proj="grad": project the raw gradient then step (official algorithm, which used plain SGD); proj="disp": project
    the optimiser's displacement. With th = 1 and proj="disp", outputs on the protected samples are preserved exactly
    (layer by layer, since protected inputs of layer l+1 are unchanged when layer l's outputs are) up to round-off.
    Saturation per layer = k_l / (d_in,l + 1)."""

    def __init__(self, in_dim, out_dim, kind="classification", proj: str = "grad",
                 threshold: float | Sequence[float] = 0.97, gpm_samples: int = 300, name=None, **kw):
        assert proj in ("grad", "disp", "both")
        self.proj, self.gpm_samples = proj, int(gpm_samples)
        self.threshold = threshold
        self.cur = CurrentTaskSample(self.gpm_samples)
        self._log_init()
        super().__init__(in_dim, out_dim, kind, name=name or f"gpm-{proj}[{kw.get('optimizer', 'adam')}]", **kw)
        self.M: list[Optional[torch.Tensor]] = [None] * len(self.net.layers)
        self._MMt: list[Optional[torch.Tensor]] = [None] * len(self.net.layers)

    def _th(self, l: int) -> float:
        if isinstance(self.threshold, (list, tuple)):
            return float(self.threshold[l])
        return float(self.threshold)

    def _before_batch(self, X, Y, task_id):
        self.cur.add(X, Y, self.rng)

    @staticmethod
    def _aug(L) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        return L.weight, L.bias

    def _project_layer(self, l: int, GW: torch.Tensor, Gb: Optional[torch.Tensor]):
        """Returns projected (GW, Gb) and (||G M||, ||G||) for the augmented matrix G = [GW, Gb]."""
        G = GW if Gb is None else torch.cat([GW, Gb[:, None]], 1)
        M = self.M[l]
        if M is None or M.shape[1] == 0:
            return GW, Gb, 0.0, float(G.double().norm())
        GM = G @ M
        nrm_in, nrm = float(GM.double().norm()), float(G.double().norm())
        Gp = G - GM @ M.T
        self.train_flops += 4.0 * G.numel() * M.shape[1]
        if Gb is None:
            return Gp, None, nrm_in, nrm
        return Gp[:, :-1], Gp[:, -1], nrm_in, nrm

    def _grad_hook(self, task_id):
        if self.proj not in ("grad", "both"):
            return
        for l, L in enumerate(self.net.layers):
            if self.M[l] is None or L.weight.grad is None:
                continue
            GW, Gb, _, _ = self._project_layer(l, L.weight.grad, None if L.bias is None else L.bias.grad)
            L.weight.grad = GW.contiguous()
            if Gb is not None:
                L.bias.grad = Gb.contiguous()

    def _needs_displacement(self) -> bool:
        return any(m is not None for m in self.M)

    def _displacement_hook(self, before):
        num2, den2 = 0.0, 0.0
        i = 0
        with torch.no_grad():
            for l, L in enumerate(self.net.layers):
                W0 = before[i]
                i += 1
                b0 = None
                if L.bias is not None:
                    b0 = before[i]
                    i += 1
                dW = L.weight - W0
                db = None if b0 is None else L.bias - b0
                if self.proj in ("disp", "both"):
                    dW, db, _, _ = self._project_layer(l, dW, db)
                    L.weight.copy_(W0 + dW)
                    if db is not None:
                        L.bias.copy_(b0 + db)
                _, _, a, b = self._project_layer(l, dW, db)
                num2 += a * a
                den2 += b * b
        self._log_ratio(math.sqrt(num2), math.sqrt(den2))

    @torch.no_grad()
    def _consolidate(self, task_id):
        self._log_close()
        X, _ = self.cur.get()
        if X is not None:
            _, ins, _ = self.net(X, collect=True)
            for l, L in enumerate(self.net.layers):
                A = ins[l].double()
                if L.bias is not None:
                    A = torch.cat([A, torch.ones(len(A), 1, dtype=torch.float64)], 1)
                Mprev = None if self.M[l] is None else self.M[l].double().numpy()
                Mnew = gpm_update_basis(Mprev, A.numpy().T, self._th(l))
                self.M[l] = torch.as_tensor(Mnew, dtype=self.dtype) if Mnew.shape[1] > 0 else None
                self.train_flops += 2.0 * A.shape[0] * A.shape[1] ** 2
        self.cur.clear()
        self.saturation_log.append(self.saturation())

    def saturation(self) -> list[float]:
        out = []
        for l, L in enumerate(self.net.layers):
            d = L.in_features + (1 if L.bias is not None else 0)
            out.append(0.0 if self.M[l] is None else self.M[l].shape[1] / d)
        return out

    def transient_samples(self) -> int:
        return self.cur.size

    def _extra_state(self):
        return {"M": [m if m is not None else np.zeros((0, 0)) for m in self.M], "cur": self.cur.buf.state(),
                "log": self._log_state()}

    def _load_extra(self, d):
        self.M = [None if (m.numel() == 0) else m for m in d["M"]]
        self.cur.buf.load(d["cur"])
        self._log_load(d["log"])

    def config(self):
        th = list(self.threshold) if isinstance(self.threshold, (list, tuple)) else self.threshold
        return {**super().config(), "proj": self.proj, "threshold": th, "gpm_samples": self.gpm_samples}

    def notes(self):
        sat = ",".join(f"{s:.2f}" for s in self.saturation())
        return f"persists per-layer input bases (saturation {sat}); proj={self.proj}"
