"""Model-based control on the causal worlds (clr.worlds): online world models, a CEM/MPC planner with an optional
uncertainty penalty, model-free and random baselines, and the continual control evaluator R[t, i].

Reproduction target: Liu, Fu, Du, Lee, Lin, "Continual Reinforcement Learning by Planning with Online World Models",
ICML 2025 (PMLR 267:38397-38423; arXiv 2507.09177) — "OA": a shallow world model y = W phi(x), x = [s, a],
y = s' - s, phi = Losse sparse features (random Gaussian projection, sigmoid, soft binning into Lambda bins; Liu, Du,
Lee, Lin, ICLR 2024, arXiv 2401.13034), W updated online by Follow-The-Leader (ridge on ALL past data through the
sufficient statistics A = sum phi phi^T, B = sum phi y^T; Eq. 4 of the paper: a sparse block update of the rows of W
that the new sample activates), and a CEM model-predictive-control planner with the reward function GIVEN to the agent.
Deviations from the paper are listed in results/worlds/REPORT.md (no colored noise; small env; CPU budget).

World-model API used by the planner: any object with `observe(X, Y)` and `predict(X) -> Y` (clr Learner protocol);
`predict_var(X) -> (n,)` is used for the uncertainty penalty when present.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import linalg as sla

from .analytic import AnalyticLearner, FeatureMap
from .core import Array, BaseLearner, nbytes_of
from .worlds import CausalEnv, ControlStream, ControlTask, ObjectiveBank, WorldFamily


# =====================================================================================================================
# World models
# =====================================================================================================================
class LosseFeatures:
    """Locality-sensitive sparse encoding (as described in Liu et al. 2025 Sec. 4.1 / App. A.1, ICLR-2024 Losse):
    p = sigmoid(x P), P ~ N(0, scale^2 / in_dim); each of the d entries of p in (0, 1) is soft-binned onto Lambda
    equally spaced edges (linear interpolation between the two neighbouring edges), giving D = d * Lambda features
    with exactly 2d non-zeros per input."""

    def __init__(self, in_dim: int, d: int = 200, n_bins: int = 9, scale: float = 1.0, seed: int = 0):
        r = np.random.default_rng(seed)
        self.in_dim, self.d, self.L, self.scale, self.seed = in_dim, d, n_bins, scale, seed
        self.P = r.standard_normal((in_dim, d)) * (scale / np.sqrt(in_dim))
        self.D = d * n_bins

    def encode(self, X: Array) -> tuple[Array, Array]:
        """Return (idx (B, 2d) feature indices, val (B, 2d) values)."""
        p = 1.0 / (1.0 + np.exp(-(np.asarray(X, float) @ self.P)))
        pos = p * (self.L - 1)
        lo = np.minimum(np.floor(pos).astype(int), self.L - 2)
        fr = pos - lo
        base = np.arange(self.d) * self.L
        idx = np.concatenate([base + lo, base + lo + 1], axis=1)
        val = np.concatenate([1.0 - fr, fr], axis=1)
        return idx, val

    def sparse(self, X: Array):
        from scipy import sparse as sp
        idx, val = self.encode(X)
        B, K = idx.shape
        return sp.csr_matrix((val.ravel(), idx.ravel(), np.arange(0, B * K + 1, K)), shape=(B, self.D))

    def dense(self, X: Array) -> Array:
        idx, val = self.encode(X)
        Z = np.zeros((len(X), self.D))
        np.put_along_axis(Z, idx, val, axis=1)
        return Z


class LosseFTL(BaseLearner):
    """OA world model: Losse features + Follow-The-Leader ridge, y = W^T phi(x).

    mode='sparse' (faithful to Eq. 4 of Liu et al. 2025): per sample, A_ss += phi_s phi_s^T, B_s += phi_s y^T, then
        W_s <- (A_ss + reg I)^{-1} (B_s - A_{s,~s} W_{~s})     (s = active indices of the new sample)
    i.e. one exact block-coordinate step on the cumulative ridge objective (no stored data, O(K^3) per sample).
    mode='exact': same statistics, W = (A + reg I)^{-1} B solved on demand (= joint ridge on all data seen).
    `reg` = 1/lambda of the paper (0.005 there). gamma < 1 discounts old statistics (deliberate forgetting, for
    revision tests; NOT part of OA)."""

    def __init__(self, in_dim: int, out_dim: int, d: int = 200, n_bins: int = 9, reg: float = 0.005,
                 mode: str = "sparse", scale: float = 1.0, gamma: float = 1.0, seed: int = 0,
                 name: Optional[str] = None):
        super().__init__()
        self.f = LosseFeatures(in_dim, d, n_bins, scale, seed)
        self.out_dim, self.reg, self.mode, self.gamma = out_dim, reg, mode, gamma
        D = self.f.D
        self.A = np.zeros((D, D))
        self.B = np.zeros((D, out_dim))
        self.W = np.zeros((D, out_dim))
        self._dirty = False
        self.name = name or f"OA-LosseFTL[{mode},d={d},L={n_bins},reg={reg}" + (f",g={gamma}]" if gamma < 1 else "]")

    def observe(self, x, y, task_id=None):
        idx, val = self.f.encode(x)
        Y = np.asarray(y, float).reshape(len(x), -1)
        K = idx.shape[1]
        for i in range(len(x)):
            s, v = idx[i], val[i]
            if self.gamma < 1.0:
                self.A *= self.gamma
                self.B *= self.gamma
            self.A[np.ix_(s, s)] += np.outer(v, v)
            self.B[s] += np.outer(v, Y[i])
            if self.mode == "sparse":
                Ass = self.A[np.ix_(s, s)] + self.reg * np.eye(K)
                rhs = self.B[s] - self.A[s] @ self.W + self.A[np.ix_(s, s)] @ self.W[s]
                self.W[s] = sla.solve(Ass, rhs, assume_a="pos", check_finite=False)
        if self.mode == "exact":
            self._dirty = True
        self.n_observed += len(x)
        self.train_flops += len(x) * (K ** 3 / 3 + 2 * K * self.f.D * self.out_dim if self.mode == "sparse" else K * K)

    def _solve(self) -> None:
        if self._dirty:
            Areg = self.A + self.reg * np.eye(self.f.D)
            self.W = sla.cho_solve(sla.cho_factor(Areg, lower=True, check_finite=False), self.B, check_finite=False)
            self.train_flops += self.f.D ** 3 / 3
            self._dirty = False

    def predict(self, x, task_id=None):
        self._solve()
        return self.f.sparse(x) @ self.W

    def exact_W(self) -> Array:
        Areg = self.A + self.reg * np.eye(self.f.D)
        return sla.cho_solve(sla.cho_factor(Areg, lower=True), self.B)

    def state_dict(self) -> dict:
        return {"A": self.A, "B": self.B, "W": self.W, "P": self.f.P, "cfg": {"mode": self.mode, "reg": self.reg,
                                                                            "gamma": self.gamma}}

    def load_state_dict(self, sd: dict) -> None:
        self.A, self.B, self.W = sd["A"].copy(), sd["B"].copy(), sd["W"].copy()
        self._dirty = self.mode == "exact"

    def resources(self) -> dict:
        D, k = self.f.D, self.out_dim
        return {"n_params_total": D * k, "n_params_active": 2 * self.f.d * k, "persistent_bytes": nbytes_of(self.A)
                + nbytes_of(self.B) + nbytes_of(self.W), "stored_samples": 0, "train_flops": self.train_flops,
                "notes": "A is D x D dense here (the paper exploits sparsity); P regenerated from seed"}


class RidgeWM(AnalyticLearner):
    """clr.AnalyticLearner (random features + exact cumulative ridge) with predictive variance for the planner's
    uncertainty penalty: var(x) = phi^T (lam I + S)^{-1} phi (cached inverse Cholesky factor)."""

    def __init__(self, fmap: FeatureMap, out_dim: int, lam: float = 1.0, gamma: float = 1.0, name: Optional[str] = None):
        super().__init__(fmap, out_dim, lam=lam, gamma=gamma, name=name)
        self._Linv = None
        self._Linv_n = -1

    def predict_var(self, x) -> Array:
        if self._Linv is None or self._Linv_n != self.stats.n:
            c, low = self.stats._factor()
            L = np.tril(c) if low else np.triu(c).T
            self._Linv = sla.solve_triangular(L, np.eye(len(L)), lower=True)
            self._Linv_n = self.stats.n
        V = self.fmap(x) @ self._Linv.T
        return (V * V).sum(1)


class MLPLearner(BaseLearner):
    """Deep world-model baseline: MLP trained online by Adam. replay=0: sequential fine-tuning on a FIFO window of
    the most recent data (cleared at task boundaries when known); replay>0: plus a reservoir buffer of that capacity
    (half of every minibatch). `steps` Adam steps per observe() call."""

    def __init__(self, in_dim: int, out_dim: int, hidden: Sequence[int] = (200, 200, 200), lr: float = 1e-3,
                 steps: int = 20, batch: int = 64, replay: int = 0, window: int = 2000, seed: int = 0,
                 name: Optional[str] = None):
        super().__init__()
        import torch
        self.torch = torch
        self.gen = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        layers, d = [], in_dim
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]
            d = h
        layers.append(torch.nn.Linear(d, out_dim))
        self.net = torch.nn.Sequential(*layers).float()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.steps, self.batch, self.replay, self.window = steps, batch, replay, window
        self.rng = np.random.default_rng(seed)
        self.win_x: list = []
        self.win_y: list = []
        self.res_x: Optional[Array] = None
        self.res_y: Optional[Array] = None
        self.n_seen = 0
        self.out_dim = out_dim
        self.name = name or (f"MLP-replay{replay}" if replay else "MLP-finetune")

    def _reservoir(self, x: Array, y: Array) -> None:
        if self.res_x is None:
            self.res_x = np.zeros((self.replay, x.shape[1]))
            self.res_y = np.zeros((self.replay, y.shape[1]))
        for i in range(len(x)):
            if self.n_seen < self.replay:
                self.res_x[self.n_seen], self.res_y[self.n_seen] = x[i], y[i]
            else:
                j = int(self.rng.integers(0, self.n_seen + 1))
                if j < self.replay:
                    self.res_x[j], self.res_y[j] = x[i], y[i]
            self.n_seen += 1

    def observe(self, x, y, task_id=None):
        torch = self.torch
        x = np.asarray(x, float)
        y = np.asarray(y, float).reshape(len(x), -1)
        self.win_x.extend(x)
        self.win_y.extend(y)
        if len(self.win_x) > self.window:
            self.win_x, self.win_y = self.win_x[-self.window:], self.win_y[-self.window:]
        if self.replay:
            self._reservoir(x, y)
        WX, WY = np.asarray(self.win_x), np.asarray(self.win_y)
        nres = min(self.n_seen, self.replay) if self.replay else 0
        for _ in range(self.steps):
            bw = self.batch // 2 if nres else self.batch
            i = self.rng.integers(0, len(WX), bw)
            xb, yb = WX[i], WY[i]
            if nres:
                j = self.rng.integers(0, nres, self.batch - bw)
                xb = np.concatenate([xb, self.res_x[j]])
                yb = np.concatenate([yb, self.res_y[j]])
            xb_t, yb_t = torch.from_numpy(xb.astype(np.float32)), torch.from_numpy(yb.astype(np.float32))
            loss = ((self.net(xb_t) - yb_t) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        npar = sum(p.numel() for p in self.net.parameters())
        self.train_flops += 6.0 * npar * self.batch * self.steps
        self.n_observed += len(x)

    def end_task(self, task_id=None):
        self.win_x, self.win_y = [], []

    def predict(self, x, task_id=None):
        with self.torch.no_grad():
            return self.net(self.torch.from_numpy(np.asarray(x, np.float32))).numpy().astype(float)

    def state_dict(self) -> dict:
        return {"net": {k: v.numpy().copy() for k, v in self.net.state_dict().items()},
                "res_x": self.res_x, "res_y": self.res_y}

    def load_state_dict(self, sd: dict) -> None:
        self.net.load_state_dict({k: self.torch.from_numpy(v) for k, v in sd["net"].items()})

    def resources(self) -> dict:
        npar = sum(p.numel() for p in self.net.parameters())
        stored = min(self.n_seen, self.replay) if self.replay else 0
        return {"n_params_total": npar, "n_params_active": npar,
                "persistent_bytes": npar * 4 + (nbytes_of(self.res_x) + nbytes_of(self.res_y) if self.replay else 0),
                "stored_samples": stored, "train_flops": self.train_flops}


class MechLibLearner(BaseLearner):
    """Architecture-G prototype: an expandable library of per-variable mechanism modules, allocated by FUNCTIONAL
    novelty (no context, no ground truth). Each module is an exact cumulative ridge (RidgeStats) over shared fixed
    random features of x = [s, a]. At a task boundary, for every output variable j the task's data is scored by each
    existing module of j: if the best module's MSE <= tau * (2-fold cross-validated MSE of a fresh fit on the task
    data), the data is merged into that module (exact statistics update); otherwise a new module is allocated.
    Test-time routing uses the per-task assignment (ORACLE task id at test: report as oracle-routed only).
    Growth = number of modules; it should track the number of distinct (variable, mechanism) pairs, not tasks."""

    def __init__(self, in_dim: int, out_dim: int, d: int = 300, lam: float = 1e-2, tau: float = 1.5, seed: int = 0,
                 ctx_layout: Optional[tuple] = None, name: Optional[str] = None):
        """ctx_layout=(n_state, n_action, code_dim): x = [s, a, code_1..code_n]; modules then see only [s, a] and
        test-time routing is TASK-AGNOSTIC: variable j is routed to the module last associated (during training)
        with its observed code (nearest stored code); unknown codes fall back to the provisional fit."""
        super().__init__()
        from .analytic import RidgeStats
        self._RS = RidgeStats
        self.ctx_layout = ctx_layout
        self.code_map: list = [[] for _ in range(out_dim)]
        fin = in_dim if ctx_layout is None else ctx_layout[0] + ctx_layout[1]
        self.fm = FeatureMap("rff", fin, d, seed=seed + 11)
        self.lam, self.tau, self.out_dim = lam, tau, out_dim
        self.modules: list[list] = [[] for _ in range(out_dim)]
        self.assign: dict = {}
        self.bx: list = []
        self.by: list = []
        self._prov = None
        self.name = name or f"MechLib[rff{d},tau={tau}]"

    def observe(self, x, y, task_id=None):
        self.bx.append(np.asarray(x, float))
        self.by.append(np.asarray(y, float).reshape(len(x), -1))
        self._prov = None
        self.n_observed += len(x)

    def _cv_mse(self, Z: Array, y: Array) -> float:
        n = len(Z)
        h = n // 2
        errs = []
        for tr, te in ((slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))):
            st = self._RS(Z.shape[1], 1, self.lam)
            st.update(Z[tr], y[tr])
            errs.append(float(((st.predict(Z[te])[:, 0] - y[te]) ** 2).mean()))
        return float(np.mean(errs))

    def _sa(self, X: Array) -> Array:
        return X if self.ctx_layout is None else X[:, :self.ctx_layout[0] + self.ctx_layout[1]]

    def _code(self, X: Array, j: int) -> Array:
        n, m, c = self.ctx_layout
        return X[:, n + m + j * c:n + m + (j + 1) * c]

    def end_task(self, task_id=None):
        if not self.bx:
            return
        X, Y = np.concatenate(self.bx), np.concatenate(self.by)
        Z = self.fm(self._sa(X))
        a = []
        for j in range(self.out_dim):
            y = Y[:, j]
            ref = self._cv_mse(Z, y)
            errs = [float(((st.predict(Z)[:, 0] - y) ** 2).mean()) for st in self.modules[j]]
            if errs and min(errs) <= self.tau * ref:
                k = int(np.argmin(errs))
            else:
                self.modules[j].append(self._RS(Z.shape[1], 1, self.lam))
                k = len(self.modules[j]) - 1
            self.modules[j][k].update(Z, y)
            a.append(k)
            if self.ctx_layout is not None:
                code = self._code(X, j).mean(0)
                self.code_map[j] = [(c0, k0) for c0, k0 in self.code_map[j] if np.abs(c0 - code).max() > 1e-9]
                self.code_map[j].append((code, k))
        self.train_flops += 2.0 * len(Z) * Z.shape[1] ** 2 * (1 + self.out_dim)
        self.assign[task_id] = a
        self.bx, self.by, self._prov = [], [], None

    def _provisional(self, Z: Array) -> Array:
        if self.bx:                                 # current task before its boundary: provisional fit
            if self._prov is None:
                self._prov = self._RS(Z.shape[1], self.out_dim, self.lam)
                self._prov.update(self.fm(self._sa(np.concatenate(self.bx))), np.concatenate(self.by))
            return self._prov.predict(Z)
        return np.zeros((len(Z), self.out_dim))

    def predict(self, x, task_id=None):
        x = np.asarray(x, float)
        Z = self.fm(self._sa(x))
        if task_id is not None and task_id in self.assign:
            return np.column_stack([self.modules[j][k].predict(Z)[:, 0] for j, k in enumerate(self.assign[task_id])])
        if self.ctx_layout is None:
            return self._provisional(Z)
        out = np.zeros((len(x), self.out_dim))
        prov = None
        for j in range(self.out_dim):
            cj = self._code(x, j)
            if not self.code_map[j]:
                route = np.full(len(x), -1)
            else:
                C = np.stack([c0 for c0, _ in self.code_map[j]])
                D = ((cj[:, None, :] - C[None]) ** 2).sum(-1)
                nn = D.argmin(1)
                route = np.where(D[np.arange(len(x)), nn] < 1e-6, np.array([k0 for _, k0 in self.code_map[j]])[nn], -1)
            for k in np.unique(route):
                idx = route == k
                if k < 0:
                    if prov is None:
                        prov = self._provisional(Z)
                    out[idx, j] = prov[idx, j]
                else:
                    out[idx, j] = self.modules[j][int(k)].predict(Z[idx])[:, 0]
        return out

    def n_modules(self) -> int:
        return int(sum(len(m) for m in self.modules))

    def purity(self, true_mech_by_task: Sequence) -> dict:
        """Evaluator only: purity = fraction of (task, variable) assignments whose true mechanism is the majority
        mechanism of its module; splits = modules per distinct true (variable, mechanism) pair."""
        from collections import Counter, defaultdict
        content = defaultdict(Counter)
        for tid, a in self.assign.items():
            for j, k in enumerate(a):
                content[(j, k)][int(true_mech_by_task[tid][j])] += 1
        total = sum(sum(c.values()) for c in content.values())
        maj = sum(max(c.values()) for c in content.values())
        pairs = {(j, m) for (j, _), c in content.items() for m in c}
        return {"purity": maj / max(total, 1), "modules_per_true_pair": len(content) / max(len(pairs), 1)}

    def state_dict(self) -> dict:
        return {"modules": [[st.state_dict() for st in mods] for mods in self.modules], "assign": self.assign,
                "fmap": self.fm.config()}

    def load_state_dict(self, sd: dict) -> None:
        raise NotImplementedError

    def resources(self) -> dict:
        nm = self.n_modules()
        d = self.fm.dim
        return {"n_params_total": nm * d, "n_params_active": self.out_dim * d, "n_modules": nm,
                "persistent_bytes": nm * (d * d + d) * 8, "stored_samples": 0, "train_flops": self.train_flops}


class TrueDeltaModel:
    """The TRUE mechanisms exposed through the learned-model API (x = [s, a] -> expected delta s), for tests:
    only valid for fully observed, delay-free families (the input carries the whole state)."""

    name = "true-model"

    def __init__(self, family: WorldFamily, mech_ids: Array):
        assert family.nh == 0 and family.spec.delay == 0
        self.f, self.mech_ids = family, np.asarray(mech_ids)

    def observe(self, x, y, task_id=None):
        pass

    def predict(self, x, task_id=None):
        S = x[:, :self.f.n]
        A = x[:, self.f.n:self.f.n + self.f.m]
        return self.f.step(self.mech_ids, S, A, noise=False) - S


# =====================================================================================================================
# CEM / MPC planner (batched over environments)
# =====================================================================================================================
@dataclasses.dataclass
class PlannerCfg:
    pop: int = 100
    horizon: int = 10
    iters: int = 3
    elite_frac: float = 0.1
    init_std: float = 0.6
    min_std: float = 0.05
    unc_beta: float = 0.0          # reward penalty beta * sqrt(predictive var) per step (0 = off)
    shift: bool = True             # warm-start from the previous step's plan (shift-initialisation)


class CEMPlanner:
    """Cross-entropy-method MPC. step_fn(S (E, N, ds), A (E, N, m)) -> (S' (E, N, ds), penalty (E, N) or None);
    reward_fn(S' (E, N, ds), A) -> (E, N). Returns the first action of the best sampled sequence (elite memory)."""

    def __init__(self, cfg: PlannerCfg, m: int, seed: int = 0):
        self.cfg, self.m = cfg, m
        self.rng = np.random.default_rng(seed)
        self.mean: Optional[Array] = None

    def reset(self, E: int) -> None:
        self.mean = np.zeros((E, self.cfg.horizon, self.m))

    def plan(self, S0: Array, step_fn, reward_fn) -> Array:
        c = self.cfg
        E = len(S0)
        if self.mean is None or len(self.mean) != E:
            self.reset(E)
        mu = self.mean
        sd = np.full_like(mu, c.init_std)
        n_el = max(1, int(round(c.elite_frac * c.pop)))
        best_ret = np.full(E, -np.inf)
        best_seq = mu.copy()
        for _ in range(c.iters):
            A = np.clip(mu[:, None] + sd[:, None] * self.rng.standard_normal((E, c.pop, c.horizon, self.m)), -1, 1)
            A[:, 0] = np.clip(mu, -1, 1)                     # always evaluate the current mean
            S = np.repeat(S0[:, None], c.pop, axis=1)
            ret = np.zeros((E, c.pop))
            for h in range(c.horizon):
                S, pen = step_fn(S, A[:, :, h])
                ret += reward_fn(S, A[:, :, h])
                if pen is not None:
                    ret -= pen
            el = np.argsort(-ret, axis=1)[:, :n_el]
            elites = np.take_along_axis(A, el[:, :, None, None], axis=1)
            mu = elites.mean(1)
            sd = np.maximum(elites.std(1), c.min_std)
            top = el[:, 0]
            r_top = ret[np.arange(E), top]
            better = r_top > best_ret
            best_ret = np.where(better, r_top, best_ret)
            best_seq[better] = A[np.arange(E), top][better]
        if c.shift:
            self.mean = np.concatenate([best_seq[:, 1:], np.zeros((E, 1, self.m))], axis=1)
        else:
            self.mean = np.zeros_like(mu)
        return best_seq[:, 0]


def learned_step_fn(model, ctx: Array, clip: float, unc_beta: float = 0.0):
    """Roll a learned delta-model: S' = clip(S + model([S, A, ctx])). ctx: (E, c)."""
    has_var = unc_beta > 0 and hasattr(model, "predict_var")

    def step(S: Array, A: Array):
        E, N, n = S.shape
        parts = [S.reshape(E * N, n), A.reshape(E * N, -1)]
        if ctx.shape[1]:
            parts.append(np.repeat(ctx, N, axis=0))
        X = np.concatenate(parts, 1)
        Sn = np.clip(S + model.predict(X).reshape(E, N, n), -clip, clip)
        pen = unc_beta * np.sqrt(np.maximum(model.predict_var(X), 0)).reshape(E, N) if has_var else None
        return Sn, pen
    return step


def true_step_fn(family: WorldFamily, mech_ids: Array):
    """Noise-free true model on FULL states (hidden variables and action queue included): the oracle's model."""
    def step(S: Array, A: Array):
        E, N, ds = S.shape
        mid = np.repeat(np.asarray(mech_ids), N, axis=0)
        Sn = family.step(mid, S.reshape(E * N, ds), A.reshape(E * N, -1), noise=False)
        return Sn.reshape(E, N, ds), None
    return step


# =====================================================================================================================
# Agents
# =====================================================================================================================
class ModelBasedAgent:
    """Planner + online world model (OA when the model is LosseFTL). The reward function of each task is given."""

    def __init__(self, model, planner: PlannerCfg, family: WorldFamily, explore_std: float = 0.2, seed: int = 0,
                 name: Optional[str] = None):
        self.model, self.pcfg, self.f = model, planner, family
        self.planner = CEMPlanner(planner, family.m, seed)
        self.explore_std = explore_std
        self.rng = np.random.default_rng(seed + 1)
        self.name = name or (getattr(model, "name", type(model).__name__)
                             + (f"+unc{planner.unc_beta}" if planner.unc_beta else ""))

    def begin_episode(self, E: int) -> None:
        self.planner.reset(E)

    def act(self, obs: Array, tasks: Sequence[ControlTask], explore: bool) -> Array:
        ctx = np.stack([t.ctx for t in tasks]) if len(tasks[0].ctx) else np.zeros((len(tasks), 0))
        bank = ObjectiveBank([t.objective for t in tasks])
        step = learned_step_fn(self.model, ctx, self.f.spec.clip, self.pcfg.unc_beta)
        a = self.planner.plan(obs, step, bank.reward)
        if explore and self.explore_std > 0:
            a = np.clip(a + self.explore_std * self.rng.standard_normal(a.shape), -1, 1)
        return a

    def observe(self, X: Array, Y: Array, R: Array, X_next_obs: Array, tasks) -> None:
        self.model.observe(X, Y)

    def end_task(self) -> None:
        if hasattr(self.model, "end_task"):
            self.model.end_task()

    def resources(self) -> dict:
        return self.model.resources() if hasattr(self.model, "resources") else {}


class RandomAgent:
    name = "random"

    def __init__(self, family: WorldFamily, seed: int = 0):
        self.f, self.rng = family, np.random.default_rng(seed)

    def begin_episode(self, E):
        pass

    def act(self, obs, tasks, explore):
        return self.rng.uniform(-1, 1, (len(obs), self.f.m))

    def observe(self, *a):
        pass

    def end_task(self):
        pass

    def resources(self):
        return {"n_params_total": 0, "persistent_bytes": 0}


class FQIAgent:
    """Model-free baseline: linear Q(s, a) = w^T psi(s, a) over random Fourier features, greedy over the action grid
    {-1, 0, 1}^m. After every episode, fitted-Q iteration on the CURRENT task's transitions with a proximal ridge
    anchor to the previous weights (policy fine-tuning: one Q for all tasks, no objective input, no task id).
    Rewards are the observed rewards of the current task."""

    def __init__(self, family: WorldFamily, d: int = 400, gamma: float = 0.9, lam: float = 1.0, iters: int = 20,
                 eps: float = 0.2, scale: float = 1.0, seed: int = 0, name: str = "MF-FQI-finetune"):
        self.f = family
        m = family.m
        g = np.array(np.meshgrid(*[[-1.0, 0.0, 1.0]] * m)).reshape(m, -1).T
        self.grid = g
        self.fm = FeatureMap("rff", family.n + m, d, seed=seed + 99, scale=scale)
        self.w = np.zeros(self.fm.dim)
        self.gamma, self.lam, self.iters, self.eps = gamma, lam, iters, eps
        self.rng = np.random.default_rng(seed)
        self.buf: list = []
        self.name = name

    def _q(self, S: Array) -> Array:
        E = len(S)
        G = len(self.grid)
        X = np.concatenate([np.repeat(S, G, 0), np.tile(self.grid, (E, 1))], 1)
        return (self.fm(X) @ self.w).reshape(E, G)

    def begin_episode(self, E):
        pass

    def act(self, obs, tasks, explore):
        a = self.grid[np.argmax(self._q(obs), 1)]
        if explore:
            rnd = self.rng.random(len(obs)) < self.eps
            a[rnd] = self.rng.uniform(-1, 1, (int(rnd.sum()), self.f.m))
        return a

    def observe(self, X, Y, R, X_next_obs, tasks):
        n, m = self.f.n, self.f.m
        self.buf.append((X[:, :n], X[:, n:n + m], R, X_next_obs))
        S = np.concatenate([b[0] for b in self.buf])
        A = np.concatenate([b[1] for b in self.buf])
        Rw = np.concatenate([b[2] for b in self.buf])
        Sn = np.concatenate([b[3] for b in self.buf])
        Z = self.fm(np.concatenate([S, A], 1))
        G = Z.T @ Z + self.lam * np.eye(Z.shape[1])
        cf = sla.cho_factor(G, lower=True)
        w_prev = self.w.copy()
        for _ in range(self.iters):
            tgt = Rw + self.gamma * self._q(Sn).max(1)
            self.w = sla.cho_solve(cf, Z.T @ tgt + self.lam * w_prev)

    def end_task(self):
        self.buf = []

    def resources(self):
        return {"n_params_total": int(self.w.size), "n_params_active": int(self.w.size),
                "persistent_bytes": int(self.w.nbytes), "stored_samples": 0}


# =====================================================================================================================
# Episodes, calibration (oracle / random) and the continual control evaluator
# =====================================================================================================================
def run_episodes(family: WorldFamily, tasks: Sequence[ControlTask], inits: Array, ep_len: int, policy,
                 seed: int, obs_noise: float = 0.0, on_transition=None) -> Array:
    """Run one episode per row of `inits` (task of row e = tasks[e]); policy(obs, S_full) -> actions.
    Returns undiscounted true returns (E,). on_transition(X, Y, R, obs_next) receives learner-visible data."""
    mech = np.stack([t.mech_ids for t in tasks])
    env = CausalEnv(family, mech, obs_noise=obs_noise, seed=seed)
    obs = env.reset(inits)
    bank = ObjectiveBank([t.objective for t in tasks])
    ctx = np.stack([t.ctx for t in tasks]) if len(tasks[0].ctx) else np.zeros((len(tasks), 0))
    ret = np.zeros(len(tasks))
    for _ in range(ep_len):
        A = policy(obs, env.S)
        before, obs_next = env.step(A)
        r = bank.reward(env.true_obs(), A)
        ret += r
        if on_transition is not None:
            on_transition(np.concatenate([before, A, ctx], 1), obs_next - before, bank.reward(obs_next, A), obs_next)
        obs = obs_next
    return ret


def oracle_policy(family: WorldFamily, tasks: Sequence[ControlTask], cfg: PlannerCfg, seed: int):
    planner = CEMPlanner(cfg, family.m, seed)
    mech = np.stack([t.mech_ids for t in tasks])
    bank = ObjectiveBank([t.objective for t in tasks])
    step = true_step_fn(family, mech)
    reward = lambda S, A: bank.reward(S[..., :family.n], A)
    return lambda obs, S_full: planner.plan(S_full, step, reward)


ORACLE_CFG = PlannerCfg(pop=300, horizon=10, iters=5)


def calibrate(stream: ControlStream, oracle_cfg: PlannerCfg = ORACLE_CFG, n_random: int = 4, seed: int = 0) -> None:
    """Store per-task oracle (true-model CEM with a larger budget, true full state) and random-policy returns in
    task.meta (mean over the task's fixed evaluation starts)."""
    tasks = stream.tasks + stream.unseen
    f = stream.family
    rows = [(t, e) for t in tasks for e in range(len(t.eval_inits))]
    T = [r[0] for r in rows]
    inits = np.stack([t.eval_inits[e] for t, e in rows])
    ro = run_episodes(f, T, inits, stream.ep_len, oracle_policy(f, T, oracle_cfg, seed), seed=seed + 1)
    rng = np.random.default_rng(seed + 2)
    rr = np.mean([run_episodes(f, T, inits, stream.ep_len, lambda o, s: rng.uniform(-1, 1, (len(o), f.m)),
                               seed=seed + 3 + k) for k in range(n_random)], axis=0)
    k = 0
    for t in tasks:
        ne = len(t.eval_inits)
        t.meta["ret_oracle"] = float(ro[k:k + ne].mean())
        t.meta["ret_random"] = float(rr[k:k + ne].mean())
        t.meta["valid"] = bool(_gap_ok(t.meta["ret_oracle"], t.meta["ret_random"]))
        k += ne


def _gap_ok(hi: float, lo: float) -> bool:
    return (hi - lo) >= max(10.0, 0.1 * abs(lo))


def normalized(ret: float, task: ControlTask) -> float:
    """(R - R_random) / (R_oracle - R_random); NaN when the oracle does not beat random by a clear margin (the task
    is then excluded from all means and counted as invalid)."""
    lo, hi = task.meta["ret_random"], task.meta["ret_oracle"]
    if not _gap_ok(hi, lo):
        return float("nan")
    return float((ret - lo) / (hi - lo))


@dataclasses.dataclass
class ControlCfg:
    train_rounds: int = 3          # training episodes per task (each run in n_par parallel envs)
    n_par: int = 2
    eval_every: int = 5
    eval_future: bool = False      # also evaluate not-yet-trained tasks (forward transfer); unseen always evaluated
    per_step_update: bool = False  # True: agent.observe after every env step (OA: FTL update each step)
    seed: int = 0


@dataclasses.dataclass
class ControlResult:
    agent: str
    stream: str
    R: Array                       # (rows, T) normalised return on trained tasks
    R_unseen: Array                # (rows, U) normalised return on unseen objective combinations
    R_raw: Array
    eval_rows: list
    diag: Array                    # (T,) normalised return on task t right after training on it
    train_return: Array            # (T,) mean normalised return of training episodes per task
    resources: list
    wall_s: float
    meta: dict

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("R", "R_unseen", "R_raw", "diag", "train_return"):
            d[k] = np.asarray(d[k]).tolist()
        return d


@dataclasses.dataclass(frozen=True)
class AgentView:
    """What an agent may see of a task: the reward function (given, as in OA) and the context observation.
    Never the variant, mechanism ids, parents or calibration returns."""
    objective: object
    ctx: Array


def _views(tasks: Sequence[ControlTask]) -> list:
    return [AgentView(t.objective, t.ctx) for t in tasks]


def _evaluate(agent, stream: ControlStream, tasks: Sequence[ControlTask], seed: int) -> Array:
    rows = [(t, e) for t in tasks for e in range(len(t.eval_inits))]
    T = [r[0] for r in rows]
    V = _views(T)
    inits = np.stack([t.eval_inits[e] for t, e in rows])
    agent.begin_episode(len(rows))
    ret = run_episodes(stream.family, T, inits, stream.ep_len, lambda o, s: agent.act(o, V, explore=False),
                       seed=seed)
    out, k = [], 0
    for t in tasks:
        ne = len(t.eval_inits)
        out.append(float(ret[k:k + ne].mean()))
        k += ne
    return np.array(out)


def run_control_stream(agent, stream: ControlStream, cfg: ControlCfg, log: Optional[Callable] = None
                       ) -> ControlResult:
    """Train the agent online on stream.tasks in order (cfg.train_rounds episodes of cfg.n_par envs per task, model
    updated after every episode), and every cfg.eval_every tasks evaluate it (no learning, no exploration) on every
    task trained so far (and future ones if eval_future) plus the unseen-objective tasks: R[t, i]. diag[t] is the
    evaluation of task t right after its own training."""
    if "ret_oracle" not in stream.tasks[0].meta:
        calibrate(stream)
    f = stream.family
    Tn = len(stream.tasks)
    t0 = time.time()
    rng = np.random.default_rng(cfg.seed)
    rows, rows_u, rows_raw, eval_rows, res = [], [], [], [], []
    diag = np.full(Tn, np.nan)
    train_ret = np.full(Tn, np.nan)
    unseen_raw: list = []
    for t, task in enumerate(stream.tasks):
        rets = []
        for rd in range(cfg.train_rounds):
            tasks = [task] * cfg.n_par
            V = _views(tasks)
            inits = f.sample_init(cfg.n_par, rng, "init")
            agent.begin_episode(cfg.n_par)
            buf: list = []

            def on_tr(X, Y, Rw, On):
                if cfg.per_step_update:
                    agent.observe(X, Y, Rw, On, V)
                else:
                    buf.append((X, Y, Rw, On))
            ret = run_episodes(f, tasks, inits, stream.ep_len, lambda o, s: agent.act(o, V, explore=True),
                               seed=int(rng.integers(2 ** 31)), on_transition=on_tr)
            if buf:
                agent.observe(*[np.concatenate([b[k] for b in buf]) for k in range(4)], V)
            rets.append(np.mean([normalized(r, task) for r in ret]))
        train_ret[t] = float(np.mean(rets)) if not np.all(np.isnan(rets)) else np.nan
        agent.end_task()
        if (t + 1) % cfg.eval_every == 0 or t == Tn - 1:
            ev = stream.tasks if cfg.eval_future else stream.tasks[:t + 1]
            raw = _evaluate(agent, stream, ev + stream.unseen, seed=cfg.seed * 1000 + t)
            row = np.full(Tn, np.nan)
            rraw = np.full(Tn, np.nan)
            for i, tk in enumerate(ev):
                row[tk.task_id] = normalized(raw[i], tk)
                rraw[tk.task_id] = raw[i]
            ru = np.array([normalized(raw[len(ev) + j], u) for j, u in enumerate(stream.unseen)])
            unseen_raw.append(raw[len(ev):].tolist())
            diag[t] = row[t]
            rows.append(row); rows_u.append(ru); rows_raw.append(rraw); eval_rows.append(t)
            res.append(agent.resources())
            if log:
                log(f"[{agent.name}] t={t} mean_seen={np.nanmean(row[:t + 1]):.3f} last={row[t]:.3f} "
                    f"unseen={ru.mean() if len(ru) else float('nan'):.3f} ({time.time() - t0:.0f}s)")
    return ControlResult(agent.name, stream.name, np.array(rows), np.array(rows_u), np.array(rows_raw), eval_rows,
                         diag, train_ret, res, time.time() - t0,
                         meta={"cfg": dataclasses.asdict(cfg), "stream_meta_seed": stream.meta["seed"],
                               "R_unseen_raw": unseen_raw})


def control_summary(r: ControlResult) -> dict:
    """Final-row metrics. 'just_trained' uses the evaluation right after a task when that row exists (tasks at eval
    points), forgetting = max over evaluated rows minus final, per task."""
    R = r.R
    fin = R[-1]
    T = len(fin)
    best = np.nanmax(R, axis=0)
    forg = best - fin
    old = np.arange(T) < r.eval_rows[-1]
    return {"agent": r.agent, "acc_final": float(np.nanmean(fin)), "acc_final_min": float(np.nanmin(fin)),
            "n_valid_tasks": int(np.sum(~np.isnan(fin))), "n_tasks": int(T),
            "acc_final_p10": float(np.nanquantile(fin, 0.1)),
            "forgetting_mean": float(np.nanmean(forg[old])) if old.any() else 0.0,
            "forgetting_max": float(np.nanmax(forg[old])) if old.any() else 0.0,
            "unseen_final": float(np.nanmean(r.R_unseen[-1])) if r.R_unseen.size else float("nan"),
            "unseen_mean_over_rows": float(np.nanmean(r.R_unseen)) if r.R_unseen.size else float("nan"),
            "train_return_mean": float(np.nanmean(r.train_return)),
            "just_trained_mean": float(np.nanmean(r.diag)), "wall_s": r.wall_s,
            "resources_final": r.resources[-1] if r.resources else {}}
