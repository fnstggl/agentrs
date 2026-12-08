"""Evolve-and-repair: shared representation evolves freely; protected outputs are restored EXACTLY at every commit
(task boundary) by an equality-constrained analytic solve of the linear head on stored probes (Q7 / Q10 probe).

At end_task, with H_N the head inputs of the just-finished task, Y0_N = current head outputs on them (just-trained
behaviour to keep as well as possible), H_P the head inputs of all stored probes under the CURRENT body and Y_P their
stored outputs:
    W* = argmin ||H_N W^T - Y0_N||^2 + lam ||W - W0||^2   s.t.  H_P W^T = Y_P          (KKT closed form)
Feasible for arbitrary Y_P iff H_P has full row rank (n_P <= d_head + 1). Guarantee: protected probe outputs are exact
(up to the solve's floating-point error) at every commit point; between commits (during a task) they drift. Nothing
protects non-probe inputs of old tasks (Thm A3 does not apply: the body is unconstrained).
"""
from __future__ import annotations

import numpy as np
import torch

from learners import H3Learner


class RepairLearner(H3Learner):
    def __init__(self, *a, m_probes: int = 10, lam: float = 1e-3, **kw):
        kw.setdefault("hidden", (256, 1024))
        super().__init__(*a, protect="none", **kw)
        self.m_probes, self.lam = m_probes, lam
        self.P_x: list[np.ndarray] = []
        self.P_y: list[np.ndarray] = []

    def end_task(self, task_id=None):
        X = np.unique(np.concatenate(self.buf_x), axis=0)     # distinct task inputs (multi-epoch streams)
        if len(X) > self.cfg["protect_max"]:
            X = X[self.rng.choice(len(X), self.cfg["protect_max"], replace=False)]
        W = self.net.W[-1]
        rec = {"ctx": self.cur_ctx}
        with torch.no_grad():
            _, insN = self.net.forward(X, return_inputs=True)
            HN = insN[-1]
            Y0 = HN @ W.T
            if self.P_x:
                PX = np.concatenate(self.P_x)
                PY = torch.as_tensor(np.concatenate(self.P_y))
                _, insP = self.net.forward(PX, return_inputs=True)
                HP = insP[-1]
                rec["probe_drift_before_repair"] = float((HP @ W.T - PY).abs().max() / PY.abs().max())
                d = HN.shape[1]
                A = HN.T @ HN + self.lam * torch.eye(d, dtype=HN.dtype)
                B = HN.T @ Y0 + self.lam * W.T
                L = torch.linalg.cholesky(A)
                AiB = torch.cholesky_solve(B, L)
                AiHPt = torch.cholesky_solve(HP.T.contiguous(), L)
                G = HP @ AiHPt
                rhs = HP @ AiB - PY
                Lam = torch.linalg.lstsq(G, rhs).solution
                Xs = AiB - AiHPt @ Lam
                W.copy_(Xs.T)
                rec["probe_resid_after_repair"] = float((HP @ W.T - PY).abs().max() / PY.abs().max())
                rec["n_probes"] = len(PX)
                rec["head_width"] = d
            idx = self.rng.choice(len(X), min(self.m_probes, len(X)), replace=False)
            out = self.net.forward(X[idx])
        self.P_x.append(X[idx].copy())
        self.P_y.append(out.numpy().copy())
        self.audit.append((X[idx].copy(), None, out.numpy().copy()))
        self.log.append(rec)
        self.opt.reset()
        self.cur_ctx += 1
        self.buf_x, self.buf_y = [], []

    def resources(self) -> dict:
        r = super().resources()
        pb = sum(x.nbytes for x in self.P_x) + sum(y.nbytes for y in self.P_y)
        r["persistent_bytes"] += pb
        r["stored_samples"] = sum(len(x) for x in self.P_x)
        r["probe_bytes"] = pb
        return r
