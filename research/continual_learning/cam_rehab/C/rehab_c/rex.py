"""REX-CAM at research scale: SYN-SIMPLE's minimal CAM learner (reviews/R3/SYN-SIMPLE/DESIGN.md §1, §7.2).

Parts (as designed; research-scale sizes and the deviations are listed in the REHAB-C manifests):
  * input x: the public decision vector of each proposal — current observation (4), goal (6), the proposal (2), the
    last two transitions of the episode (action 2 + observation change 4, each) and the decision index — d = 25.
    REX does not parse x (no regime / task parsing); the history columns carry the regime evidence.
  * psi(x): fixed seeded ReLU random features (width R), content-hashed.
  * working encoder E_w (MLP d -> H -> H, ReLU) + one linear head per context, trained by Adam on the incoming rows
    plus as many archive rows (never the validation slice); deployed snapshot E_v changes only at a gated commit.
  * readout library: per context c exact float64 ridge statistics A_c = sum z z^T, B_c = sum z t^T over
    z = [x, psi(x), phi_v(x), 1], prior mean M_c, Lambda = diag(lam_x, lam_f (psi), lam_f (phi), lam_x);
    W_c = (A_c + Lambda)^-1 (Lambda M_c + B_c). Columns: observation change (4), verified progress, verified "new
    outcome" label, verified discounted return G (no bootstrap).
  * REX-C contexts (the CAM mode): CUSUM on the local-vs-cumulative log-likelihood ratio (window w = 4, kappa 0.5,
    h = 5) spawns a context (window rows exactly retracted from the old one); re-activation when another context's
    prequential log-likelihood beats the current one by kappa on 2 consecutive events; K <= 8.
  * archive (raw rows) with a validation slice (arrival index = 0 mod 5); commit gate every 50 events: candidate
    encoder -> statistics rebuilt from the archive -> exact ridge leave-one-out loss on the validation slice; accept iff
    the mean does not increase and no arrival-time bin (8 equal-count bins) gets worse by more than 10 %; 10
    consecutive rejections reset E_w to E_v with fresh Adam moments.
Decision authority is CAM's, unchanged: LCL tilt of the context proxy prior by U = G_hat + new_hat with alpha from the
ordinary betting test (RestartBetting), probe 0.1, experiment 0.15 (camlive_c8db8c48a.predict.lcl, verbatim).
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import nn

from camlive_c8db8c48a.predict.lcl import LCLConfig, LCLState, Step, experiment_dist, tilt
from camrehab.agents import BaseAgent

D_X = 25
K_COLS = ("d0", "d1", "d2", "d3", "progress", "new", "G")


@dataclass
class RexConfig:
    H: int = 64
    R: int = 64
    lam_x: float = 1e-6
    lam_f: float = 1.0
    lr: float = 1e-3
    steps_per_event: int = 1
    commit_every: int = 50
    max_reject: int = 10
    archive_max: int = 20000
    val_mod: int = 5
    n_bins: int = 8
    bin_tol: float = 1.10
    contexts: bool = True          # REX-C (the CAM mode)
    K_max: int = 8
    cusum_w: int = 4
    cusum_kappa: float = 0.5
    cusum_h: float = 5.0
    cusum_min_rows: int = 30       # research-scale guard: no spawn before the current context holds this many rows
    detect_cols: tuple = (0, 1, 2, 3)   # context statistics on the observation-change (mechanism) columns

    def to_dict(self) -> dict:
        return asdict(self)


class Encoder(nn.Module):
    def __init__(self, d: int, H: int):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, H), nn.Linear(H, H)

    def forward(self, x):
        return torch.relu(self.l2(torch.relu(self.l1(x))))


def x_vector(obs, goal, act, hist, t: int) -> np.ndarray:
    v = np.zeros(D_X, np.float32)
    v[0:4], v[4:10], v[10:12] = obs, goal, act
    for k, (a, d) in enumerate(hist[-2:][::-1]):          # most recent transition first
        v[12 + 6 * k:14 + 6 * k], v[14 + 6 * k:18 + 6 * k] = a, d
    v[24] = t / 6.0
    return v


class Context:
    def __init__(self, D: int, k: int, M: Optional[np.ndarray] = None):
        self.A = np.zeros((D, D))
        self.B = np.zeros((D, k))
        self.M = np.zeros((D, k)) if M is None else M.copy()
        self.n = 0
        self.s2 = np.ones(k)                       # residual variance per column (prequential, running)
        self.S = 0.0                               # CUSUM statistic
        self.rows: List[int] = []                  # archive row ids committed to this context (arrival order)
        self.used = 0
        self._W: Optional[np.ndarray] = None
        self._Ainv: Optional[np.ndarray] = None


class RexAgent(BaseAgent):
    condition = "rex"
    parametric = True

    def __init__(self, condition: str = "rex", seed: int = 0, rex_cfg: Optional[dict] = None,
                 lcl_cfg: Optional[dict] = None, **kw):
        super().__init__(seed=seed, **kw)
        self.condition = condition
        c = RexConfig(**(rex_cfg or {}))
        if condition == "rex_c0":
            c.contexts = False
        self.c = c
        self.D = D_X + c.R + c.H + 1
        self.k = len(K_COLS)
        g = torch.Generator().manual_seed(77_000 + seed)
        self.psi_W = (torch.randn(D_X, c.R, generator=g) * (1.0 / math.sqrt(D_X))).double().numpy()
        self.psi_b = (torch.randn(c.R, generator=g) * 0.3).double().numpy()
        self.psi_hash = hashlib.sha256(self.psi_W.tobytes() + self.psi_b.tobytes()).hexdigest()[:16]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(78_000 + seed)
            self.E_w = Encoder(D_X, c.H)
            self.heads = nn.ModuleList([nn.Linear(c.H, self.k)])
        self.E_v = copy.deepcopy(self.E_w)
        for p in self.E_v.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(list(self.E_w.parameters()) + list(self.heads.parameters()), lr=c.lr)
        self.lam = np.concatenate([np.full(D_X, c.lam_x), np.full(c.R + c.H, c.lam_f), [c.lam_x]])
        self.ctxs: List[Context] = [Context(self.D, self.k)]
        self.cur = 0
        self.reactivate_run = 0
        self.archive_x: List[np.ndarray] = []
        self.archive_t: List[np.ndarray] = []
        self.archive_tag: List[int] = []
        self.n_events = 0
        self.version = 0
        self.manifest: List[dict] = [{"v": 0, "sha": self._enc_sha(self.E_v), "event": 0}]
        self.rejects = 0
        self.gate_log: List[dict] = []
        self.ctx_log: List[dict] = []
        self.rng_train = np.random.default_rng(79_000 + seed)
        lc = {"steps_per_decision": 3, "probe_rate": 0.1, "explore_rate": 0.15}
        lc.update(lcl_cfg or {})
        self.lcl_c = LCLConfig(**lc)
        self.lcl_state = LCLState(self.lcl_c, seed=seed)
        self.ep_hist: List[tuple] = []
        self.ep_track: Dict[str, dict] = {}
        self.eval_policy = "ordinary"
        self.eval_trace: List[dict] = []
        self.archive_deleted = False

    # ------------------------------------------------------------------------------------------------ features
    @staticmethod
    def _enc_sha(m: nn.Module) -> str:
        h = hashlib.sha256()
        for n, p in sorted(m.state_dict().items()):
            h.update(n.encode() + p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    def z(self, X: np.ndarray, enc: Optional[nn.Module] = None) -> np.ndarray:
        X = np.asarray(X, np.float64).reshape(-1, D_X)
        psi = np.maximum(X @ self.psi_W + self.psi_b, 0.0)
        with torch.no_grad():
            phi = (enc or self.E_v)(torch.from_numpy(X.astype(np.float32))).double().numpy()
        return np.concatenate([X, psi, phi, np.ones((len(X), 1))], 1)

    def _solve(self, cx: Context):
        if cx._W is None:
            A = cx.A + np.diag(self.lam)
            L = np.linalg.cholesky(A)
            Li = np.linalg.inv(L)
            cx._Ainv = Li.T @ Li
            cx._W = cx._Ainv @ (self.lam[:, None] * cx.M + cx.B)
        return cx._W, cx._Ainv

    def _pred(self, cx: Context, Z: np.ndarray) -> np.ndarray:
        W, _ = self._solve(cx)
        return Z @ W

    def _loglik(self, cx: Context, Z: np.ndarray, T: np.ndarray, s2: Optional[np.ndarray] = None) -> np.ndarray:
        """Prequential Gaussian log-likelihood of rows under the context's readout mean and residual variance
        (the CUSUM / re-activation statistic of SYN-SIMPLE §1.3: 'under Gaussian residuals with the context's
        sigma^2'; no leverage term, so local and cumulative predictors are compared on their means)."""
        W, _ = self._solve(cx)
        cols = list(self.c.detect_cols)
        mu = (Z @ W)[:, cols]
        var = (cx.s2 if s2 is None else s2)[None, cols]
        return (-0.5 * ((T[:, cols] - mu) ** 2 / var + np.log(2 * math.pi * var))).sum(-1)

    # ------------------------------------------------------------------------------------------------ policy
    def _scores(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        Z = self.z(X)
        if (not self.learning) and self.eval_policy == "param_init":
            P = np.zeros((len(Z), self.k))                  # readouts at their initial state (W = 0)
            sd = np.ones(len(Z))
        else:
            cx = self.ctxs[self.cur]
            P = self._pred(cx, Z)
            _, Ai = self._solve(cx)
            sd = np.sqrt(np.maximum(cx.s2[6] * np.einsum("bd,de,be->b", Z, Ai, Z), 1e-12))
        g = np.clip(P[:, 6], 0.0, 1.0)
        nw = np.clip(P[:, 5], 0.0, 1.0)
        return {"U": g + nw, "G": g, "new": nw, "sd": sd}

    def policy(self, view) -> Dict[str, Any]:
        cands = np.asarray(view.cands, np.float32)
        N = len(cands)
        X = np.stack([x_vector(self.ep.obs, self.ep.goal, a, self.ep_hist, self.ep.t) for a in cands])
        s = self._scores(X)
        feas = torch.ones(N, dtype=torch.bool)
        U = torch.tensor(s["U"], dtype=torch.float64)
        p_base = self.p_ctx(self.ep.obs, cands, self.ep.goal)
        sigma, alpha = self.lcl_state.sigma(), self.lcl_state.alpha()
        a_full = self.lcl_c.alpha_max if self.lcl_c.alpha_fixed < 0 else self.lcl_c.alpha_fixed
        pi_ord = tilt(p_base, U, alpha, sigma, feas)
        pi_l = tilt(p_base, U, a_full, sigma, feas)
        r = (self.rng if self.learning else self.eval_rng)
        Us = torch.tensor(np.clip(s["G"] + s["sd"] * r.standard_normal(N), 0, 1) + s["new"], dtype=torch.float64)
        pv = torch.tensor(np.clip(s["new"], 1e-4, 1 - 1e-4), dtype=torch.float64)
        pi_x = experiment_dist(p_base, Us, torch.log(pv / (1 - pv)), torch.tensor(s["sd"], dtype=torch.float64),
                               self.lcl_c, sigma, feas)
        e_r, r_r = self.lcl_c.explore_rate, self.lcl_c.probe_rate
        mu = e_r * pi_x + r_r * pi_l + (1 - e_r - r_r) * pi_ord
        return {"pi": pi_ord, "mu": mu, "pi_l": pi_l, "pi_x": pi_x, "p_base": p_base, "alpha": alpha, "U": U,
                "pv": pv, "X": X}

    def _after_decide(self, view, cands, a, mu, pol) -> None:
        key = f"{self.ep.id}:{self.ep.t}"
        self.pending[key] = {"obs": self.ep.obs.copy(), "act": cands[a].copy(), "goal": self.ep.goal.copy()}
        self.decisions.append({"alpha": float(pol["alpha"]), "U_max": float(pol["U"].max()), "learning": self.learning})
        if not self.learning:
            self.eval_trace.append({"ep": self.ep.id, "t": self.ep.t, "a": int(a), "U": pol["U"].tolist(),
                                    "policy": self.eval_policy})
            return
        self.lcl_state.pending[key] = {"a": a, "mu": mu.tolist(), "p_base": pol["p_base"].tolist(),
                                       "pi_l": pol["pi_l"].tolist(), "pi_x": pol["pi_x"].tolist(),
                                       "p_ver": float(pol["pv"][a]), "mode": "lcl"}
        tr = self.ep_track.setdefault(self.ep.id, {"rows": [], "out": {}, "ended": False})
        tr["rows"].append({"key": key, "x": pol["X"][a].copy(), "obs": self.ep.obs.copy(), "next": None})

    def begin_episode(self, info: dict) -> None:
        super().begin_episode(info)
        self.ep_hist = []

    def set_mode(self, m: dict) -> None:
        super().set_mode(m)
        self.eval_policy = m.get("policy", "ordinary")

    def result(self, payload: dict) -> None:
        prev = self.ep.obs.copy()
        super().result(payload)
        act = self.ep.items[-2][4:6] if len(self.ep.items) >= 2 else np.zeros(2, np.float32)
        self.ep_hist.append((np.asarray(act, np.float32), (self.ep.obs - prev).astype(np.float32)))
        if self.learning:
            tr = self.ep_track.get(self.ep.id)
            if tr and tr["rows"] and tr["rows"][-1]["next"] is None:
                tr["rows"][-1]["next"] = self.ep.obs.copy()

    def _on_verified(self, key, e, info) -> None:
        self.lcl_state.mature(key, Step(exp_id=key, r_obj=float(e["r_obj"]), achieved=[], new=bool(e["new"] > 0),
                                        has_verifiable=True))
        tr = self.ep_track.get(e["episode_id"])
        if tr is not None:
            tr["out"][key] = e
            self._maybe_complete(e["episode_id"])

    def end_episode(self, info: dict) -> None:
        if self.learning and self.ep is not None and self.ep.id in self.ep_track:
            self.ep_track[self.ep.id]["ended"] = True
            self._maybe_complete(self.ep.id)

    def _maybe_complete(self, ep_id: str) -> None:
        tr = self.ep_track.get(ep_id)
        if tr is None or not tr["ended"] or any(r["key"] not in tr["out"] or r["next"] is None for r in tr["rows"]):
            return
        del self.ep_track[ep_id]
        g = self.lcl_c.gamma if hasattr(self.lcl_c, "gamma") else 0.9
        r_obj = [float(tr["out"][r["key"]]["r_obj"]) for r in tr["rows"]]
        for t, r in enumerate(tr["rows"]):
            o = tr["out"][r["key"]]
            G = sum(g ** (k - t) * r_obj[k] for k in range(t, len(r_obj)))
            T = np.concatenate([r["next"] - r["obs"], [o["progress"], float(o["new"] > 0), G]]).astype(np.float64)
            self.observe_row(r["x"].astype(np.float64), T)

    # ------------------------------------------------------------------------------------------------ learning
    def observe_row(self, x: np.ndarray, T: np.ndarray) -> None:
        c = self.c
        Z = self.z(x)
        T = T[None]
        cx = self.ctxs[self.cur]
        # (2) REX-C context step (prequential, before the update)
        if c.contexts:
            ll = np.array([float(self._loglik(k_, Z, T, cx.s2)[0]) if k_.n > 0 else -np.inf for k_ in self.ctxs])
            w = cx.rows[-c.cusum_w:]
            if len(w) >= 2:
                Zw = self.z(np.stack([self.archive_x[i] for i in w]))
                Tw = np.stack([self.archive_t[i] for i in w])
                A_loc = Zw.T @ Zw + np.diag(self.lam)
                W_cur, _ = self._solve(cx)
                W_loc = np.linalg.solve(A_loc, self.lam[:, None] * W_cur + Zw.T @ Tw)
                cols = list(c.detect_cols)
                mu_l = (Z @ W_loc)[:, cols]
                var = cx.s2[None, cols]
                ll_loc = float((-0.5 * ((T[:, cols] - mu_l) ** 2 / var + np.log(2 * math.pi * var))).sum())
                llr = ll_loc - ll[self.cur]
                cx.S = max(0.0, cx.S + llr - c.cusum_kappa)
            best = int(np.argmax(ll)) if np.isfinite(ll).any() else self.cur
            if best != self.cur and ll[best] > ll[self.cur] + c.cusum_kappa:
                self.reactivate_run += 1
            else:
                self.reactivate_run = 0
            if self.reactivate_run >= 2:
                self.ctx_log.append({"event": self.n_events, "op": "reactivate", "from": self.cur, "to": best})
                self.cur, self.reactivate_run = best, 0
                self.ctxs[best].S = 0.0
                cx = self.ctxs[self.cur]
            elif cx.S > c.cusum_h and len(w) >= 2 and cx.n >= c.cusum_min_rows:
                if len(self.ctxs) < c.K_max:
                    W_cur, _ = self._solve(cx)
                    new = Context(self.D, self.k, M=W_cur)
                    Zw = self.z(np.stack([self.archive_x[i] for i in w]))
                    Tw = np.stack([self.archive_t[i] for i in w])
                    cx.A -= Zw.T @ Zw                      # exact retraction of the window rows
                    cx.B -= Zw.T @ Tw
                    cx.n -= len(w)
                    cx.rows = cx.rows[:-len(w)]
                    cx._W = None
                    new.A += Zw.T @ Zw
                    new.B += Zw.T @ Tw
                    new.n += len(w)
                    new.rows = list(w)
                    new.s2 = cx.s2.copy()
                    for i in w:
                        self.archive_tag[i] = len(self.ctxs)
                    self.ctxs.append(new)
                    self.heads.append(copy.deepcopy(self.heads[self.cur]))
                    self.opt.add_param_group({"params": list(self.heads[-1].parameters())})
                    self.ctx_log.append({"event": self.n_events, "op": "spawn", "from": self.cur, "to": len(self.ctxs) - 1})
                    self.cur = len(self.ctxs) - 1
                    cx.S = 0.0
                    cx = self.ctxs[self.cur]
                else:
                    self.ctx_log.append({"event": self.n_events, "op": "spawn_refused_K_max"})
                    cx.S = 0.0
        # residual variance (prequential) and exact readout update
        if cx.n > 0:
            res = (T - self._pred(cx, Z))[0]
            cx.s2 = 0.98 * cx.s2 + 0.02 * res ** 2 if cx.n > 8 else (cx.s2 * cx.n + res ** 2) / (cx.n + 1)
        cx.A += Z.T @ Z
        cx.B += Z.T @ T
        cx.n += 1
        cx._W = None
        cx.used = self.n_events
        # archive insertion
        idx = len(self.archive_x)
        if idx < c.archive_max:
            self.archive_x.append(np.asarray(x, np.float64).copy())
            self.archive_t.append(T[0].copy())
            self.archive_tag.append(self.cur)
            cx.rows.append(idx)
        self.n_events += 1
        # encoder learning (working copy only; validation slice excluded)
        self._train_step([idx] if idx % c.val_mod != 0 and idx < c.archive_max else [])
        if self.n_events % c.commit_every == 0:
            self._commit()

    def _train_step(self, fresh: List[int]) -> None:
        c = self.c
        pool = [i for i in range(len(self.archive_x)) if i % c.val_mod != 0]
        for _ in range(c.steps_per_event):
            k = max(1, len(fresh))
            rep = [pool[j] for j in self.rng_train.integers(0, len(pool), k)] if pool else []
            ids = list(fresh) + rep
            if not ids:
                return
            X = torch.tensor(np.stack([self.archive_x[i] for i in ids]), dtype=torch.float32)
            T = torch.tensor(np.stack([self.archive_t[i] for i in ids]), dtype=torch.float32)
            h = self.E_w(X)
            out = torch.stack([self.heads[self.archive_tag[i]](h[j]) for j, i in enumerate(ids)])
            loss = ((out - T) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

    def _rebuild(self, enc: nn.Module) -> List[Context]:
        out = []
        for cx in self.ctxs:
            n = Context(self.D, self.k, M=cx.M)
            n.s2, n.S, n.used = cx.s2.copy(), cx.S, cx.used
            n.rows = list(cx.rows)
            if n.rows:
                Zr = self.z(np.stack([self.archive_x[i] for i in n.rows]), enc)
                Tr = np.stack([self.archive_t[i] for i in n.rows])
                n.A, n.B, n.n = Zr.T @ Zr, Zr.T @ Tr, len(n.rows)
            out.append(n)
        return out

    def _loo(self, ctxs: List[Context], enc: nn.Module, V: List[int], scale: np.ndarray) -> np.ndarray:
        out = np.zeros(len(V))
        for j, i in enumerate(V):
            cx = ctxs[self.archive_tag[i]]
            W, Ai = self._solve(cx)
            zi = self.z(self.archive_x[i][None], enc)[0]
            hi = float(zi @ Ai @ zi)
            e = (self.archive_t[i] - zi @ W) / max(1.0 - hi, 1e-6)
            out[j] = float(((e ** 2) / scale).mean())
        return out

    def _commit(self) -> None:
        c = self.c
        V = [i for i in range(len(self.archive_x)) if i % c.val_mod == 0]
        if len(V) < 2 * c.n_bins:
            return
        scale = np.maximum(np.var(np.stack([self.archive_t[i] for i in V]), 0), 1e-6)
        old = self._loo(self.ctxs, self.E_v, V, scale)
        cand_ctxs = self._rebuild(self.E_w)
        new = self._loo(cand_ctxs, self.E_w, V, scale)
        bins = np.array_split(np.arange(len(V)), c.n_bins)
        bin_ok = all(new[b].mean() <= c.bin_tol * old[b].mean() for b in bins if len(b))
        ok = bool(new.mean() <= old.mean() and bin_ok)
        self.gate_log.append({"event": self.n_events, "old": float(old.mean()), "new": float(new.mean()),
                              "bins_ok": bin_ok, "accepted": ok})
        if ok:
            self.E_v = copy.deepcopy(self.E_w)
            for p in self.E_v.parameters():
                p.requires_grad_(False)
            self.ctxs = cand_ctxs
            self.version += 1
            self.rejects = 0
            self.manifest.append({"v": self.version, "sha": self._enc_sha(self.E_v), "event": self.n_events,
                                  "loo_old": float(old.mean()), "loo_new": float(new.mean())})
        else:
            self.rejects += 1
            if self.rejects >= c.max_reject:
                self.E_w.load_state_dict(self.E_v.state_dict())
                for p in self.E_w.parameters():
                    p.requires_grad_(True)
                self.opt = torch.optim.Adam(list(self.E_w.parameters()) + list(self.heads.parameters()), lr=c.lr)
                self.rejects = 0
                self.gate_log[-1]["reset_working_copy"] = True

    # ------------------------------------------------------------------------------------------------ measurement
    def delete_archive(self, _=None) -> dict:
        """(v): delete the raw archive (and validation slice) after training; inference does not read it."""
        n = len(self.archive_x)
        self.archive_x, self.archive_t, self.archive_tag = [], [], []
        for cx in self.ctxs:
            cx.rows = []
        self.archive_deleted = True
        return {"deleted_rows": n}

    def trace(self, payload=None) -> List[dict]:
        out = list(self.eval_trace)
        if payload and payload.get("reset"):
            self.eval_trace = []
        return out

    def diagnostics(self, _=None) -> dict:
        a = np.array([d["alpha"] for d in self.decisions if d.get("learning")]) if self.decisions else np.zeros(0)
        return {"condition": self.condition, "version": self.version, "contexts": len(self.ctxs), "current": self.cur,
                "events": self.n_events, "ctx_log": self.ctx_log[-50:], "gate": self.gate_log[-50:],
                "gate_accepts": int(sum(g["accepted"] for g in self.gate_log)), "gate_n": len(self.gate_log),
                "lcl": self.lcl_state.summary(),
                "authority": {"n": int(len(a)), "alpha_mean": float(a.mean()) if len(a) else None,
                              "alpha_pos_frac": float((a > 0).mean()) if len(a) else None,
                              "alpha_last100_pos_frac": float((a[-100:] > 0).mean()) if len(a) else None},
                "manifest": self.manifest[-20:], "psi_hash": self.psi_hash}

    def resources(self, _=None) -> dict:
        enc = sum(p.numel() for p in self.E_w.parameters())
        heads = sum(p.numel() for p in self.heads.parameters())
        D = self.D
        ro = len(self.ctxs) * (D * (D + 1) // 2 + 2 * D * self.k + D * self.k + self.k + 2) * 8
        arch = len(self.archive_x) * (D_X * 4 + self.k * 4 + 2 + 8 + 8)
        opt = sum(v.numel() * v.element_size() for st in self.opt.state.values() for v in st.values()
                  if isinstance(v, torch.Tensor))
        mem = 4 * (len(self.ctx.keys) * 13 + len(self.retr.keys) * 13)
        return {"trainable_params": int(enc + heads), "params_deployed_snapshot": int(enc),
                "readout_scalars": int(len(self.ctxs) * (D * (D + 1) // 2 + 2 * D * self.k)),
                "bytes_params": int(4 * (2 * enc + heads)), "bytes_optimizer": int(opt), "bytes_readouts": int(ro),
                "bytes_archive": int(arch), "bytes_psi": 0, "psi_regenerated_from_seed": True,
                "bytes_context_retrieval_memory": int(mem), "contexts": len(self.ctxs)}

    # ------------------------------------------------------------------------------------------------ persistence
    def state(self) -> dict:
        return {"E_w": self.E_w.state_dict(), "E_v": self.E_v.state_dict(), "heads": self.heads.state_dict(),
                "n_heads": len(self.heads), "opt": self.opt.state_dict(),
                "ctxs": [{k: getattr(cx, k) for k in ("A", "B", "M", "n", "s2", "S", "rows", "used")} for cx in self.ctxs],
                "cur": self.cur, "reactivate_run": self.reactivate_run, "archive_x": self.archive_x,
                "archive_t": self.archive_t, "archive_tag": self.archive_tag, "n_events": self.n_events,
                "version": self.version, "manifest": self.manifest, "rejects": self.rejects,
                "rng_train": self.rng_train.bit_generator.state, "rng": self.rng.bit_generator.state,
                "lcl_state": self.lcl_state.state_dict(),
                "ctx_mem": (self.ctx.keys, self.ctx.vals), "retr_mem": (self.retr.keys, self.retr.vals),
                "psi_hash": self.psi_hash, "cfg": self.c.to_dict()}

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        torch.save(self.state(), tmp)
        os.replace(tmp, path)

    def load(self, path: str) -> dict:
        sd = torch.load(path, weights_only=False)
        if sd["psi_hash"] != self.psi_hash:
            raise RuntimeError("psi features do not match the saved state (seed / code changed)")
        self.E_w.load_state_dict(sd["E_w"])
        self.E_v.load_state_dict(sd["E_v"])
        while len(self.heads) < sd["n_heads"]:
            self.heads.append(nn.Linear(self.c.H, self.k))
        self.heads.load_state_dict(sd["heads"])
        self.opt = torch.optim.Adam(list(self.E_w.parameters()) + list(self.heads[0].parameters()), lr=self.c.lr)
        for h in list(self.heads)[1:]:
            self.opt.add_param_group({"params": list(h.parameters())})
        self.opt.load_state_dict(sd["opt"])
        self.ctxs = []
        for d in sd["ctxs"]:
            cx = Context(self.D, self.k, M=d["M"])
            for k in ("A", "B", "n", "s2", "S", "rows", "used"):
                setattr(cx, k, d[k])
            self.ctxs.append(cx)
        self.cur, self.reactivate_run = sd["cur"], sd["reactivate_run"]
        self.archive_x, self.archive_t, self.archive_tag = sd["archive_x"], sd["archive_t"], sd["archive_tag"]
        self.n_events, self.version, self.manifest, self.rejects = sd["n_events"], sd["version"], sd["manifest"], sd["rejects"]
        self.rng_train.bit_generator.state = sd["rng_train"]
        self.rng.bit_generator.state = sd["rng"]
        self.lcl_state.load_state_dict(sd["lcl_state"])
        self.ctx.keys, self.ctx.vals = sd["ctx_mem"]
        self.retr.keys, self.retr.vals = sd["retr_mem"]
        return {"loaded": path, "version": self.version, "contexts": len(self.ctxs)}
