"""`mech` / `mech_gated`: SYN-MECH §7 Stage C2 agent conditions, run only on tasks that passed CAM-REHAB-C0.

VMWM itself is not implemented in the lab (SYN-MECH §6 is a plan for a later team). As its §6 says to reuse RES-E's
modules, the world model here is RES-E's MechLearner (src/clr/mech, read-only import): label-free mechanism versions
per observed variable with parent search, change detection, re-activation of stored versions (recurrence), exact NIG
statistics, and per-query routing by the transition embedded in the query (in-episode action-outcome history).
Not included from VMWM: the widened null with drift tracker, templates shared across variables, sleep phase,
self-calibration of tau, CEM; the scorer is a budget-fixed particle rollout over the 6 proposals (see below).

Inputs: x = [obs_t (4), a_t (2), obs_{t-1} (4), a_{t-1} (2)]; candidate parents = obs_t, a_t and the lagged action
a_{t-1} (VMWM §1.11: lagged actions are screenable parents); the previous transition is routing evidence (layout
"hist"). Target y = obs_{t+1} - obs_t. Learning = MechLearner.observe on each public transition (learning mode only).

Scorer U(a) for each proposal: P = 4 particles (predictive mean + Gaussian noise with the active version's noise
scale) of s1 = s + f(s, a); value h(s1) = 1 if the typed goal is met, else max(h_soft(s1), gamma * max over 6 sampled
next actions of h_soft(s2)) with h_soft(s) = 0.5 exp(-max(0, dir (tau - s_j)) / 0.3); U = mean - 0.5 std over particles
(risk adjustment, VMWM §1.10). The goal is read from the public typed goal vector.

Authority (coordinator / ADV-CAM O3):
    mech        diagnostic: LCL tilt of a uniform prior by U at FIXED authority alpha = 4 (CAM's alpha_fixed evaluation
                switch, as REHAB-A's `parametric`), designated experiments 0.15
    mech_gated  CAM's selection unchanged: tilt of the context-proxy prior with alpha from the ordinary betting test,
                probe 0.1 and experiment 0.15 channels with exact logged propensities; VMWM's identification bonus
                (particle disagreement) enters ONLY the experiment channel's distribution, never U or alpha
Evaluation policy param_init = the world model at its initial state (not ready: zero predicted change).
Every write path (MechLearner, betting state, memories, RNGs) is registered with REHAB-B's operator; learning events
are audited transactions, evaluation is a guarded block with an empty write set.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from camlive_c8db8c48a.predict.lcl import LCLConfig, LCLState, Step, experiment_dist, tilt
from camrehab.agents import BaseAgent
from rehab_b.operator import BypassError, LearningOperator, StateRegistry

LAYOUT = {"inputs": [0, 1, 2, 3, 4, 5, 10, 11],
          "hist": {"o": [0, 1, 2, 3], "a": [4, 5], "lags": [{"o": [6, 7, 8, 9], "a": [10, 11]}]}}


class MechAgent(BaseAgent):
    parametric = True

    def __init__(self, condition: str = "mech_gated", seed: int = 0, governed: bool = True, n_particles: int = 4,
                 lcl_cfg: Optional[dict] = None, **kw):
        super().__init__(seed=seed, **kw)
        from clr.mech.learner import MechLearner
        self.condition = condition
        self.ml = MechLearner(12, 4, layout=LAYOUT, seed=seed)
        self.ml_init = copy.deepcopy(self.ml)
        self.P = int(n_particles)
        self.prng = np.random.default_rng(81_000 + seed)
        lc = {"steps_per_decision": 0, "probe_rate": 0.1, "explore_rate": 0.15}
        if condition == "mech":
            lc.update(alpha_fixed=4.0, probe_rate=0.0)
        lc.update(lcl_cfg or {})
        self.lcl_c = LCLConfig(**lc)
        self.lcl_state = LCLState(self.lcl_c, seed=seed)
        self.prev: Optional[tuple] = None             # (obs_{t-1}, a_{t-1}) of the current episode
        self.last_x: Optional[np.ndarray] = None
        self.eval_policy = "ordinary"
        self.changed = {"n": 0, "changed": 0}
        self.op = None
        if governed:
            self._govern()

    # ------------------------------------------------------------------------------------------------ operator
    def _govern(self) -> None:
        R = StateRegistry()
        R.add_aux("mech_learner", lambda: copy.deepcopy(self.ml), lambda v: setattr(self, "ml", copy.deepcopy(v)),
                  digest=lambda: self.ml.state_dict())
        R.add_aux("lcl_state", lambda: self.lcl_state.state_dict(), lambda v: self.lcl_state.load_state_dict(v))
        R.add_aux("memories", lambda: {"ctx": (list(self.ctx.keys), list(self.ctx.vals)),
                                       "retr": (list(self.retr.keys), list(self.retr.vals))}, self._set_mem)
        R.add_rng("agent_rng", self.rng)
        R.add_rng("planner_rng", self.prng)
        R.add_rng("lcl_rng", self.lcl_state.rng)
        R.add_rng("python_global", "python")          # REHAB-VERIFY B1: process-global RNGs are sealed state too
        R.add_rng("numpy_global", "numpy")
        R.add_rng("torch_global", "torch")
        self.op = LearningOperator(R, None)
        for ev in ("begin_run", "begin_episode", "decide", "result", "verified", "end_episode", "end_run", "set_mode"):
            self.op.declare(f"agent.{ev}", ("*",), description=f"MechAgent.{ev}")
            setattr(self, ev, self._wrap(ev, getattr(self, ev)))

    def _set_mem(self, v):
        self.ctx.keys, self.ctx.vals = list(v["ctx"][0]), list(v["ctx"][1])
        self.retr.keys, self.retr.vals = list(v["retr"][0]), list(v["retr"][1])

    def _wrap(self, ev, fn):
        def wrapper(*a, **kw):
            if ev == "set_mode":
                entering_eval = not bool((a[0] if a else {}).get("learning", True))
                if self.learning and entering_eval:
                    self.op.verify_sealed("before evaluation")
                elif (not self.learning) and not entering_eval:
                    self.op.verify_sealed("after evaluation (empty write set)")
                return self.op.apply(f"agent.{ev}", fn, *a, **kw).result
            if not self.learning:
                return fn(*a, **kw)
            return self.op.apply(f"agent.{ev}", fn, *a, **kw).result
        return wrapper

    # ------------------------------------------------------------------------------------------------ scorer
    def _x(self, obs, a, prev) -> np.ndarray:
        x = np.zeros(12)
        x[0:4], x[4:6] = obs, a
        if prev is not None:
            x[6:10], x[10:12] = prev
        return x

    def _scores(self, cands: np.ndarray, rng) -> Dict[str, np.ndarray]:
        ml = self.ml_init if ((not self.learning) and self.eval_policy == "param_init") else self.ml
        g = self.ep.goal
        j, tau, dr = int(np.argmax(g[:4])), float(g[4]), float(g[5])
        gam = 0.9

        def h_soft(s):
            return 0.5 * np.exp(-np.maximum(0.0, dr * (tau - s[..., j])) / 0.3)

        N, P = len(cands), self.P
        X1 = np.stack([self._x(self.ep.obs, a, self.prev) for a in cands])
        m1 = ml.predict(X1)                                               # [N, 4]
        sd = np.array([math.sqrt(max(v, 1e-6)) for v in self._noise(ml)])
        S1 = self.ep.obs[None, None, :] + m1[:, None, :] + sd * rng.standard_normal((N, P, 4))
        succ1 = dr * (S1[..., j] - tau) >= 0
        A2 = rng.uniform(-1, 1, (6, 2))
        X2 = np.stack([self._x(S1[i, p], a2, (self.ep.obs, cands[i])) for i in range(N) for p in range(P) for a2 in A2])
        S2 = X2[:, :4] + ml.predict(X2)
        v2 = np.where(dr * (S2[:, j] - tau) >= 0, 1.0, h_soft(S2)).reshape(N, P, 6).max(-1)
        V = np.where(succ1, 1.0, np.maximum(h_soft(S1), gam * v2))
        return {"U": V.mean(1) - 0.5 * V.std(1), "disagree": V.std(1)}

    @staticmethod
    def _noise(ml) -> List[float]:
        out = []
        for j, st in enumerate(ml.out):
            lib = ml.libs[st.lib]
            v = lib.versions.get(st.active) if st.active is not None else None
            out.append(float(v.stats.noise_var()) if (v is not None and v.stats.n > 0) else 0.0)
        return out

    def policy(self, view) -> Dict[str, Any]:
        cands = np.asarray(view.cands, np.float32)
        N = len(cands)
        r = self.rng if self.learning else self.eval_rng
        s = self._scores(cands, self.prng if self.learning else np.random.default_rng(int(r.integers(2 ** 31))))
        feas = torch.ones(N, dtype=torch.bool)
        U = torch.tensor(np.clip(s["U"], 0, 1), dtype=torch.float64)
        uni = torch.ones(N, dtype=torch.float64) / N
        p_base = uni if self.condition == "mech" else self.p_ctx(self.ep.obs, cands, self.ep.goal)
        sigma, alpha = self.lcl_state.sigma(), self.lcl_state.alpha()
        a_full = self.lcl_c.alpha_max if self.lcl_c.alpha_fixed < 0 else self.lcl_c.alpha_fixed
        pi_ord = tilt(p_base, U, alpha, sigma, feas)
        pi_l = tilt(p_base, U, a_full, sigma, feas)
        bonus = torch.tensor(s["disagree"], dtype=torch.float64)            # identification bonus: experiments only
        pv = U.clamp(1e-4, 1 - 1e-4)
        pi_x = experiment_dist(p_base, U + bonus, torch.log(pv / (1 - pv)), bonus, self.lcl_c, sigma, feas)
        e_r, r_r = self.lcl_c.explore_rate, self.lcl_c.probe_rate
        mu = e_r * pi_x + r_r * pi_l + (1 - e_r - r_r) * pi_ord
        return {"pi": pi_ord, "mu": mu, "pi_l": pi_l, "pi_x": pi_x, "p_base": p_base, "alpha": alpha, "U": U, "pv": pv}

    def decide(self, payload: dict) -> dict:
        cands = np.asarray(payload["cands"], np.float32)
        view = self.ep.view(cands)
        pol = self.policy(view)
        N = len(cands)
        if self.explore and self.learning:
            mu = pol["mu"]
        elif self.eval_policy == "learned":
            mu = pol["pi_l"]
        else:
            mu = pol["pi"]
        mu = mu / mu.sum()
        u = float((self.rng if self.learning else self.eval_rng).random())
        a = int(min(N - 1, np.searchsorted(np.cumsum(mu.numpy()), u)))
        a_base = int(min(N - 1, np.searchsorted(np.cumsum((pol["p_base"] / pol["p_base"].sum()).numpy()), u)))
        if self.learning:
            self.changed["n"] += 1
            self.changed["changed"] += int(a != a_base)
            key = f"{self.ep.id}:{self.ep.t}"
            self.pending[key] = {"obs": self.ep.obs.copy(), "act": cands[a].copy(), "goal": self.ep.goal.copy()}
            self.lcl_state.pending[key] = {"a": a, "mu": mu.tolist(), "p_base": pol["p_base"].tolist(),
                                           "pi_l": pol["pi_l"].tolist(), "pi_x": pol["pi_x"].tolist(),
                                           "p_ver": float(pol["pv"][a]), "mode": "lcl"}
        self.decisions.append({"alpha": float(pol["alpha"]), "learning": self.learning})
        self.last_x = self._x(self.ep.obs, cands[a], self.prev)
        self.ep.add(1, np.zeros(9, np.float32), payload["time"] + 1.0)
        self.ep.t += 1
        self._last_a = cands[a].copy()
        return {"index": a}

    def begin_episode(self, info: dict) -> None:
        super().begin_episode(info)
        self.prev = None

    def set_mode(self, m: dict) -> None:
        super().set_mode(m)
        self.eval_policy = m.get("policy", "ordinary")

    def result(self, payload: dict) -> None:
        o0 = self.ep.obs.copy()
        super().result(payload)
        if self.learning and self.last_x is not None:
            self.ml.observe(self.last_x[None], (self.ep.obs - o0)[None].astype(float))
        self.prev = (o0, self._last_a)

    def _on_verified(self, key, e, info) -> None:
        self.lcl_state.mature(key, Step(exp_id=key, r_obj=float(e["r_obj"]), achieved=[], new=bool(e["new"] > 0),
                                        has_verifiable=True))

    def end_run(self, info: dict) -> dict:
        return {}

    def diagnostics(self, _=None) -> dict:
        a = np.array([d["alpha"] for d in self.decisions if d.get("learning")]) if self.decisions else np.zeros(0)
        d = self.ml.diagnostics()
        return {"condition": self.condition, "mech": {k: d[k] for k in ("n_modules_confirmed", "n_modules_all",
                                                                       "n_lineages", "counts", "active")},
                "executed_changed_by_mech": dict(self.changed),
                "authority": {"n": int(len(a)), "alpha_mean": float(a.mean()) if len(a) else None,
                              "alpha_pos_frac": float((a > 0).mean()) if len(a) else None},
                "operator": dict(self.op.stats) if self.op is not None else None}

    def resources(self, _=None) -> dict:
        r = self.ml.resources()
        return {"trainable_params": 0, "mech_stats_scalars": r["n_params_active"], "bytes_mech_total": r["persistent_bytes"],
                "bytes_archive": r["archive_bytes"], "n_versions": r["n_versions"],
                "bytes_context_retrieval_memory": 4 * (len(self.ctx.keys) * 13 + len(self.retr.keys) * 13)}
