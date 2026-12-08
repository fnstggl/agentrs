"""Learner-process agents: the CAM research copy under its faithful schedule and the comparison conditions.

All agents see only public events (goal vector, noisy observations, proposals, verified outcomes of their own
decisions). Conditions: see cam_rehab/A/INTERFACE.md §3.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from camlive_c8db8c48a.predict.lcl import LCLConfig, LCLState, Step, experiment_dist, tilt

from .envs import N_ACT, N_OBS, RAW_DIMS
from .learner import CamLearner, ScheduleConfig
from .model import KIND_ACT, KIND_OBS, KIND_OUT, CamResearchModel, ModelConfig
from .store import ExperienceStore, Record, is_validation_episode, make_inputs

D_ITEM = RAW_DIMS["item"]


def item_vec(kind: int, obs=None, act=None, out=None) -> np.ndarray:
    v = np.zeros(D_ITEM, np.float32)
    if obs is not None:
        v[:N_OBS] = obs
    if act is not None:
        v[N_OBS:N_OBS + N_ACT] = act
    if out is not None:
        v[N_OBS + N_ACT:] = out
    return v


@dataclass
class View:
    """A decision view with the fields ``make_inputs`` reads."""
    items: np.ndarray
    kinds: np.ndarray
    times: np.ndarray
    cands: np.ndarray
    goal: np.ndarray
    chosen: int = 0


class Episode:
    def __init__(self, ep_id: str, family: str, goal, obs, t0: float, max_ctx: int):
        self.id, self.family, self.goal = ep_id, family, np.asarray(goal, np.float32)
        self.items: List[np.ndarray] = [item_vec(KIND_OBS, obs=obs)]
        self.kinds: List[int] = [KIND_OBS]
        self.times: List[float] = [t0]
        self.obs = np.asarray(obs, np.float32)
        self.t = 0
        self.max_ctx = max_ctx
        self.recs: List[Any] = []

    def add(self, kind: int, vec: np.ndarray, tm: float) -> None:
        self.items.append(vec)
        self.kinds.append(kind)
        self.times.append(max(tm, self.times[-1] + 1e-3))

    def view(self, cands) -> View:
        k = self.max_ctx
        return View(np.stack(self.items[-k:]), np.array(self.kinds[-k:], np.int64), np.array(self.times[-k:]),
                    np.asarray(cands, np.float32), self.goal)


def view_from_query(q: dict, max_ctx: int) -> View:
    ep = Episode("q", "q", q["goal"], q["obs0"], 0.0, max_ctx)
    t = 0.0
    for h in q["history"]:
        t += 60.0
        ep.add(KIND_ACT, item_vec(KIND_ACT, act=h["act"]), t + 1)
        ep.add(KIND_OBS, item_vec(KIND_OBS, obs=h["obs"]), t + 30)
        if h.get("verified") is not None:
            v = h["verified"]
            ep.add(KIND_OUT, item_vec(KIND_OUT, out=[v["progress"], v["success"], v["new"]]), t + 50)
    return ep.view(q["cands"])


# ================================================================================================ non-parametric
class KernelMemory:
    """(obs, action, goal) -> value target success + new. ``window`` > 0: only the newest ``window`` entries (the
    context-window proxy of in-context use of OWN RECORDS); 0: the whole episodic store (retrieval)."""

    def __init__(self, window: int = 0, k: int = 16, h: float = 0.6):
        self.window, self.k, self.h = window, k, h
        self.keys: List[np.ndarray] = []
        self.vals: List[float] = []

    def add(self, obs, act, goal, val: float) -> None:
        self.keys.append(np.concatenate([obs, act, goal]).astype(np.float32))
        self.vals.append(float(val))

    def estimate(self, obs, cands, goal) -> Optional[np.ndarray]:
        if not self.keys:
            return None
        K = np.stack(self.keys[-self.window:] if self.window else self.keys)
        V = np.array(self.vals[-self.window:] if self.window else self.vals)
        Q = np.stack([np.concatenate([obs, a, goal]) for a in cands])
        d2 = ((Q[:, None, :] - K[None]) ** 2).sum(-1)
        if not self.window and len(V) > self.k:
            idx = np.argpartition(d2, self.k, axis=1)[:, :self.k]
            d2 = np.take_along_axis(d2, idx, 1)
            V = V[idx]
        else:
            V = np.broadcast_to(V, d2.shape)
        w = np.exp(-d2 / (2 * self.h ** 2)) + 1e-12
        prior_w = 0.5                                     # shrink to the global mean without close evidence
        m = float(np.mean(self.vals))
        return (w * V).sum(1) / (w.sum(1) + prior_w) + prior_w * m / (w.sum(1) + prior_w)


# ================================================================================================ base agent
class BaseAgent:
    condition = "base"
    parametric = False

    def __init__(self, seed: int = 0, explore_rate: float = 0.15, ctx_window: int = 24, ctx_alpha: float = 2.0,
                 sigma0: float = 0.3, alpha_fixed: float = 4.0, max_ctx: int = 40, **_):
        self.seed = seed
        self.rng = np.random.default_rng(seed + 7)
        self.explore_rate, self.ctx_alpha, self.sigma0, self.alpha_fixed = explore_rate, ctx_alpha, sigma0, alpha_fixed
        self.max_ctx = max_ctx
        self.ctx = KernelMemory(window=ctx_window)
        self.retr = KernelMemory(window=0)
        self.learning, self.explore = True, True
        self.ep: Optional[Episode] = None
        self.pending: Dict[str, dict] = {}
        self.run_id, self.n_runs = "run0", 0
        self.family = None
        self.decisions: List[dict] = []

    # ---- events
    def begin_run(self, info: dict) -> None:
        self.n_runs += 1
        self.run_id = info.get("run_id", f"run{self.n_runs}")
        self.family = info.get("family")

    def end_run(self, info: dict) -> dict:
        return {}

    def begin_episode(self, info: dict) -> None:
        self.ep = Episode(info["episode_id"], info["family"], info["goal"], info["obs"], info["time"], self.max_ctx)
        self.family = info["family"]
        # evaluation episodes: common random numbers (the action-sampling stream depends only on the episode id)
        self.eval_rng = np.random.default_rng(int(hashlib.sha256(str(info["episode_id"]).encode()).hexdigest()[:8], 16))

    def set_mode(self, m: dict) -> None:
        self.learning, self.explore = bool(m.get("learning", True)), bool(m.get("explore", True))
        self.eval_policy = m.get("policy", "ordinary")

    def p_ctx(self, obs, cands, goal) -> torch.Tensor:
        N = len(cands)
        e = self.ctx.estimate(obs, cands, goal)
        u = torch.ones(N, dtype=torch.float64) / N
        if e is None:
            return u
        return tilt(u, torch.tensor(e, dtype=torch.float64), self.ctx_alpha, self.sigma0, torch.ones(N, dtype=torch.bool))

    def policy(self, view: View) -> Dict[str, Any]:
        N = len(view.cands)
        return {"pi": torch.ones(N, dtype=torch.float64) / N}

    def decide(self, payload: dict) -> dict:
        cands = np.asarray(payload["cands"], np.float32)
        view = self.ep.view(cands)
        pol = self.policy(view)
        N = len(cands)
        pi = pol["pi"]
        if self.explore and self.learning and "mu" not in pol:
            e = self.explore_rate
            pi = (1 - e) * pi + e * torch.ones(N, dtype=torch.float64) / N
        if self.explore and self.learning:
            mu = pol.get("mu", pi)
        elif getattr(self, "eval_policy", "ordinary") == "learned" and "pi_l" in pol:
            mu = pol["pi_l"]
        else:
            mu = pol["pi"]
        mu = mu / mu.sum()
        a = int((self.rng if self.learning else self.eval_rng).choice(N, p=mu.numpy()))
        self._after_decide(view, cands, a, mu, pol)
        self.ep.add(KIND_ACT, item_vec(KIND_ACT, act=cands[a]), payload["time"] + 1.0)
        self.ep.t += 1
        return {"index": a}

    def _after_decide(self, view, cands, a, mu, pol) -> None:
        key = f"{self.ep.id}:{self.ep.t}"
        self.pending[key] = {"obs": self.ep.obs.copy(), "act": cands[a].copy(), "goal": self.ep.goal.copy()}

    def result(self, payload: dict) -> None:
        self.ep.obs = np.asarray(payload["obs"], np.float32)
        self.ep.add(KIND_OBS, item_vec(KIND_OBS, obs=self.ep.obs), payload["time"])

    def verified(self, events: List[dict]) -> None:
        for e in events:
            key = f"{e['episode_id']}:{e['t']}"
            if self.ep is not None and e["episode_id"] == self.ep.id:
                self.ep.add(KIND_OUT, item_vec(KIND_OUT, out=[e["progress"], e["success"], e["new"]]),
                            self.ep.times[-1] + 1.0)
            info = self.pending.pop(key, None)
            if info is None or not self.learning:
                continue
            v = float(e["success"]) + float(e["new"])
            self.ctx.add(info["obs"], info["act"], info["goal"], v)
            self.retr.add(info["obs"], info["act"], info["goal"], v)
            self._on_verified(key, e, info)

    def _on_verified(self, key, e, info) -> None:
        pass

    def end_episode(self, info: dict) -> None:
        pass

    def predict(self, payload: dict) -> List[dict]:
        out = []
        for q in payload["queries"]:
            v = view_from_query(q, self.max_ctx)
            obs = q["history"][-1]["obs"] if q["history"] else q["obs0"]
            e = self.retr.estimate(obs, v.cands, v.goal)
            out.append({"U_retrieval": None if e is None else e.tolist()})
        return out

    def diagnostics(self, _=None) -> dict:
        return {"condition": self.condition, "n_decisions": len(self.decisions)}

    def dump(self, path: str) -> None:
        pass

    def save(self, path: str) -> None:
        pass

    def ping(self, _=None) -> str:
        return "ok"


class FrozenAgent(BaseAgent):
    condition = "frozen"


class ContextAgent(BaseAgent):
    condition = "context"

    def policy(self, view):
        return {"pi": self.p_ctx(self.ep.obs, view.cands, view.goal)}


class RetrievalAgent(BaseAgent):
    condition = "retrieval"

    def policy(self, view):
        N = len(view.cands)
        e = self.retr.estimate(self.ep.obs, view.cands, view.goal)
        u = torch.ones(N, dtype=torch.float64) / N
        if e is None:
            return {"pi": u}
        return {"pi": tilt(u, torch.tensor(e, dtype=torch.float64), self.alpha_fixed, self.sigma0,
                           torch.ones(N, dtype=torch.bool))}


# ================================================================================================ CAM
class CamAgent(BaseAgent):
    """CAM research copy: CamResearchModel + CamLearner (faithful schedule) + LCL selection with betting tests."""
    parametric = True

    def __init__(self, condition: str = "cam_live", seed: int = 0, model_cfg: Optional[dict] = None,
                 sched_cfg: Optional[dict] = None, lcl_cfg: Optional[dict] = None, removed: tuple = (),
                 init_state: Optional[str] = None, **kw):
        super().__init__(seed=seed, **kw)
        self.condition = condition
        torch.manual_seed(seed)
        mc = ModelConfig(**{**(model_cfg or {}), "seed": seed})
        self.model = CamResearchModel(mc, RAW_DIMS)
        self.model.removed = set(removed)
        sc = dict(sched_cfg or {})
        if condition == "param_init":
            sc["learn"] = False
        sc.setdefault("seed", seed)
        if "betas" in sc:
            sc["betas"] = tuple(sc["betas"])
        if "frozen_groups" in sc:
            sc["frozen_groups"] = tuple(sc["frozen_groups"])
        if "disabled_providers" in sc:
            sc["disabled_providers"] = tuple(sc["disabled_providers"])
        self.store = ExperienceStore(seed=seed, max_ctx=self.max_ctx)
        self.learner = CamLearner(self.model, self.store, ScheduleConfig(**sc))
        lc = {"steps_per_decision": 3, "probe_rate": 0.1, "explore_rate": 0.15}       # configs/cam_live.yaml:206-210
        lc.update(lcl_cfg or {})
        if condition in ("parametric", "combined", "param_init"):
            lc.update(alpha_fixed=self.alpha_fixed, probe_rate=0.0)
        self.lcl_c = LCLConfig(**lc)
        self.lcl_state = LCLState(self.lcl_c, seed=seed)
        self.seq = 0
        self.ep_recs: List[Record] = []
        if init_state:
            self.load(init_state)
            self.learner.reset_fast()          # a continued lifetime starts a new run: fast state at the learned prior

    # ---- model calls
    @torch.no_grad()
    def _scores(self, views: List[View]) -> Dict[str, torch.Tensor]:
        was = self.model.training
        self.model.eval()
        try:
            o = self.model.decide_forward(make_inputs(views))
        finally:
            self.model.train(was)
        q = torch.sigmoid(o.q_logit)                       # [B, N, M]
        pv = torch.sigmoid(o.ver_logit)                    # [B, N]
        U = self.lcl_c.w_obj * q.mean(-1) + (self.lcl_c.w_ver * pv if "lcl_verified" not in self.model.removed else 0)
        return {"q": q, "pv": pv, "ver_logit": o.ver_logit, "U": U, "phi": o.phi[:, :, 0], "z": o.z}

    def policy(self, view: View) -> Dict[str, Any]:
        N = len(view.cands)
        feas = torch.ones(N, dtype=torch.bool)
        s = self._scores([view])
        U = s["U"][0].double()
        uni = torch.ones(N, dtype=torch.float64) / N
        p_base = uni if self.condition in ("parametric", "param_init") else self.p_ctx(self.ep.obs, view.cands, view.goal)
        if self.condition == "combined":
            e = self.retr.estimate(self.ep.obs, view.cands, view.goal)
            if e is not None:
                U = 0.5 * (U + torch.tensor(e, dtype=torch.float64))
        sigma = self.lcl_state.sigma()
        alpha = self.lcl_state.alpha()
        a_full = self.lcl_c.alpha_max if self.lcl_c.alpha_fixed < 0 else self.lcl_c.alpha_fixed
        pi_ord = tilt(p_base, U, alpha, sigma, feas)
        pi_l = tilt(p_base, U, a_full, sigma, feas)
        q = s["q"][0].double()
        k = int((self.rng if self.learning else self.eval_rng).integers(q.shape[-1]))
        info = q.std(-1) if q.shape[-1] > 1 else torch.zeros(N, dtype=torch.float64)
        pi_x = experiment_dist(p_base, q[:, k] + s["pv"][0].double(), s["ver_logit"][0].double(), info, self.lcl_c,
                               sigma, feas)
        e_r, r_r = self.lcl_c.explore_rate, self.lcl_c.probe_rate
        mu = e_r * pi_x + r_r * pi_l + (1 - e_r - r_r) * pi_ord
        out = {"pi": pi_ord, "mu": mu, "pi_l": pi_l, "pi_x": pi_x, "p_base": p_base, "alpha": alpha, "U": U,
               "pv": s["pv"][0], "phi": s["phi"][0]}
        return out

    def _after_decide(self, view, cands, a, mu, pol) -> None:
        key = f"{self.ep.id}:{self.ep.t}"
        self.pending[key] = {"obs": self.ep.obs.copy(), "act": cands[a].copy(), "goal": self.ep.goal.copy()}
        U = pol["U"]
        self.decisions.append({"run": self.run_id, "fam": self.ep.family, "alpha": float(pol["alpha"]),
                               "U_max": float(U.max()), "U_spread": float(U.max() - U.min()),
                               "tv_ord_base": float(0.5 * (pol["pi"] - pol["p_base"]).abs().sum()),
                               "learning": self.learning})
        if not self.learning:
            return
        self.lcl_state.pending[key] = {"a": a, "mu": mu.tolist(), "p_base": pol["p_base"].tolist(),
                                       "pi_l": pol["pi_l"].tolist(), "pi_x": pol["pi_x"].tolist(),
                                       "p_ver": float(pol["pv"][a]), "mode": "lcl"}
        self.seq += 1
        rec = Record(exp_id=key, run_id=self.run_id, objective_id=self.ep.id, family=self.ep.family, t=self.ep.t,
                     seq=self.seq, items=view.items, kinds=view.kinds, times=view.times, cands=cands, chosen=a,
                     mu=mu.numpy(), goal=view.goal, obs_before=self.ep.obs.copy(),
                     is_val=is_validation_episode(self.ep.id))
        rec.phi = pol["phi"][a].detach().clone()            # predictor cache: phi at prediction time (stale by design)
        self.store.add(rec)
        self.ep_recs.append(rec)

    def begin_run(self, info: dict) -> None:
        first = self.n_runs == 0
        super().begin_run(info)
        if first:
            self.learner.run_id = self.run_id
        else:
            self.learner.warm_start(self.run_id)
        self.store.current_family = self.family

    def begin_episode(self, info: dict) -> None:
        super().begin_episode(info)
        self.store.current_family = info["family"]
        self.ep_recs = []

    def result(self, payload: dict) -> None:
        super().result(payload)
        if not self.learning:
            return
        key = f"{self.ep.id}:{self.ep.t - 1}"
        rec = self.store.records.get(key)
        if rec is not None:
            rec.obs_next = np.asarray(payload["obs"], np.float32)
            rec.next_time = float(payload["time"])
        self._learn_after_decision()

    def _learn_after_decision(self) -> None:
        L = self.learner
        if not L.cfg.learn:
            return
        if self.lcl_c.learn and self.lcl_c.steps_per_decision > 0 and "lcl" in L.providers:
            L.run_providers(["lcl"], self.lcl_c.steps_per_decision)
        plan = L.poll()
        if plan is not None:
            L.learn(plan)
            L.maybe_promote(self.family)

    def _on_verified(self, key, e, info) -> None:
        rec = self.store.mature(key, {"r_obj": e["r_obj"], "new": e["new"], "progress": e["progress"],
                                      "success": e["success"]})
        if rec is None:
            return
        if self.ep is None or e["episode_id"] != self.ep.id:
            rec.end_of_episode_before_verify = True
        if getattr(rec, "phi", None) is not None:
            self.learner.fast_update(rec.phi, e["progress"])
        self.lcl_state.mature(key, Step(exp_id=key, r_obj=float(e["r_obj"]), achieved=[], new=bool(e["new"] > 0),
                                             has_verifiable=True))

    def end_episode(self, info: dict) -> None:
        if self.learning and self.ep_recs and self.learner.cfg.retention:
            done = [r for r in self.ep_recs if r.obs_next is not None and not r.is_val]
            if done:
                self.learner.anchors.add(self.model, done[-self.learner.cfg.anchor_last:], self.ep.family)

    def end_run(self, info: dict) -> dict:
        if self.learner.cfg.learn:
            return self.learner.promote("run end", self.family)
        return {}

    # ---- evaluator queries
    @torch.no_grad()
    def predict(self, payload: dict) -> List[dict]:
        base = super().predict(payload)
        views = [view_from_query(q, self.max_ctx) for q in payload["queries"]]
        out = []
        for i in range(0, len(views), 16):
            vs = views[i:i + 16]
            s = self._scores(vs)
            was = self.model.training
            self.model.eval()
            wm, wlv = self.model.world_pred(s["z"])
            self.model.train(was)
            for j in range(len(vs)):
                fm, fe, fn = self.learner.fast_state.predict(s["phi"][j].double(), "real")
                out.append({"U": s["U"][j].tolist(), "q": s["q"][j].mean(-1).tolist(), "q_members": s["q"][j].tolist(),
                            "p_ver": s["pv"][j].tolist(), "world_mean": wm[j].tolist(),
                            "world_var": wlv[j].exp().tolist(), "fast_mean": fm.tolist(),
                            "fast_var": (fe + fn).tolist()})
        for o, b in zip(out, base):
            o.update(b)
        return out

    # ---- logs and state
    def diagnostics(self, _=None) -> dict:
        L = self.learner
        return {"condition": self.condition, "counters": dict(L.counters), "lcl": self.lcl_state.summary(),
                "n_records": len(self.store.records), "n_anchors": len(L.anchors.refs),
                "retention_sets": list(L.retention_sets), "params": self.model.count()}

    def dump(self, path: str) -> None:
        """Write the update log, promotion log and decision log (JSON lines) — read by the analysis scripts."""
        os.makedirs(path, exist_ok=True)
        for name, rows in (("updates", self.learner.update_log), ("promotions", self.learner.promotion_log),
                           ("decisions", self.decisions)):
            tmp = os.path.join(path, f"{name}.jsonl.tmp")
            with open(tmp, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, default=_jsonable) + "\n")
            os.replace(tmp, os.path.join(path, f"{name}.jsonl"))

    def weights(self) -> Dict[str, np.ndarray]:
        return {n: p.detach().numpy().copy() for n, p in self.model.named_parameters()}

    def analyze(self, payload: Optional[dict] = None) -> dict:
        from .metrics import weight_stats
        return weight_stats(self.model)

    def activation_stats(self, payload: dict) -> dict:
        from .metrics import activation_stats
        views = [view_from_query(q, self.max_ctx) for q in payload["queries"]]
        return activation_stats(self.model, make_inputs(views))

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        torch.save({"learner": self.learner.state_dict(), "lcl_state": self.lcl_state.state_dict(),
                    "model_cfg": self.model.cfg.to_dict()}, tmp)
        os.replace(tmp, path)

    def load(self, path: str, optimizers: bool = True, lcl_state: bool = True) -> None:
        sd = torch.load(path, weights_only=False)
        self.learner.load_state_dict(sd["learner"], optimizers=optimizers)
        if lcl_state:
            self.lcl_state.load_state_dict(sd["lcl_state"])

    def load_weights_only(self, path: str) -> None:
        self.load(path, optimizers=False, lcl_state=False)

    def supervised_probe(self, payload: dict) -> dict:
        """Direct functional plasticity probe (no effect on the agent): on a COPY of the current model and optimizer
        state, fit fresh targets y [n, N] in (0, 1) given by the evaluator for decision inputs, through all trainable
        parameters with CAM's recipe (per-group AdamW, clip, warm-up from the copied schedule step), via BCE on the
        mean value-head probability. Returns the held-out BCE curve."""
        import copy as _copy
        import torch.nn.functional as Fn
        views = [view_from_query(q, self.max_ctx) for q in payload["queries"]]
        Y = torch.tensor(np.asarray(payload["targets"], np.float32))
        n_tr = int(payload.get("n_train", len(views) - 128))
        steps, bs, every = int(payload.get("steps", 300)), int(payload.get("batch", 16)), int(payload.get("every", 25))
        model = _copy.deepcopy(self.model)
        model.train()
        L = self.learner
        params = {g: [p for p in ps if p.requires_grad] for g, ps in model.param_groups().items()}
        opts, sched = {}, {}
        for g, ps in params.items():
            if not ps or g not in L.optimizers:
                continue
            opts[g] = L._make_opt(ps, L.lr[g])
            if payload.get("keep_moments", True):
                opts[g].load_state_dict(L.optimizers[g].state_dict())
            sched[g] = L.sched_step[g]
        X_all = make_inputs(views)
        te = list(range(n_tr, len(views)))
        rng = np.random.default_rng(int(payload.get("seed", 0)))

        def bce_mean_prob(logits, y):
            """Exact BCE of the member-mean probability, computed in the log domain (v2: no clamp, so a saturated
            head keeps its gradient; v1 clamped p to [1e-6, 1 - 1e-6], which zeroes the gradient of saturated heads)."""
            M = logits.shape[-1]
            log_p = torch.logsumexp(Fn.logsigmoid(logits), -1) - math.log(M)
            log_q = torch.logsumexp(Fn.logsigmoid(-logits), -1) - math.log(M)
            return -(y * log_p + (1 - y) * log_q).mean()

        def held_out() -> float:
            with torch.no_grad():
                model.eval()
                o = model.decide_forward(X_all.take(te), with_phi=False)
                model.train()
                return float(bce_mean_prob(o.q_logit, Y[te]))
        yt = Y[te].clamp(1e-9, 1 - 1e-9)
        floor = float(-(yt * yt.log() + (1 - yt) * (1 - yt).log()).mean())     # target entropy: the best achievable
        curve = [(0, held_out())]
        for k in range(1, steps + 1):
            idx = rng.choice(n_tr, bs, replace=False).tolist()
            o = model.decide_forward(X_all.take(idx), with_phi=False)
            loss = bce_mean_prob(o.q_logit, Y[idx])
            allp = params["experiential"] + params["heads"]
            gr = torch.autograd.grad(loss, allp, allow_unused=True)
            for q, g in zip(allp, gr):
                q.grad = g
            for g, ps in params.items():
                if g not in opts:
                    continue
                wg = [q for q in ps if q.grad is not None]
                if wg:
                    torch.nn.utils.clip_grad_norm_(wg, L.clip[g])
                    for pg in opts[g].param_groups:
                        pg["lr"] = L.lr[g] * L.lr_factor(sched[g])
                    opts[g].step()
                    sched[g] += 1
            for q in allp:
                q.grad = None
            if k % every == 0:
                curve.append((k, held_out()))
        ex = [c - floor for _, c in curve]
        return {"version": 2, "curve": curve, "final": curve[-1][1], "auc": float(np.mean([c for _, c in curve])),
                "target_entropy_floor": floor, "excess_curve": ex,
                "excess_auc": float(np.mean(ex)), "excess_after_50": ex[min(2, len(ex) - 1)],
                "excess_removed_frac_at_100": (ex[0] - ex[min(4, len(ex) - 1)]) / max(ex[0], 1e-12),
                "moments_loaded": bool(payload.get("keep_moments", True)) and any(
                    len(L.optimizers[g].state) > 0 for g in L.optimizers)}

    def reset_groups(self, payload: dict) -> dict:
        """Ablation 'reset-to-init': restore the named module groups to their initial values."""
        groups = set(payload["groups"])
        init = self.model.init_state()
        n = 0
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if self.model.module_group_of(name) in groups:
                    p.copy_(init[name])
                    n += p.numel()
        return {"reset_params": n}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def make_agent(condition: str, **kw) -> BaseAgent:
    if condition == "frozen":
        return FrozenAgent(**kw)
    if condition == "context":
        return ContextAgent(**kw)
    if condition == "retrieval":
        return RetrievalAgent(**kw)
    if condition in ("cam_live", "parametric", "combined", "param_init"):
        return CamAgent(condition=condition, **kw)
    raise ValueError(condition)
