"""Controlled decision environments with independently verified, delayed outcomes, and the sealed evaluator.

Built on ``clr.worlds.WorldFamily`` (IMPL-W, typed mechanism library). A *task family* is one mechanism assignment
(variant). An episode is one objective: move observed variable j past a threshold tau in a given direction within
``horizon`` decisions,
choosing each time among ``n_cand`` proposed actions (the proposals stand in for the backbone's candidates). Action
choice matters (the variant's mechanisms map actions to state changes); outcomes are verified by the evaluator and
delivered after ``verify_lag`` decisions (pending decisions are unlabelled, as live).

The evaluator owns everything private: world structure, variants, sealed seeds, true values, scores. The learner only
receives the public events listed in ``Evaluator._episode`` (goal vector, noisy observations, proposals, verified
outcomes of its own decisions) through ``harness.LearnerHandle``.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from clr.worlds import WorldFamily, WorldSpec

N_OBS, N_ACT = 4, 2
RAW_DIMS = {"obs": N_OBS, "act": N_ACT, "item": N_OBS + N_ACT + 3, "goal": N_OBS + 2}


@dataclass
class EnvConfig:
    regime: str = "informative"   # "informative" | "sparse" (live-like: success ~0, "new" = success)
    world_seed: int = 0
    n_mech: int = 8
    leak: float = 0.15
    noise: float = 0.02
    horizon: int = 6
    n_cand: int = 6
    delta_lo: float = 0.6         # threshold distance |tau - s0_j| (informative regime)
    delta_hi: float = 1.0
    new_delta: float = 0.1
    verify_lag: int = 2
    obs_noise: float = 0.05
    gamma: float = 0.9

    def to_dict(self) -> dict:
        return asdict(self)


def _seed(*parts) -> int:
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


class Evaluator:
    """Sealed evaluator. ``sealed_seed`` derives every private random stream; results report only its hash."""

    def __init__(self, cfg: EnvConfig, n_families: int, sealed_seed: int, family_offset: int = 0):
        self.cfg = cfg
        self.sealed = int(sealed_seed)
        spec = WorldSpec(n_state=N_OBS, n_action=N_ACT, n_hidden=0, n_mech=cfg.n_mech, leak=cfg.leak, noise=cfg.noise,
                         clip=3.0, seed=cfg.world_seed)
        self.world = WorldFamily(spec)
        self.ctrl = [j for j in range(N_OBS) if any(p >= N_OBS for p in self.world.parents[j])]
        # variants: draw a larger pool and take a slice, so "fresh" families (offset) never repeat earlier ones
        pool = self.world.make_variants(64, seed=_seed("variants", cfg.world_seed))
        self.variants = pool[family_offset:family_offset + n_families]
        self.n_families = len(self.variants)
        self.labels = [f"fam{family_offset + i}" for i in range(self.n_families)]
        self.tick = 0
        self.ep_counter = 0
        self.pending: List[dict] = []
        self._oracle_cache: Dict[Any, dict] = {}

    def sealed_hash(self) -> str:
        return hashlib.sha256(f"sealed:{self.sealed}".encode()).hexdigest()[:16]

    # ---------------------------------------------------------------------------------------------- task sampling
    def _episode_params(self, fam: int, rng: np.random.Generator) -> dict:
        """Objective: move controllable variable j past the threshold tau in direction dir (|tau - s0_j| in
        [delta_lo, delta_hi]); sparse regime (live-like): |tau| in [3.2, 3.6] lies beyond the state clip, so success is impossible."""
        c = self.cfg
        j = int(rng.choice(self.ctrl))
        s0 = self.world.sample_init(1, rng, "init")[0]
        dr = float(rng.choice([-1.0, 1.0]))
        if c.regime == "sparse":
            tau = dr * float(rng.uniform(3.2, 3.6))          # beyond the state clip (3.0): unattainable by construction
        else:
            tau = float(s0[j] + dr * rng.uniform(c.delta_lo, c.delta_hi))
        goal = np.zeros(RAW_DIMS["goal"], np.float32)
        goal[j], goal[N_OBS], goal[N_OBS + 1] = 1.0, tau, dr
        props = rng.uniform(-1, 1, (c.horizon, c.n_cand, N_ACT)).astype(np.float32)
        return {"fam": fam, "j": j, "tau": tau, "dir": dr, "s0": s0, "goal": goal, "props": props,
                "noise_seed": int(rng.integers(2**31))}

    def _outcome(self, p: dict, s: np.ndarray, s_next: np.ndarray) -> dict:
        j, tau, dr = p["j"], p["tau"], p["dir"]
        success = float(dr * (s_next[j] - tau) >= 0)
        prog = float(dr * (s_next[j] - s[j]))
        new = success if self.cfg.regime == "sparse" else float(success > 0 or prog > self.cfg.new_delta)
        return {"r_obj": success, "success": success, "progress": prog, "new": new}

    # ---------------------------------------------------------------------------------------------- episodes
    def _deliver(self, h, flush: bool = False) -> None:
        due = [e for e in self.pending if flush or e["due"] <= self.tick]
        if due:
            self.pending = [e for e in self.pending if not (flush or e["due"] <= self.tick)]
            h.call("verified", [{k: v for k, v in e.items() if k != "due"} for e in due])

    def _episode(self, h, p: dict, ep_id: str, learning: bool) -> dict:
        c = self.cfg
        rng = np.random.default_rng(p["noise_seed"])
        mech = self.variants[p["fam"]]
        S = np.zeros((1, self.world.n_full))
        S[0, :N_OBS] = p["s0"]
        obs = (S[0, :N_OBS] + c.obs_noise * rng.standard_normal(N_OBS)).astype(np.float32)
        h.call("begin_episode", {"episode_id": ep_id, "family": self.labels[p["fam"]], "goal": p["goal"],
                                 "obs": obs, "time": float(self.tick * 60.0)})
        ret, steps, success = 0.0, 0, 0.0
        for t in range(c.horizon):
            d = h.call("decide", {"cands": p["props"][t], "time": float(self.tick * 60.0)})
            a = p["props"][t][int(d["index"])]
            S2 = self.world.step(mech, S, a[None], rng=rng)
            out = self._outcome(p, S[0, :N_OBS], S2[0, :N_OBS])
            S = S2
            obs = (S[0, :N_OBS] + c.obs_noise * rng.standard_normal(N_OBS)).astype(np.float32)
            self.tick += 1
            steps = t + 1
            if learning or True:
                self.pending.append({"episode_id": ep_id, "t": t, "due": self.tick + c.verify_lag - 1, **out})
            h.call("result", {"obs": obs, "time": float(self.tick * 60.0 - 30.0)})
            self._deliver(h)
            if out["success"] > 0:
                ret, success = c.gamma ** t, 1.0
                break
        h.call("end_episode", {"episode_id": ep_id, "steps": steps})
        return {"success": success, "return": ret, "steps": steps}

    def run_block(self, h, family: int, n_episodes: int, stream: str = "train", flush: bool = True) -> List[dict]:
        """Learning episodes on one family (public events only). Returns per-episode verified results."""
        rng = np.random.default_rng(_seed(self.sealed, stream, family, self.ep_counter))
        out = []
        for _ in range(n_episodes):
            p = self._episode_params(family, rng)
            self.ep_counter += 1
            out.append(self._episode(h, p, f"{stream}-{self.labels[family]}-{self.ep_counter}", True))
        if flush:
            self._deliver(h, flush=True)
        return out

    def heldout_eval(self, h, family: int, n_episodes: int = 24, key: str = "eval", policy: str = "ordinary") -> dict:
        """Sealed held-out episodes (same set at every call for comparability); learning and exploration off.
        ``policy``: "ordinary" (the policy as it would act) or "learned" (CAM: LCL's pi_L at full authority)."""
        self._deliver(h, flush=True)
        h.call("set_mode", {"learning": False, "explore": False, "policy": policy})
        rng = np.random.default_rng(_seed(self.sealed, key, family))
        res = []
        tick0, pend0 = self.tick, list(self.pending)
        for i in range(n_episodes):
            p = self._episode_params(family, rng)
            res.append(self._episode(h, p, f"{key}-{self.labels[family]}-{i}", False))
        self.pending = pend0                 # eval outcomes are delivered only within the eval episode window
        self.tick = tick0
        h.call("set_mode", {"learning": True, "explore": True})
        ref = self.references(family, n_episodes, key)
        sr = float(np.mean([r["success"] for r in res]))
        rt = float(np.mean([r["return"] for r in res]))
        return {"family": self.labels[family], "n": n_episodes, "policy": policy, "success": sr, "return": rt,
                "norm_return": (rt - ref["random_return"]) / max(1e-9, ref["oracle_return"] - ref["random_return"]),
                **{f"ref_{k}": v for k, v in ref.items()}}

    # ---------------------------------------------------------------------------------------------- ground truth
    def _true_step(self, fam: int, s: np.ndarray, A: np.ndarray) -> np.ndarray:
        S = np.zeros((len(A), self.world.n_full))
        S[:, :N_OBS] = s
        return self.world.step(self.variants[fam], S, A, noise=False)[:, :N_OBS]

    def greedy_index(self, fam: int, p: dict, s: np.ndarray, t: int) -> int:
        """Planner with the TRUE noise-free model: an immediately successful candidate if any, else the candidate
        whose best depth-2 continuation (over the actual next proposals) moves s_j furthest in the goal direction."""
        c, j, dr = self.cfg, p["j"], p["dir"]
        s1 = self._true_step(fam, s, p["props"][t])
        succ = dr * (s1[:, j] - p["tau"]) >= 0
        if succ.any():
            return int(np.argmax(succ))
        if t + 1 >= c.horizon:
            return int(np.argmax(dr * s1[:, j]))
        sc = np.array([np.max(dr * self._true_step(fam, s1[i], p["props"][t + 1])[:, j]) for i in range(len(s1))])
        return int(np.argmax(sc))

    def oracle_values(self, fam: int, p: dict, s: np.ndarray, t: int) -> np.ndarray:
        """Per candidate at decision t: Q^{planner}(s, a) = discounted verified success when a is taken and the true-
        model planner (``greedy_index``) acts afterwards on the actual proposals (noise-free dynamics)."""
        c = self.cfg
        s1 = self._true_step(fam, s, p["props"][t])
        v = np.zeros(len(s1))
        for i in range(len(s1)):
            if self._outcome(p, s, s1[i])["success"] > 0:
                v[i] = 1.0
                continue
            cur = s1[i]
            for k in range(t + 1, c.horizon):
                a = self.greedy_index(fam, p, cur, k)
                nxt = self._true_step(fam, cur, p["props"][k][a][None])[0]
                if self._outcome(p, cur, nxt)["success"] > 0:
                    v[i] = c.gamma ** (k - t)
                    break
                cur = nxt
        return v

    def references(self, family: int, n_episodes: int, key: str) -> dict:
        """Random-policy and depth-2-oracle returns on the same sealed episodes (computed once, cached)."""
        ck = (family, n_episodes, key)
        if ck in self._oracle_cache:
            return self._oracle_cache[ck]
        c = self.cfg
        rng = np.random.default_rng(_seed(self.sealed, key, family))
        out = {"random_return": 0.0, "oracle_return": 0.0, "random_success": 0.0, "oracle_success": 0.0}
        for i in range(n_episodes):
            p = self._episode_params(family, rng)
            for pol in ("random", "oracle"):
                r2 = np.random.default_rng(p["noise_seed"])
                S = np.zeros((1, self.world.n_full))
                S[0, :N_OBS] = p["s0"]
                prng = np.random.default_rng(_seed("refpol", i, pol))
                for t in range(c.horizon):
                    if pol == "random":
                        k = int(prng.integers(c.n_cand))
                    else:
                        k = self.greedy_index(family, p, S[0, :N_OBS], t)
                    S2 = self.world.step(self.variants[family], S, p["props"][t][k][None], rng=r2)
                    o = self._outcome(p, S[0, :N_OBS], S2[0, :N_OBS])
                    S = S2
                    if o["success"] > 0:
                        out[f"{pol}_return"] += c.gamma ** t / n_episodes
                        out[f"{pol}_success"] += 1.0 / n_episodes
                        break
        self._oracle_cache[ck] = out
        return out

    def prediction_eval(self, h, family: int, n_states: int = 48, key: str = "pred") -> dict:
        """Held-out decision states from random-policy rollouts (sealed). The learner returns predictions for every
        candidate; the truth (one-step progress / success / new, oracle value) never leaves the evaluator."""
        queries, truth = self.prediction_queries(family, n_states, key)
        return {"truth": truth, "preds": h.call("predict", {"queries": queries})}

    def prediction_queries(self, family: int, n_states: int = 48, key: str = "pred"):
        c = self.cfg
        rng = np.random.default_rng(_seed(self.sealed, key, family))
        queries, truth = [], []
        while len(queries) < n_states:
            p = self._episode_params(family, rng)
            r2 = np.random.default_rng(p["noise_seed"])
            S = np.zeros((1, self.world.n_full))
            S[0, :N_OBS] = p["s0"]
            hist = []
            obs = (S[0, :N_OBS] + c.obs_noise * r2.standard_normal(N_OBS)).astype(np.float32)
            obs0 = obs
            T = int(rng.integers(0, c.horizon))
            done = False
            for t in range(T):
                k = int(rng.integers(c.n_cand))
                S2 = self.world.step(self.variants[family], S, p["props"][t][k][None], rng=r2)
                o = self._outcome(p, S[0, :N_OBS], S2[0, :N_OBS])
                S = S2
                nobs = (S[0, :N_OBS] + c.obs_noise * r2.standard_normal(N_OBS)).astype(np.float32)
                hist.append({"act": p["props"][t][k], "obs": nobs, "verified": o if t < T - c.verify_lag + 1 else None})
                if o["success"] > 0:
                    done = True
                    break
            if done:
                continue
            s = S[0, :N_OBS]
            s1 = self._true_step(family, s, p["props"][T])
            outs = [self._outcome(p, s, s1[i]) for i in range(c.n_cand)]
            queries.append({"goal": p["goal"], "obs0": obs0, "history": hist, "cands": p["props"][T]})
            truth.append({"progress": np.array([o["progress"] for o in outs]),
                          "success": np.array([o["success"] for o in outs]),
                          "new": np.array([o["new"] for o in outs]),
                          "delta": s1 - s,
                          "oracle_v": self.oracle_values(family, p, s, T)})
        return queries, truth
