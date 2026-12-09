"""Model-based agent over a MechLearner for clr.planning's continual control evaluator (RES-E, E-B10 interactive).

Identical planner to every other model-based agent (clr.planning.CEMPlanner with the same PlannerCfg). The only
addition is legitimate ONLINE IDENTIFICATION inside an episode: the agent remembers, per parallel environment, its
own previous observation and action, and scores the observed transition under every stored mechanism version of
every output (robust Student-t likelihood); the per-(env, output) posterior over versions (prior = usage share at the
episode start, sticky afterwards) selects the version used for that environment's rollouts. This uses only the
agent's own action-outcome history (DIRECTIVE §16: legitimate), never the task's variant or mechanism ids.
``begin_episode`` resets it (the agent knows when it is reset); ``end_task`` is ignored.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.special import logsumexp

from ..planning import CEMPlanner, ObjectiveBank, PlannerCfg


class MechAgent:
    def __init__(self, learner, planner: PlannerCfg, family, explore_std: float = 0.2, seed: int = 0,
                 name: str = "mech-agent", identify: bool = True):
        self.model, self.pcfg, self.f = learner, planner, family
        self.planner = CEMPlanner(planner, family.m, seed)
        self.explore_std = explore_std
        self.rng = np.random.default_rng(seed + 1)
        self.name = name
        self.identify = identify
        self.prev_o = None
        self.prev_a = None
        self.logw = None          # list per output: (E, K_j) log weights
        self.vids = None
        self.n_id_updates = 0

    def begin_episode(self, E: int) -> None:
        self.planner.reset(E)
        self.prev_o, self.prev_a = None, None
        L = self.model
        self.vids, self.logw = [], []
        if not getattr(L, "ready", False):
            return
        for j in range(L.out_dim):
            lib = L.libs[L.out[j].lib]
            vs = [v for v in lib.versions.values() if v.status != "merged" and v.stats.n >= L.cfg.min_suffix]
            tot = sum(v.stats.n for v in vs) or 1.0
            self.vids.append([v.vid for v in vs])
            self.logw.append(np.repeat(np.log(np.array([v.stats.n / tot for v in vs]) + 1e-12)[None], E, 0))

    def _update(self, obs, ctx):
        L = self.model
        if self.prev_o is None or not self.vids or not self.identify:
            return
        X = np.concatenate([self.prev_o, self.prev_a, ctx], 1) if ctx.shape[1] else \
            np.concatenate([self.prev_o, self.prev_a], 1)
        dy = obs - self.prev_o
        for j in range(L.out_dim):
            lib = L.libs[L.out[j].lib]
            ll = np.stack([lib.versions[k].stats.logpred(L._phi(j, X, lib.versions[k].P), dy[:, j], L.cfg.dof_cap)
                           for k in self.vids[j]], 1)
            lw = self.logw[j] + ll
            self.logw[j] = lw - logsumexp(lw, axis=1, keepdims=True)
        self.n_id_updates += 1

    def _assign(self, E):
        if not self.vids or self.prev_o is None or not self.identify:
            return None
        return np.stack([np.asarray(self.vids[j])[self.logw[j].argmax(1)] for j in range(len(self.vids))], 1)

    def act(self, obs: np.ndarray, tasks: Sequence, explore: bool) -> np.ndarray:
        E = len(obs)
        ctx = np.stack([t.ctx for t in tasks]) if len(tasks[0].ctx) else np.zeros((E, 0))
        if self.logw is not None and self.vids and len(self.logw[0]) != E:
            self.begin_episode(E)
        self._update(obs, ctx)
        assign = self._assign(E)
        bank = ObjectiveBank([t.objective for t in tasks])
        L = self.model
        clip = self.f.spec.clip

        def step(S, A):
            Eb, N, n = S.shape
            parts = [S.reshape(Eb * N, n), A.reshape(Eb * N, -1)]
            if ctx.shape[1]:
                parts.append(np.repeat(ctx, N, axis=0))
            X = np.concatenate(parts, 1)
            if assign is None:
                D = L.predict(X)
            else:
                D = L.predict_assigned(X, np.repeat(assign, N, axis=0))
            return np.clip(S + D.reshape(Eb, N, n), -clip, clip), None
        a = self.planner.plan(obs, step, bank.reward)
        if explore and self.explore_std > 0:
            a = np.clip(a + self.explore_std * self.rng.standard_normal(a.shape), -1, 1)
        self.prev_o, self.prev_a = obs.copy(), a.copy()
        return a

    def observe(self, X, Y, R, X_next_obs, tasks) -> None:
        self.model.observe(X, Y)

    def end_task(self) -> None:
        return None

    def resources(self) -> dict:
        return self.model.resources()
