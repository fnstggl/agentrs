"""FormalEnv: the isolated formal environment for learners (contract v4 5.7; ruling N10: no in-world bridge).

Interface for workstream EL to integrate (object API; numpy observations; no human names: symbols and labels are
integer ids in canonical foundation order). Reference implementation, single episode at a time:

    env = FormalEnv(foundation, registry, FormalEnvConfig())
    obs = env.reset(goal=None)            # goal: None (self-generated conjectures) or (stmt, ehyps) from a sampler
    obs, signal, done, info = env.step(action)

Actions (fixed count `env.n_actions`):
    [0, n_found)                          push foundation label j (`$f` labels in `$v` order, then `$a` labels)
    [A_HYP, A_HYP + max_hyps)             push the goal's hypothesis i (h.i)
    [A_THM, A_THM + thm_max)              push registry theorem k (thm.k), k < len(registry)
    [A_SYM, A_SYM + n_symbols)            append symbol s to the conjecture buffer
    A_END                                 close the conjecture buffer: it becomes the episode's target
    A_SUBMIT                              submit the current proof for the target (or, with no target, for the
                                          single stack entry: a self-generated statement)
An invalid push (unknown, forward, budget) leaves the stack unchanged and costs one action. A push whose kernel step
fails ends the episode (the proof is wrong). The episode ends when the kernel ACCEPTs a submission (the theorem is
appended to the registry, unless it is a duplicate), when a submission is rejected, or when the action or kernel
step budget is exhausted. Automatic termination as in the contract: if the stack is exactly [target], the proof is
submitted.

Observation (int32): `stack` [max_stack, max_expr] (top first, symbol id + 1, 0 = pad), `stack_len`
[max_stack], `target` [max_expr], `target_len`, `buffer` [max_expr], `registry` [max_registry_obs, max_expr]
(most recent last), `registry_count`, `steps_left`, `actions_left`. No verdict reasons, no hidden target lists.
Signals are declared per experiment: `signal_fn(event) -> int` (default: always 0); `info` carries the kernel
verdict for the evaluator side only (EL must not feed it to the learner unless the experiment declares it).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kernel
from .kernel import PROVABLE, Budget, Foundation, Theorem


@dataclass(frozen=True)
class FormalEnvConfig:
    max_stack: int = 16
    max_expr: int = 64
    max_registry_obs: int = 64
    max_hyps: int = 8
    thm_max: int = 256
    episode_steps: int = 1 << 16          # kernel steps per episode
    episode_actions: int = 512
    budget: Budget = Budget()             # kernel caps for each submission


class _DvRecorder:
    """A $d set that contains every pair of distinct variables and records the pairs it is asked about."""

    def __init__(self):
        self.seen = set()

    def __contains__(self, pair) -> bool:
        self.seen.add(pair)
        return True


class FormalEnv:
    def __init__(self, fd: Foundation, registry, cfg: FormalEnvConfig = FormalEnvConfig(), signal_fn=None,
                 submitter: str = "learner"):
        self.fd, self.registry, self.cfg = fd, registry, cfg
        self.signal_fn = signal_fn or (lambda event: 0)
        self.submitter = submitter
        self.labels = [lab for (lab, _tc, _v) in fd.floats] + [ax.label for ax in fd.axioms]
        self.symbols = list(fd.consts) + list(fd.vars)
        self.sym_id = {s: i + 1 for i, s in enumerate(self.symbols)}
        self.A_HYP = len(self.labels)
        self.A_THM = self.A_HYP + cfg.max_hyps
        self.A_SYM = self.A_THM + cfg.thm_max
        self.A_END = self.A_SYM + len(self.symbols)
        self.A_SUBMIT = self.A_END + 1
        self.n_actions = self.A_SUBMIT + 1
        self.tick = 0


    # ---- episode
    def reset(self, goal=None):
        self.goal_stmt, self.ehyps = (tuple(goal[0]), tuple(goal[1])) if goal else (None, ())
        if len(self.ehyps) > self.cfg.max_hyps:
            raise ValueError("too many goal hypotheses")
        self.target = self.goal_stmt
        self.proof, self.stack, self.steps, self.buffer, self.n_act = [], [], 0, [], 0
        self._dv = _DvRecorder()
        self.done = False
        return self._obs()

    def step(self, a: int):
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        a, c, info, event = int(a), self.cfg, {}, None
        self.n_act += 1
        if 0 <= a < self.A_SYM:
            lab = self.labels[a] if a < self.A_HYP else (f"h.{a - self.A_HYP}" if a < self.A_THM
                                                          else f"thm.{a - self.A_THM}")
            event = self._push(lab, info)
        elif self.A_SYM <= a < self.A_END:
            if len(self.buffer) < c.max_expr:
                self.buffer.append(self.symbols[a - self.A_SYM])
        elif a == self.A_END:
            if self.goal_stmt is None and self.buffer:
                self.target = tuple(self.buffer)
            self.buffer = []
        elif a == self.A_SUBMIT:
            event = self._submit(info)
        if event is None and self.target is not None and len(self.stack) == 1 and self.stack[0] == self.target:
            event = self._submit(info)
        if not self.done and (self.n_act >= c.episode_actions or self.steps >= c.episode_steps):
            self.done, event = True, event or {"kind": "budget"}
        sig = int(self.signal_fn(event)) if event else 0
        return self._obs(), sig, self.done, info

    def _thm(self, stmt) -> Theorem:
        """The submission. $d: during the episode every pair of distinct variables is allowed and the pairs the
        kernel checks are recorded; the submission states exactly those (the minimal $d set of its proof)."""
        vi = self.fd.var_index
        dv = tuple(sorted(self._dv.seen, key=lambda p: (vi[p[0]], vi[p[1]])))
        return Theorem(self.fd.hash, stmt, self.ehyps, dv, tuple(self.proof))

    def _push(self, lab, info):
        probe = Theorem(self.fd.hash, (PROVABLE,), self.ehyps, (), (lab,))
        st = kernel.resolve(self.fd, self.registry, probe)
        if isinstance(st, kernel.Verdict):
            info["invalid_push"] = st.reason
            return None
        lim = Budget(self.cfg.episode_steps, self.cfg.budget.proof_len, self.cfg.budget.stack_depth,
                     self.cfg.budget.expr_len)
        r = kernel.step(self.fd, st[0], self.stack, self._dv, lim, self.steps, len(self.proof))
        self.proof.append(lab)
        if isinstance(r, kernel.Verdict):
            self.done = True
            info["verdict"] = r
            return {"kind": "step_failed", "verdict": r}
        self.steps = r
        return None

    def _submit(self, info):
        stmt = self.target if self.target is not None else (self.stack[0] if len(self.stack) == 1 else None)
        self.done = True
        if stmt is None:
            return {"kind": "nothing_to_submit"}
        before = len(self.registry)
        v, idx = self.registry.submit(self._thm(stmt), self.cfg.budget, self.submitter, self.tick)
        self.tick += 1
        appended = len(self.registry) > before
        info["verdict"], info["index"], info["appended"] = v, idx, appended
        return {"kind": "submitted", "verdict": v, "index": idx, "appended": appended,
                "conditional": bool(self.ehyps), "stmt": stmt}

    # ---- observation
    def _enc(self, expr):
        out = np.zeros(self.cfg.max_expr, np.int32)
        ids = [self.sym_id[s] for s in expr[: self.cfg.max_expr]]
        out[: len(ids)] = ids
        return out

    def _obs(self):
        c = self.cfg
        st = np.zeros((c.max_stack, c.max_expr), np.int32)
        sl = np.zeros(c.max_stack, np.int32)
        for i, e in enumerate(reversed(self.stack[-c.max_stack:])):
            st[i], sl[i] = self._enc(e), len(e)
        ents = self.registry.entries[-c.max_registry_obs:]
        reg = np.zeros((c.max_registry_obs, c.max_expr), np.int32)
        for i, e in enumerate(ents):
            reg[i] = self._enc(e.stmt)
        tgt = self.target or ()
        return {"stack": st, "stack_len": sl, "target": self._enc(tgt), "target_len": np.int32(len(tgt)),
                "buffer": self._enc(self.buffer), "registry": reg, "registry_count": np.int32(len(ents)),
                "steps_left": np.int32(max(0, c.episode_steps - self.steps)),
                "actions_left": np.int32(max(0, c.episode_actions - self.n_act))}
