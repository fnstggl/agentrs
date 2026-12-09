"""EVALUATOR-SIDE rollouts of frozen policies with skill-conditional interventions (docs/SKILLS.md section 3).

    pol = LearnerPolicy(make_learner, checkpoint_bytes)      # fresh learner from the checkpoint, through FrozenView
    pol = ControllerPolicy(controller)                       # a scripted calibration controller (reference only)
    tr = rollout(cfg, ws, pol, T=256, episodes=2, intervention=SkillSuppress(0, 3), mask=None)

One episode per world slot from each world's initial state (`episodes` copies of the set in one batch, copy-major as
discovery.worlds.WorldSet.tile), T ticks, agents that die stay dead. Per tick the policy receives ONLY the v5
observation (env.observation.ObservationLayout(cfg).split of env.observe with public params; the world-side tick of
discovery.rollout) and, for learners, the v5 Transition through FrozenView.observe (episode state only; the declared
signal `mode`). The evaluator records the chosen and the EXECUTED action, the skill labels the policy reports
(`skill_index`, `skill_started`), the suppression mask and skills.effects.tick_features. An intervention replaces
chosen actions by WAIT (an actuator intervention: the policy sees only the consequences of what was executed).
Nothing recorded here is ever passed to a policy.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from .. import schema
from .effects import tick_features


# ================================================================================================ policies
class LearnerPolicy:
    """A v5 learner under test: a FRESH learner from `make_learner()` loaded with the checkpoint bytes per rollout,
    acting through learners.interface.FrozenView. Its knowledge_state() is compared before and after (recorded in the
    trace; a change raises). Optional evaluator accessors on the learner: skill_index(), skill_started(),
    skill_levels(), set_skill_mask(mask)."""

    def __init__(self, make_learner, checkpoint: bytes, name: str = "learner"):
        self.make_learner, self.blob, self.name = make_learner, bytes(checkpoint), name
        self.sha256 = hashlib.sha256(self.blob).hexdigest()
        self.L = self.view = None
        probe = make_learner()
        self.levels = int(probe.skill_levels()) if hasattr(probe, "skill_index") else 0
        self.n_skills = int(probe.skill_count()) if hasattr(probe, "skill_count") else None
        self.can_mask = hasattr(probe, "set_skill_mask")

    def start(self, n_actors: int, mask=None) -> None:
        from ..learners.interface import FrozenView
        L = self.make_learner()
        L.load_checkpoint(self.blob)
        self.ks0 = L.knowledge_state()
        if mask is not None:
            L.set_skill_mask(mask)
        self.L, self.view = L, FrozenView(L)
        self.view.reset_episode_state(None)
        self._observe_ok = True

    def act(self, o5):
        return self.view.act(o5)

    def skill_index(self):
        if not self.levels:
            return None
        x = np.asarray(self.L.skill_index(), np.int64)
        return x.reshape(x.shape[0], -1)

    def skill_started(self):
        if not self.levels or not hasattr(self.L, "skill_started"):
            return None
        x = np.asarray(self.L.skill_started(), bool)
        return x.reshape(x.shape[0], -1)

    def observe(self, tr) -> None:
        from ..learners.interface import EvaluationViolation
        if self._observe_ok:
            try:
                self.view.observe(tr)
            except EvaluationViolation:
                self._observe_ok = False

    def finish(self) -> dict:
        ks = self.L.knowledge_state()
        self.view.close()
        if ks != self.ks0:
            from ..learners.interface import EvaluationViolation
            raise EvaluationViolation("knowledge state changed during a skill-verification rollout")
        return {"knowledge_state_unchanged": True, "checkpoint_sha256": self.sha256}


class ControllerPolicy:
    """A scripted controller (calibration reference; never evidence of discovery). The controller implements
    reset(n_actors, rng), act(view_obs) -> actions [N], skill_index() -> [N, L], skill_started() -> [N, L] and
    optionally set_skill_mask(mask)."""

    def __init__(self, controller, name: str | None = None, seed: int = 0):
        self.c, self.name, self.seed = controller, name or type(controller).__name__, int(seed)
        self.levels = int(getattr(controller, "levels", 0))
        self.n_skills = getattr(controller, "n_skills", None)
        self.can_mask = hasattr(controller, "set_skill_mask")
        self.sha256 = hashlib.sha256(f"controller:{self.name}:{self.seed}".encode()).hexdigest()

    def start(self, n_actors: int, mask=None) -> None:
        self.c.reset(n_actors, np.random.default_rng(self.seed))
        if mask is not None:
            self.c.set_skill_mask(mask)

    def act(self, o5):
        return np.asarray(self.c.act(o5), np.int32)

    def skill_index(self):
        return None if not self.levels else np.asarray(self.c.skill_index(), np.int64).reshape(-1, self.levels)

    def skill_started(self):
        if not self.levels or not hasattr(self.c, "skill_started"):
            return None
        return np.asarray(self.c.skill_started(), bool).reshape(-1, self.levels)

    def observe(self, tr) -> None:
        return None

    def finish(self) -> dict:
        return {"controller": self.name}


# ================================================================================================ interventions
class Intervention:
    """Per-tick actuator intervention: __call__(t, skills [N, L] | None, chosen [N], hist [N, H] executed actions
    (most recent last, -1 = none), valid [N]) -> bool [N] (True: execute WAIT instead)."""
    kind = "none"

    def reset(self, n_actors: int) -> None:
        pass

    def describe(self) -> dict:
        return {"kind": self.kind}


class SkillSuppress(Intervention):
    """While the agent executes skill `label` at `level`, its body executes WAIT."""
    kind = "skill_suppress"

    def __init__(self, level: int, label: int):
        self.level, self.label = int(level), int(label)

    def __call__(self, t, skills, chosen, hist, valid):
        return (skills[:, self.level] == self.label) & valid

    def describe(self):
        return {"kind": self.kind, "level": self.level, "label": self.label}


class ScheduledSuppress(Intervention):
    """Matched placebo: per actor a schedule of windows [start, start + extent) (copied from the skill's own segments
    in the unintervened rollout), active only on ticks when the actor is NOT executing the skill (or, for an
    implicit motif, at any tick). schedule: dict actor -> list of (start, extent)."""
    kind = "placebo_suppress"

    def __init__(self, schedule: dict, T: int, level: int | None = None, label: int | None = None):
        self.T, self.level, self.label = int(T), level, label
        self.schedule = schedule
        self._mask = None

    def reset(self, n_actors):
        m = np.zeros((self.T, n_actors), bool)
        for n, wins in self.schedule.items():
            for s, e in wins:
                m[s:min(s + e, self.T), n] = True
        self._mask = m

    def __call__(self, t, skills, chosen, hist, valid):
        m = self._mask[t] & valid
        if self.level is not None and skills is not None:
            m &= skills[:, self.level] != self.label
        return m

    def describe(self):
        return {"kind": self.kind, "windows": int(sum(len(v) for v in self.schedule.values())),
                "scheduled_steps": int(sum(e for v in self.schedule.values() for _, e in v))}


class MotifSuppress(Intervention):
    """Implicit tier: the motif's completing action is replaced by WAIT whenever the agent's previous executed actions
    equal the motif's prefix."""
    kind = "motif_suppress"

    def __init__(self, motif):
        self.motif = tuple(int(x) for x in motif)

    def __call__(self, t, skills, chosen, hist, valid):
        k = len(self.motif)
        m = (chosen == self.motif[-1]) & valid
        for i in range(k - 1):
            m &= hist[:, hist.shape[1] - (k - 1) + i] == self.motif[i]
        return m

    def describe(self):
        return {"kind": self.kind, "motif": list(self.motif)}


# ================================================================================================ the engine
@dataclasses.dataclass
class Trace:
    """One rollout: per-tick arrays [T, B, A(, ...)] (B = worlds x episodes, world of slot b = b % W)."""
    chosen: np.ndarray
    executed: np.ndarray
    suppressed: np.ndarray
    skills: np.ndarray | None           # [T, B, A, L]
    started: np.ndarray | None          # [T, B, A, L]
    F: dict                             # skills.effects.tick_features, stacked
    W: int
    E: int
    T: int
    A: int
    meta: dict

    @property
    def valid(self) -> np.ndarray:
        return self.F["valid"].astype(bool)

    @property
    def world(self) -> np.ndarray:
        return np.arange(self.W * self.E) % self.W

    def transitions(self) -> int:
        return int(self.valid.sum())


_ENG: dict = {}


def _engine(cfg, mode: str):
    key = (cfg.to_json(), mode)
    if key not in _ENG:
        import jax
        import jax.numpy as jnp

        from ..discovery.rollout import _world_fns
        from ..env.signals import signal
        obs_of, tick = _world_fns(cfg, None)

        def step(world_params, state, act, aux):
            s1, rec, world, chk = tick(world_params, state, act, aux)
            F = tick_features(jnp, cfg, state, s1, act, rec)
            r = signal(jnp, cfg, mode, state, s1)
            return s1, F, obs_of(world_params, s1), r
        _ENG[key] = (jax.jit(obs_of), jax.jit(step))
    return _ENG[key]


def rollout(cfg, ws, policy, T: int | None = None, episodes: int = 1, intervention: Intervention | None = None,
            mask=None, mode: str = "intake", hist_len: int = 8) -> Trace:
    """Roll `policy` over every world of `ws` (`episodes` copies in one batch) for T ticks (module docstring)."""
    import jax
    import jax.numpy as jnp

    from ..env.experience import Transition
    from ..env.observation import ObservationLayout
    T = int(T or cfg.horizon)
    E = int(episodes)
    tiled = ws.tile(E) if E > 1 else ws
    pp, ps = tiled.padded()
    B, A = len(tiled), cfg.n_agents
    N = B * A
    obs_fn, step_fn = _engine(cfg, mode)
    layout = ObservationLayout(cfg)
    state = {k: jnp.asarray(v) for k, v in ps.items()}
    obs = {k: np.asarray(v) for k, v in jax.device_get(obs_fn(pp, state)).items()}
    policy.start(N, mask=mask)
    if intervention is not None:
        intervention.reset(N)
    hist = -np.ones((N, hist_len), np.int64)
    WAIT = schema.A_WAIT
    ch, ex, sup, sk, st, feats = [], [], [], [], [], []
    alive = np.asarray(ps["agent_alive"]).reshape(-1) > 0
    for t in range(T):
        o5 = layout.split({k: v.reshape((N,) + v.shape[2:]) for k, v in obs.items()})
        action = policy.act(o5)
        chosen = np.asarray(getattr(action, "physical_action_id", action), np.int64).reshape(N)
        skills = policy.skill_index()
        started = policy.skill_started()
        m = np.zeros(N, bool) if intervention is None else np.asarray(
            intervention(t, skills, chosen, hist, alive), bool)
        executed = np.where(m, WAIT, chosen)
        s1, F, obs2, r = step_fn(pp, state, jnp.asarray(executed.reshape(B, A), jnp.int32), {})
        F, r, alive1 = jax.device_get((F, r, s1["agent_alive"]))
        obs2 = {k: np.asarray(v) for k, v in jax.device_get(obs2).items()}
        active = np.asarray(F["valid"], bool).reshape(-1)
        alive1 = np.asarray(alive1).reshape(-1) > 0
        if hasattr(action, "_replace"):
            action = action._replace(physical_action_id=executed.reshape(np.shape(action.physical_action_id)))
        trn = Transition(o5, action, layout.split({k: v.reshape((N,) + v.shape[2:]) for k, v in obs2.items()}),
                         np.where(active, np.asarray(r).reshape(-1), 0.0).astype(np.float32),
                         active & ~alive1, (active & alive1) if t == T - 1 else np.zeros(N, bool), active)
        policy.observe(trn)
        hist = np.concatenate([hist[:, 1:], np.where(active, executed, -1)[:, None]], axis=1)
        ch.append(chosen.reshape(B, A))
        ex.append(executed.reshape(B, A))
        sup.append((m & active).reshape(B, A))
        if skills is not None:
            sk.append(skills.reshape(B, A, -1))
            st.append((started if started is not None else np.zeros_like(skills, bool)).reshape(B, A, -1))
        feats.append({k: np.asarray(v) for k, v in F.items()})
        state, obs, alive = s1, obs2, alive1
    meta = policy.finish()
    meta.update(intervention=None if intervention is None else intervention.describe(),
                mask=None if mask is None else np.asarray(mask).tolist(), episodes=E, T=T, mode=mode,
                set_id=ws.provenance.get("set_id"), n_worlds=len(ws))
    Fs = {k: np.stack([f[k] for f in feats]) for k in feats[0]}
    return Trace(np.stack(ch), np.stack(ex), np.stack(sup), np.stack(sk) if sk else None,
                 np.stack(st) if st else None, Fs, len(ws), E, T, A, meta)
