"""v5 transitions and the learner / evaluator split of one environment step (contract v5 section 4).

    tr, ev = split_step(obs_t, action_t, obs_t1, reward, done, info, horizon_hit)
    # tr: Transition (learner path): o_t, a_t, o_t+1, declared_reward, terminated, truncated, active
    # ev: EvaluatorRecord (evaluator path only): the environment's info dict and the episode bookkeeping

What the learner path may carry is closed: LEARNER_BATCH_KEYS lists every key a packed training batch may hold
(the batch FusedTrainer builds today); `check_learner_batch` rejects anything else (e.g. any VecEnv info key).

Episode flags. VecEnv merges death and the horizon in `done` and auto-resets (the observation returned with done is
the first observation of the next episode in that slot, purejaxrl convention; the final observation of an ended
episode is not exposed by env v1). The harness splits `done` with the episode clock it owns:
    terminated = active & done & ~horizon_hit      (the agent died, or every agent of the world died)
    truncated  = active & done &  horizon_hit      (the world reached the experiment's horizon)
An agent that dies exactly on the horizon tick is reported as truncated (env v1 does not expose alive_next).
`active` (the agent was alive and acted) is the packing mask of a batch: inactive slots hold no transition, are never
counted as experience and never enter a loss.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

# keys a packed learner batch may carry (learn.train.FusedTrainer / train_python): observations, the learner's own
# outputs (logp, value, init_hidden, last_value), the declared reward and the episode / packing flags
LEARNER_BATCH_KEYS = frozenset({"grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid",
                                "init_hidden", "last_value", "last_grid", "last_vec", "utter", "terminated",
                                "truncated"})
# keys of the environment's info dict (crucible6.env.vecenv): evaluator side only. `valid` is the one info entry the
# learner path receives, re-labelled as the `active` packing mask (it is the agent's own aliveness, not world state)
EVALUATOR_INFO_KEYS = frozenset({"ep_done", "ep_return", "ep_len", "ep_energy_net", "ep_energy_in", "ep_react_ok",
                                 "ep_chem_net", "world_done", "chem_step", "born", "heard_count", "sent", "reach",
                                 "trial_done", "trial_episode", "ev"})


class Transition(NamedTuple):
    """One batched v5 transition (leading actor axes). Fields as in Part III section 3 plus the `active` mask."""
    observation_t: Any            # packed {"grid", "vec"} or env.observation.Observation
    action_t: Any                 # env.capabilities.Action
    observation_t_plus_1: Any     # packed or Observation (after auto-reset where done)
    declared_reward: Any          # f32[...]: the experiment's declared signal mode only (env.signals)
    terminated: Any               # bool[...]
    truncated: Any                # bool[...]
    active: Any                   # bool[...]: the slot holds a real transition (agent alive when it acted)


class EvaluatorRecord(NamedTuple):
    """Evaluator-side record of the same step: never passed to a learner."""
    info: dict
    horizon_hit: Any


class LearnerPathViolation(ValueError):
    pass


def episode_flags(done, active, horizon_hit):
    """(terminated, truncated) per actor from done / active [..., A] and the world clock's horizon_hit [..., ] (or
    broadcastable)."""
    done = np.asarray(done, bool)
    active = np.asarray(active, bool)
    hh = np.asarray(horizon_hit, bool)
    if hh.ndim == done.ndim - 1:
        hh = hh[..., None]
    end = active & done
    return end & ~hh, end & hh


def split_step(obs_t, action_t, obs_t1, reward, done, info: dict, horizon_hit) -> tuple[Transition, EvaluatorRecord]:
    """The learner's Transition and the evaluator's record of one VecEnv step (object path)."""
    active = np.asarray(info["valid"], bool)
    term, trunc = episode_flags(done, active, horizon_hit)
    r = np.where(active, np.asarray(reward, np.float32), np.float32(0.0))
    tr = Transition(obs_t, action_t, obs_t1, r, term, trunc, active)
    return tr, EvaluatorRecord(dict(info), np.asarray(horizon_hit, bool))


def check_learner_batch(batch: dict) -> None:
    """Raise LearnerPathViolation if a packed learner batch carries any key outside LEARNER_BATCH_KEYS."""
    extra = set(batch) - LEARNER_BATCH_KEYS
    if extra:
        raise LearnerPathViolation(f"keys not allowed on the learner path: {sorted(extra)}")


class EpisodeClock:
    """The harness's per-world tick counter (mirrors VecEnv's own `t`: 0 at a world's reset, +1 per step, back to 0
    where info['world_done']), used only to split done into terminated / truncated."""

    def __init__(self, n_worlds: int, horizon: int):
        self.t = np.zeros((int(n_worlds),), np.int64)
        self.horizon = int(horizon)

    def step(self, world_done) -> np.ndarray:
        """Call once per env step with that step's info['world_done']; returns horizon_hit of the step."""
        hh = (self.t + 1) >= self.horizon
        self.t = np.where(np.asarray(world_done, bool), 0, self.t + 1)
        return hh


# ================================================================================ evaluator-side event stream
# NAMES ONLY (the stream is computed world-side by env.vecenv `evaluator_events=...` and written by
# benchmarks.evaluator_stream; neither is imported by crucible6.learners). Lead request for WS-DX / WS-FAM
# (2026-12-08). EV_REC_KEYS / EV_WORLD_KEYS are the names, functions and dtypes of the WS-DX rollout engine
# (crucible6.discovery.rollout REC_KEYS without obs_proj, WORLD_KEYS); the *_EXTRA keys add the remaining physical
# provenance of a tick (deaths, per-agent carried-matter change, external energy / matter flows of the world).
EV_REC_KEYS = ("actions", "valid", "ok", "credited", "r_star", "react_tried", "denergy", "energy", "pos", "dir",
               "carry_units")                                    # [T, B, A] (pos [T, B, A, 2]); pre-tick state
EV_REC_EXTRA_KEYS = ("died", "dcarry")                          # [T, B, A], [T, B, A, K] (carry change this tick)
EV_WORLD_KEYS = ("rx_cell", "rx_agent")                          # [T, B, R] (jaxb-padded R)
EV_WORLD_EXTRA_KEYS = ("energy_in", "energy_out", "atoms_in")    # [T, B], [T, B], [T, B, n_elements]
EV_SLOT_KEYS = ("slot_world", "tick")                            # [T, B]: pool world held by the slot, world tick
EV_DISC_WORLD_KEYS = ("disc_trigger", "disc_observed", "disc_stage")   # [T, B] (mechanism detector, optional)
EV_DISC_REC_KEYS = ("disc_agents",)                              # [T, B, A] (per-agent attribution, optional)
EV_DISC_KEYS = EV_DISC_WORLD_KEYS + EV_DISC_REC_KEYS
EV_KEYS = EV_REC_KEYS + EV_REC_EXTRA_KEYS + EV_WORLD_KEYS + EV_WORLD_EXTRA_KEYS + EV_SLOT_KEYS + EV_DISC_KEYS
EVENT_STREAM_SCHEMA = "crucible6/evaluator-stream/v1"
