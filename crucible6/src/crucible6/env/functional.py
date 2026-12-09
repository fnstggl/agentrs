"""Pure-function form of a vectorised multi-agent episode environment (what jitted trainers scan over).

    fe = FunctionalEnv(...)
    env_state, obs = fe.reset(key)
    env_state, obs, reward, done, info = fe.step(env_state, actions)      # actions int32[B, A]
    env_state, obs, reward, done, info = fe.step(env_state, actions, utter)   # v3 parallel channel: utter[B, A, Bw]

Shapes: obs {"grid": f32[B, A, V, V, C], "vec": f32[B, A, D]}, reward f32[B, A], done bool[B, A]. Every agent slot is
an independent actor. `done[b, a]` is True on the step that ends agent a's episode (death or horizon) and for every
slot of a world that resets on this step; the obs returned with it is the first observation of the next episode
(auto-reset, purejaxrl style). `info` holds fixed-shape arrays:

* `valid` bool[B, A]: the agent was alive when it acted (steps of agents that died earlier are not experience and
  are masked out of learning and metrics);
* `ep_done` bool[B, A]: a valid agent's episode ended on this step; then `ep_return` (sum of the declared signal),
  `ep_len` (ticks acted) and environment-specific `ep_*` statistics hold that episode's totals;
* `world_done` bool[B]: the world reset on this step.

`VecEnv.functional()` (crucible6.env.vecenv) and the toy tasks in crucible6.learn.toy implement this protocol.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple


class FunctionalEnv(NamedTuple):
    n_worlds: int
    n_agents: int
    n_actions: int
    obs_shapes: dict
    reset: Callable[[Any], tuple]
    step: Callable[[Any, Any], tuple]
    horizon: int = 0
    info_keys: tuple = ("valid", "ep_done", "ep_return", "ep_len", "world_done")
    utter_bandwidth: int = 0          # v3 parallel channel: step(env_state, actions, utter[B, A, Bw]) (contract v3 6)
    n_symbols: int = 0                # utterance symbols 1..n_symbols (0 = silent)
    trial_episodes: int = 1           # k-episode same-world trials (env.vecenv; info trial_done / trial_episode)
    evaluator_events: bool = False    # info["ev"] present (an injected step observer, env.vecenv); never a learner input


class ObjectEnv:
    """Object API (`reset(key) -> obs`, `step(actions) -> obs, reward, done, info`) over a FunctionalEnv, with the
    step jitted; arrays are returned as numpy. VecEnv(backend="jax") is this adapter over the world's FunctionalEnv."""

    def __init__(self, fe: FunctionalEnv):
        import jax
        self.fe = fe
        self.n_worlds, self.n_agents, self.n_actions = fe.n_worlds, fe.n_agents, fe.n_actions
        self.obs_shapes, self.horizon = fe.obs_shapes, fe.horizon
        self.trial_episodes = int(getattr(fe, "trial_episodes", 1) or 1)
        self.evaluator_events = bool(getattr(fe, "evaluator_events", False))
        self._reset = jax.jit(fe.reset)
        self._step = jax.jit(fe.step)
        self.env_state = None

    def reset(self, key):
        import jax
        self.env_state, obs = self._reset(key)
        return jax.device_get(obs)

    def step(self, actions, utter=None):
        import jax
        import jax.numpy as jnp
        args = (self.env_state, jnp.asarray(actions, jnp.int32))
        if utter is not None:
            args += (jnp.asarray(utter, jnp.int32),)
        self.env_state, obs, r, done, info = self._step(*args)
        return jax.device_get((obs, r, done, info))
