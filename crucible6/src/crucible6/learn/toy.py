"""Toy multi-agent tasks in the FunctionalEnv protocol (crucible6.env.functional), for testing learners only.

* `bandit(memory=False)`: every step each agent sees a cue (one-hot in `vec`) and is rewarded 1 for the action equal
  to the cue (a contextual bandit; a learner should approach reward 1 per step, random gets 1/n_actions).
* `bandit(memory=True)`: the cue is shown only on the first step of an episode; on the last step a query flag is set
  and the action equal to the remembered cue is rewarded 1 (needs the recurrent core).
Episodes last `ep_len` steps; all agents of a world end together. Not a Crucible world; never used as evidence.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..env.functional import FunctionalEnv


def bandit(n_worlds: int = 16, n_agents: int = 2, n_actions: int = 4, ep_len: int = 8, memory: bool = False,
           view: int = 3) -> FunctionalEnv:
    B, A = n_worlds, n_agents
    D = n_actions + 1

    def observe(st):
        show = jnp.logical_or(jnp.logical_not(memory), st["t"] == 0)[:, None, None]
        cue = jax.nn.one_hot(st["cue"], n_actions, dtype=jnp.float32) * show
        query = jnp.broadcast_to((jnp.logical_and(memory, st["t"] == ep_len - 1))[:, None, None], (B, A, 1))
        return {"grid": jnp.zeros((B, A, view, view, 1), jnp.float32),
                "vec": jnp.concatenate([cue, query.astype(jnp.float32)], -1)}

    def reset(key):
        key, k = jax.random.split(key)
        st = {"t": jnp.zeros((B,), jnp.int32), "cue": jax.random.randint(k, (B, A), 0, n_actions, jnp.int32),
              "key": key, "ret": jnp.zeros((B, A), jnp.float32)}
        return st, observe(st)

    def step(st, actions):
        correct = (actions == st["cue"]).astype(jnp.float32)
        last = st["t"] == ep_len - 1
        reward = correct * last[:, None] if memory else correct
        ret = st["ret"] + reward
        world_done = last
        done = jnp.broadcast_to(world_done[:, None], (B, A))
        key, k = jax.random.split(st["key"])
        fresh = jax.random.randint(k, (B, A), 0, n_actions, jnp.int32)
        cue = jnp.where(world_done[:, None], fresh, st["cue"]) if memory else fresh
        info = {"valid": jnp.ones((B, A), bool), "ep_done": done, "ep_return": ret,
                "ep_len": jnp.full((B, A), ep_len, jnp.int32), "world_done": world_done}
        st = {"t": jnp.where(world_done, 0, st["t"] + 1), "cue": cue, "key": key,
              "ret": jnp.where(done, 0.0, ret)}
        return st, observe(st), reward, done, info

    return FunctionalEnv(n_worlds=B, n_agents=A, n_actions=n_actions,
                         obs_shapes={"grid": (view, view, 1), "vec": (D,)}, reset=reset, step=step, horizon=ep_len)
