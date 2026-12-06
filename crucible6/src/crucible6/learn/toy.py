"""Toy multi-agent tasks in the FunctionalEnv protocol (crucible6.env.functional), for testing learners only.

* `bandit(memory=False)`: every step each agent sees a cue (one-hot in `vec`) and is rewarded 1 for the action equal
  to the cue (a contextual bandit; a learner should approach reward 1 per step, random gets 1/n_actions).
* `bandit(memory=True)`: the cue is shown only on the first step of an episode; on the last step a query flag is set
  and the action equal to the remembered cue is rewarded 1 (needs the recurrent core).
Episodes last `ep_len` steps; all agents of a world end together. Not a Crucible world; never used as evidence.
"""
from __future__ import annotations

import jax
import numpy as np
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


class UtterBandit:
    """Toy task for factorised (action, utterance) learners, object API like VecEnv v3 (testing only; not a world):
    every step each agent sees a cue c (one-hot in vec) and gets 0.5 for action == c plus 0.5 for utterance position
    0 == c + 1. Episodes last ep_len steps; all agents of a world end together."""

    def __init__(self, n_worlds=4, n_agents=3, n_actions=4, n_symbols=4, bandwidth=2, ep_len=8, seed=0):
        self.n_worlds, self.n_agents, self.n_actions = n_worlds, n_agents, n_actions
        self.n_symbols, self.utter_bandwidth, self.ep_len = n_symbols, bandwidth, ep_len
        self.obs_shapes = {"grid": (3, 3, 1), "vec": (n_actions,)}
        self.g = np.random.default_rng(seed)

    def _obs(self):
        B, A = self.n_worlds, self.n_agents
        return {"grid": np.zeros((B, A, 3, 3, 1), np.float32),
                "vec": np.eye(self.n_actions, dtype=np.float32)[self.cue]}

    def reset(self, key=None):
        self.t = 0
        self.cue = self.g.integers(0, min(self.n_actions, self.n_symbols), (self.n_worlds, self.n_agents))
        self.ret = np.zeros((self.n_worlds, self.n_agents), np.float32)
        return self._obs()

    def step(self, actions, utter):
        r = 0.5 * (np.asarray(actions) == self.cue) + 0.5 * (np.asarray(utter)[..., 0] == self.cue + 1)
        r = r.astype(np.float32)
        self.ret += r
        self.t += 1
        end = self.t >= self.ep_len
        done = np.full((self.n_worlds, self.n_agents), end)
        info = {"valid": np.ones_like(done), "ep_done": done.copy(), "ep_return": self.ret.copy(),
                "world_done": np.full(self.n_worlds, end)}
        if end:
            self.t = 0
            self.ret[:] = 0
        self.cue = self.g.integers(0, min(self.n_actions, self.n_symbols), (self.n_worlds, self.n_agents))
        return self._obs(), r, done, info


def utter_bandit(n_worlds: int = 4, n_agents: int = 3, n_actions: int = 4, n_symbols: int = 4, bandwidth: int = 2,
                 ep_len: int = 8) -> FunctionalEnv:
    """UtterBandit in the FunctionalEnv protocol (step(env_state, actions, utter)), for the fused population trainer:
    a fresh cue per agent and step (one-hot in vec); reward 0.5 for action == cue plus 0.5 for utterance position 0
    == cue + 1; all agents of a world end together after ep_len steps."""
    import jax
    import jax.numpy as jnp
    B, A = int(n_worlds), int(n_agents)
    nc = min(n_actions, n_symbols)

    def observe(cue):
        return {"grid": jnp.zeros((B, A, 3, 3, 1), jnp.float32), "vec": jax.nn.one_hot(cue, n_actions, dtype=jnp.float32)}

    def reset(key):
        k1, k2 = jax.random.split(key)
        cue = jax.random.randint(k1, (B, A), 0, nc)
        return {"cue": cue, "t": jnp.zeros((), jnp.int32), "key": k2, "ret": jnp.zeros((B, A), jnp.float32)}, observe(cue)

    def step(st, actions, utter):
        cue = st["cue"]
        r = 0.5 * (actions == cue) + 0.5 * (utter[..., 0] == cue + 1)
        r = r.astype(jnp.float32)
        ret, t = st["ret"] + r, st["t"] + 1
        end = t >= ep_len
        done = jnp.full((B, A), end)
        info = {"valid": jnp.ones((B, A), bool), "ep_done": done, "ep_return": ret, "ep_len": jnp.full((B, A), t),
                "world_done": jnp.full((B,), end)}
        key, k = jax.random.split(st["key"])
        cue2 = jax.random.randint(k, (B, A), 0, nc)
        st2 = {"cue": cue2, "t": jnp.where(end, 0, t), "key": key, "ret": jnp.where(end, 0.0, ret)}
        return st2, observe(cue2), r, done, info

    return FunctionalEnv(n_worlds=B, n_agents=A, n_actions=int(n_actions),
                         obs_shapes={"grid": (3, 3, 1), "vec": (int(n_actions),)}, reset=reset, step=step,
                         horizon=int(ep_len), utter_bandwidth=int(bandwidth), n_symbols=int(n_symbols))


def echo_world(n_worlds: int = 4, n_agents: int = 2, n_actions: int = 4, ep_len: int = 8) -> FunctionalEnv:
    """Toy for prediction heads (testing only; not a world): each agent's 3x3x1 grid shows its own LAST action in
    two cells - (1, 1) = 1.0 iff it was action 1, (0, 0) = 0.5 iff it was action 2 - and the vector is constant. The
    observation after a planned action is therefore a known function of that action. Reward 0; utter bandwidth 1
    over 2 symbols (ignored)."""
    import jax
    import jax.numpy as jnp
    B, A = int(n_worlds), int(n_agents)

    def observe(last):
        g = jnp.zeros((B, A, 3, 3, 1), jnp.float32)
        g = g.at[:, :, 1, 1, 0].set((last == 1).astype(jnp.float32))
        g = g.at[:, :, 0, 0, 0].set(0.5 * (last == 2).astype(jnp.float32))
        return {"grid": g, "vec": jnp.ones((B, A, 2), jnp.float32)}

    def reset(key):
        last = jnp.zeros((B, A), jnp.int32)
        return {"last": last, "t": jnp.zeros((), jnp.int32)}, observe(last)

    def step(st, actions, utter):
        t = st["t"] + 1
        end = t >= ep_len
        last = jnp.where(end, 0, actions.astype(jnp.int32))
        done = jnp.full((B, A), end)
        info = {"valid": jnp.ones((B, A), bool), "ep_done": done, "ep_return": jnp.zeros((B, A)),
                "ep_len": jnp.full((B, A), t), "world_done": jnp.full((B,), end)}
        return {"last": last, "t": jnp.where(end, 0, t)}, observe(last), jnp.zeros((B, A), jnp.float32), done, info

    return FunctionalEnv(n_worlds=B, n_agents=A, n_actions=int(n_actions), obs_shapes={"grid": (3, 3, 1), "vec": (2,)},
                         reset=reset, step=step, horizon=int(ep_len), utter_bandwidth=1, n_symbols=2)
