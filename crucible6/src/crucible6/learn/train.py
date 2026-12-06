"""Training and evaluation loops over a FunctionalEnv (jitted, purejaxrl style) or a VecEnv object (Python loop).

* `FusedTrainer(fe, learner)`: rollout (lax.scan over `n_steps` env steps, every agent slot an actor) + PPO update,
  `chunk` updates per jitted call; returns per-update metrics (losses, episode statistics, action histogram).
* `rollout_metrics(fe, learner)`: the same rollouts without updates (controls' training-time curves).
* `make_evaluator(fe_eval, learner, n_steps)`: per-world, per-agent statistics of the FIRST episode of every world
  slot (each eval world slot holds one sealed evaluation world), for one policy key.
* `train_python(E, learner, ls, n_updates, key)`: the contract-level path (`E.reset/step`, `L.act/update`) for
  non-jittable backends (reference backend), used to validate plumbing on small budgets.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from ..env.functional import FunctionalEnv

F32 = jnp.float32


def _flat(x, n):
    return jnp.reshape(x, (n,) + x.shape[2:])


def episode_stats(info, action, valid, n_actions):
    """Aggregate one rollout's info [T, B, A] into scalar means over ended episodes + an action histogram."""
    m = info["ep_done"].astype(F32)
    cnt = jnp.sum(m)
    out = {"episodes": cnt}
    for k, v in info.items():
        if k.startswith("ep_") and k != "ep_done":
            out[k] = jnp.sum(v.astype(F32) * m) / jnp.maximum(cnt, 1.0)
    vf = valid.astype(F32)
    out["valid_frac"] = jnp.mean(vf)
    out["action_hist"] = jnp.sum(jax.nn.one_hot(action, n_actions, dtype=F32) * vf[..., None], axis=(0, 1))
    return out


def make_rollout(fe: FunctionalEnv, learner, n_steps: int, keep_obs: bool = True):
    B, A = fe.n_worlds, fe.n_agents
    N = B * A

    def rollout(params, carry):
        def env_step(c, _):
            env_state, obs, first, hidden, key = c
            key, k = jax.random.split(key)
            fo = {kk: _flat(v, N) for kk, v in obs.items()}
            hidden2, action, logp, value = learner.policy_step(params, hidden, fo, first, k)
            env_state, obs2, r, done, info = fe.step(env_state, jnp.reshape(action, (B, A)))
            tr = {"first": first, "action": action, "logp": logp, "value": value, "reward": _flat(r, N).astype(F32),
                  "done": _flat(done, N), "valid": _flat(info["valid"], N), "info": info}
            if keep_obs:
                tr["grid"], tr["vec"] = fo["grid"], fo["vec"]
            return (env_state, obs2, _flat(done, N), hidden2, key), tr

        return jax.lax.scan(env_step, carry, None, n_steps)

    return rollout


class FusedTrainer:
    def __init__(self, fe: FunctionalEnv, learner, n_steps: int | None = None, chunk: int = 10):
        self.fe, self.L = fe, learner
        self.n_steps = int(n_steps or learner.hp.n_steps)
        self.chunk = int(chunk)
        self.N = fe.n_worlds * fe.n_agents
        rollout = make_rollout(fe, learner, self.n_steps, keep_obs=True)
        L, N = learner, self.N

        def one_update(carry, _):
            params, opt_state, urng, env_state, obs, first, hidden, key = carry
            h0 = hidden
            (env_state, obs, first, hidden, key), tr = rollout(params, (env_state, obs, first, hidden, key))
            fo = {kk: _flat(v, N) for kk, v in obs.items()}
            last_value = L.policy_value(params, hidden, fo, first)
            batch = {k: tr[k] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
            batch["init_hidden"], batch["last_value"] = h0, last_value
            params, opt_state, urng, metrics = L.update_pure(params, opt_state, batch, urng)
            metrics.update(episode_stats(tr["info"], tr["action"], tr["valid"], fe.n_actions))
            metrics["reward_mean"] = jnp.sum(tr["reward"] * tr["valid"]) / jnp.maximum(jnp.sum(tr["valid"]), 1)
            return (params, opt_state, urng, env_state, obs, first, hidden, key), metrics

        self._chunk = jax.jit(lambda carry: jax.lax.scan(one_update, carry, None, self.chunk))

    def init_carry(self, ls, env_key, rollout_key):
        env_state, obs = self.fe.reset(env_key)
        first = jnp.ones((self.N,), bool)
        return (ls["params"], ls["opt_state"], ls["rng"], env_state, obs, first, self.L.initial_hidden(self.N),
                rollout_key)

    def run(self, ls, n_updates: int, env_key, rollout_key, log=None, carry=None):
        """Train for n_updates (rounded up to a multiple of `chunk`). Returns (ls, carry, curve list)."""
        carry = carry if carry is not None else self.init_carry(ls, env_key, rollout_key)
        curve = []
        steps_per_update = self.n_steps * self.N
        n_chunks = -(-n_updates // self.chunk)
        t0 = time.time()
        for c in range(n_chunks):
            carry, metrics = self._chunk(carry)
            metrics = jax.device_get(metrics)
            for i in range(self.chunk):
                u = c * self.chunk + i + 1
                row = {k: (np.asarray(v[i]).tolist() if k == "action_hist" else float(v[i])) for k, v in metrics.items()}
                row.update(update=u, agent_steps=u * steps_per_update, wall_s=time.time() - t0)
                curve.append(row)
            if log:
                log(curve[-1])
        params, opt_state, urng = carry[0], carry[1], carry[2]
        ls = dict(ls, params=params, opt_state=opt_state, rng=urng, hidden=carry[6],
                  n_updates=ls["n_updates"] + n_chunks * self.chunk)
        return ls, carry, curve


def rollout_metrics(fe: FunctionalEnv, learner, ls, n_rollouts: int, n_steps: int, env_key, key):
    """Training-time statistics of a non-learning policy over the same rollout schedule (controls)."""
    N = fe.n_worlds * fe.n_agents
    rollout = make_rollout(fe, learner, n_steps, keep_obs=False)
    params = learner.policy_params(ls)

    def one(carry, _):
        carry, tr = rollout(params, carry)
        m = episode_stats(tr["info"], tr["action"], tr["valid"], fe.n_actions)
        m["reward_mean"] = jnp.sum(tr["reward"] * tr["valid"]) / jnp.maximum(jnp.sum(tr["valid"]), 1)
        return carry, m

    env_state, obs = fe.reset(env_key)
    carry = (env_state, obs, jnp.ones((N,), bool), learner.initial_hidden(N), key)
    _, ms = jax.jit(lambda c: jax.lax.scan(one, c, None, n_rollouts))(carry)
    ms = jax.device_get(ms)
    return [{k: (np.asarray(v[i]).tolist() if k == "action_hist" else float(v[i])) for k, v in ms.items()}
            for i in range(n_rollouts)]


def make_evaluator(fe: FunctionalEnv, learner, n_steps: int | None = None):
    """jit(params, env_key, key) -> dict of [B, A] first-episode statistics (+ "recorded" mask)."""
    n_steps = int(n_steps or fe.horizon)
    N, B, A = fe.n_worlds * fe.n_agents, fe.n_worlds, fe.n_agents
    rollout = make_rollout(fe, learner, n_steps, keep_obs=False)

    def run(params, env_key, key):
        env_state, obs = fe.reset(env_key)
        carry = (env_state, obs, jnp.ones((N,), bool), learner.initial_hidden(N), key)
        _, tr = rollout(params, carry)
        info = tr["info"]
        ended = info["ep_done"]                                         # [T, B, A]
        seen = jnp.cumsum(ended.astype(jnp.int32), axis=0)
        firsts = ended & (seen == 1)                                    # the first episode end of each slot
        out = {k: jnp.sum(jnp.where(firsts, v.astype(F32), 0.0), axis=0)
               for k, v in info.items() if k.startswith("ep_") and k != "ep_done"}
        out["recorded"] = jnp.any(firsts, axis=0)
        act = jnp.reshape(tr["action"], (n_steps, B, A))
        valid = jnp.reshape(tr["valid"], (n_steps, B, A)) & (seen - ended.astype(jnp.int32) == 0)
        out["action_hist"] = jnp.sum(jax.nn.one_hot(act, fe.n_actions, dtype=F32) * valid[..., None], axis=(0, 1, 2))
        return out

    return jax.jit(run)


def train_python(E, learner, ls, n_updates: int, key, n_steps: int | None = None):
    """Contract-level training loop: E.reset/E.step (any backend) and learner.act/update. Returns ls, curve."""
    n_steps = int(n_steps or learner.hp.n_steps)
    key, k = jax.random.split(key)
    obs = E.reset(k)
    B, A = E.n_worlds, E.n_agents
    N = B * A
    first = np.ones((N,), bool)
    ls = dict(ls, hidden=learner.initial_hidden(N))
    curve = []
    for u in range(n_updates):
        h0 = ls["hidden"]
        cols = {k: [] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
        ep = {"ret": [], "len": []}
        for _ in range(n_steps):
            key, k = jax.random.split(key)
            a, ls = learner.act(ls, obs, k, first=first)
            obs2, r, done, info = E.step(np.asarray(a).reshape(B, A))
            cols["grid"].append(np.asarray(obs["grid"]).reshape((N,) + learner.obs_shapes["grid"]))
            cols["vec"].append(np.asarray(obs["vec"]).reshape((N,) + learner.obs_shapes["vec"]))
            cols["first"].append(first)
            cols["action"].append(np.asarray(a).reshape(N))
            cols["logp"].append(np.asarray(ls["last_logp"]))
            cols["value"].append(np.asarray(ls["last_value"]))
            cols["reward"].append(np.asarray(r, np.float32).reshape(N))
            cols["done"].append(np.asarray(done).reshape(N))
            cols["valid"].append(np.asarray(info["valid"]).reshape(N))
            m = np.asarray(info["ep_done"])
            ep["ret"] += list(np.asarray(info["ep_return"])[m])
            ep["len"] += list(np.asarray(info["ep_len"])[m])
            first = np.asarray(done).reshape(N)
            obs = obs2
        batch = {k: jnp.asarray(np.stack(v)) for k, v in cols.items()}
        fo = {k: jnp.asarray(np.asarray(obs[k]).reshape((N,) + learner.obs_shapes[k])) for k in ("grid", "vec")}
        batch["init_hidden"] = h0
        batch["last_value"] = learner.policy_value(learner.policy_params(ls), ls["hidden"], fo, jnp.asarray(first))
        ls, metrics = learner.update(ls, batch)
        metrics.update(update=u + 1, episodes=len(ep["ret"]),
                       ep_return=float(np.mean(ep["ret"])) if ep["ret"] else float("nan"),
                       ep_len=float(np.mean(ep["len"])) if ep["len"] else float("nan"),
                       reward_mean=float(batch["reward"][batch["valid"]].mean()) if bool(batch["valid"].any()) else 0.0)
        curve.append(metrics)
    return ls, curve
