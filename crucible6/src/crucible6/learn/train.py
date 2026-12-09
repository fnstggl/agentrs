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


def _row(metrics: dict, i: int) -> dict:
    """Host-side row i of stacked metrics; episode means are None when no episode ended in that rollout."""
    row = {k: (np.asarray(v[i]).tolist() if k == "action_hist" else float(v[i])) for k, v in metrics.items()}
    if row.get("episodes", 1) == 0:
        for k in row:
            if k.startswith("ep_"):
                row[k] = None
    return row


def episode_stats(info, action, valid, reward, n_actions, axis_name=None):
    """Aggregate one rollout's info [T, B, A] into scalar means over ended episodes, the mean step reward over valid
    steps and an action histogram (sums are combined across devices first when `axis_name` is given)."""
    m = info["ep_done"].astype(F32)
    vf = valid.astype(F32)
    sums = {k: jnp.sum(v.astype(F32) * m) for k, v in info.items() if k.startswith("ep_") and k != "ep_done"}
    sums.update(episodes=jnp.sum(m), n_valid=jnp.sum(vf), n_steps=jnp.asarray(vf.size, F32),
                reward_sum=jnp.sum(reward * vf),
                action_hist=jnp.sum(jax.nn.one_hot(action, n_actions, dtype=F32) * vf[..., None], axis=(0, 1)))
    if axis_name is not None:
        sums = jax.lax.psum(sums, axis_name)
    cnt = sums["episodes"]
    out = {k: v / jnp.maximum(cnt, 1.0) for k, v in sums.items() if k.startswith("ep_")}
    out.update(episodes=cnt, valid_frac=sums["n_valid"] / sums["n_steps"], action_hist=sums["action_hist"],
               reward_mean=sums["reward_sum"] / jnp.maximum(sums["n_valid"], 1.0))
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


def shuffle_valid(reward, valid, key):
    """Permute the entries of reward [T, N] among the valid entries (random order from `key`); invalid entries keep
    their value (0 for agents that were not alive)."""
    shape = reward.shape
    r, v = reward.reshape(-1), valid.reshape(-1)
    n = r.shape[0]
    u = jax.random.uniform(key, (n,))
    src = jnp.argsort(jnp.where(v, u, 2.0 + u))                                   # valid entries first, shuffled
    pos = jnp.arange(n)
    dst = jnp.argsort(jnp.where(v, pos, n + pos))                                 # valid positions first, in order
    return jnp.zeros_like(r).at[dst].set(r[src]).reshape(shape)


class FusedTrainer:
    """`n_devices` > 1 runs one copy per XLA host device (pmap; start the process with
    XLA_FLAGS=--xla_force_host_platform_device_count=n): `fe` then describes ONE device's worlds, gradients are averaged
    across devices every minibatch and statistics are summed across devices, so a run with d devices x B/d worlds is
    the same algorithm as one device with B worlds (up to minibatch composition and advantage normalisation, which
    are per device)."""

    def __init__(self, fe: FunctionalEnv, learner, n_steps: int | None = None, chunk: int = 10, n_devices: int = 1,
                 shuffle_feedback: bool = False, info_sink_keys=None):
        """shuffle_feedback (L4 SHUF control, D6-71 (c)): before every update, the environment rewards of the rollout
        batch are permuted across agents and time, among the valid (alive) entries only, with a key drawn from the
        rollout RNG. The experience volume and optimiser history are unchanged; the contingency between an agent's
        action and its reward is destroyed. Off by default (no change to any other run).

        info_sink_keys (WS-LI evaluator stream; default None = the unchanged computation): keys of the environment's
        info (e.g. "ev", an env.vecenv step observer's record) whose per-step arrays every chunk also returns, stacked
        [chunk, n_steps, ...], in `self.last_side` after each chunk (evaluator side; never part of the batch the
        learner updates on). Single device only."""
        self.fe, self.L = fe, learner
        self.shuffle_feedback = bool(shuffle_feedback)
        self.info_sink_keys = tuple(info_sink_keys) if info_sink_keys else None
        self.last_side = None
        if self.info_sink_keys is not None and int(n_devices) > 1:
            raise NotImplementedError("info_sink_keys: single device only")
        self.n_steps = int(n_steps or learner.hp.n_steps)
        self.chunk = int(chunk)
        self.n_dev = int(n_devices)
        self.N = fe.n_worlds * fe.n_agents          # actors per device
        axis = "dev" if self.n_dev > 1 else None
        rollout = make_rollout(fe, learner, self.n_steps, keep_obs=True)
        L, N = learner, self.N

        def one_update(carry, _):
            params, opt_state, extra, urng, env_state, obs, first, hidden, key = carry
            h0 = hidden
            (env_state, obs, first, hidden, key), tr = rollout(params, (env_state, obs, first, hidden, key))
            fo = {kk: _flat(v, N) for kk, v in obs.items()}
            last_value = L.policy_value(params, hidden, fo, first)
            # batch["reward"] is the ENVIRONMENT signal only; a learner with intrinsic motivation computes its own
            # bonus inside update_ex (from the stored next observations) and logs it under separate keys
            batch = {k: tr[k] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
            if self.shuffle_feedback:
                batch["reward"] = shuffle_valid(batch["reward"], batch["valid"], jax.random.fold_in(key, 0x5F5F))
            batch["init_hidden"], batch["last_value"] = h0, last_value
            batch["last_grid"], batch["last_vec"] = fo["grid"], fo["vec"]
            params, opt_state, extra, urng, metrics = L.update_ex(params, opt_state, extra, batch, urng, axis_name=axis)
            metrics.update(episode_stats(tr["info"], tr["action"], tr["valid"], tr["reward"], fe.n_actions, axis))
            if self.info_sink_keys is not None:
                side = {k: tr["info"][k] for k in self.info_sink_keys}
                return (params, opt_state, extra, urng, env_state, obs, first, hidden, key), (metrics, side)
            return (params, opt_state, extra, urng, env_state, obs, first, hidden, key), metrics

        body = lambda carry: jax.lax.scan(one_update, carry, None, self.chunk)  # noqa: E731
        if self.n_dev > 1:
            self.devices = jax.devices()[: self.n_dev]
            if len(self.devices) < self.n_dev:
                raise RuntimeError(f"{self.n_dev} devices requested, {len(self.devices)} available (set XLA_FLAGS="
                                   f"--xla_force_host_platform_device_count={self.n_dev} before importing jax)")
            self._chunk = jax.pmap(body, axis_name="dev", devices=self.devices)
        else:
            self._chunk = jax.jit(body)

    def init_carry(self, ls, env_key, rollout_key):
        extra = self.L.init_extra(ls, self.N)
        if self.n_dev == 1:
            env_state, obs = self.fe.reset(env_key)
            first = jnp.ones((self.N,), bool)
            return (ls["params"], ls["opt_state"], extra, ls["rng"], env_state, obs, first,
                    self.L.initial_hidden(self.N), rollout_key)
        d = self.n_dev
        env_state, obs = jax.pmap(self.fe.reset, devices=self.devices)(jax.random.split(env_key, d))
        rep = lambda x: jnp.broadcast_to(x, (d,) + jnp.shape(x))  # noqa: E731  (pmap shards the leading axis)
        hidden = jnp.broadcast_to(self.L.initial_hidden(self.N), (d,) + self.L.initial_hidden(self.N).shape)
        return (jax.tree_util.tree_map(rep, ls["params"]), jax.tree_util.tree_map(rep, ls["opt_state"]),
                jax.tree_util.tree_map(rep, extra), jax.random.split(ls["rng"], d), env_state, obs,
                jnp.ones((d, self.N), bool), hidden, jax.random.split(rollout_key, d))

    def run(self, ls, n_updates: int, env_key, rollout_key, log=None, carry=None, ckpt_dir=None, ckpt_every: int = 1,
            meta: dict | None = None):
        """Train for n_updates (rounded up to a multiple of `chunk`). Returns (ls, carry, curve list).

        With `ckpt_dir` (crucible6.learn.checkpoint): resumes from the newest valid checkpoint there, if any (then
        n_updates is the TOTAL target and the returned curve includes the rows before the checkpoint), and saves an
        atomic checkpoint after every `ckpt_every` chunks and at the end."""
        from . import checkpoint
        carry = carry if carry is not None else self.init_carry(ls, env_key, rollout_key)
        curve, done = [], 0
        pool_sha = None
        if ckpt_dir is not None:
            pool_sha = checkpoint.pool_hash(carry)
            hit = checkpoint.load(ckpt_dir, carry)
            if hit is not None:
                carry, curve, done, _ = hit
                if log:
                    log({"resumed_from_update": done})
        steps_per_update = self.n_steps * self.N * self.n_dev
        n_chunks = -(-n_updates // self.chunk)
        start = done // self.chunk
        t0 = time.time() - (curve[-1]["wall_s"] if curve else 0.0)
        for c in range(start, n_chunks):
            carry, metrics = self._chunk(carry)
            if self.info_sink_keys is not None:
                metrics, side = metrics
                self.last_side = jax.device_get(side)
            metrics = jax.device_get(metrics)
            if self.n_dev > 1:                      # reduced across devices: identical on every device
                metrics = {k: v[0] for k, v in metrics.items()}
            for i in range(self.chunk):
                u = c * self.chunk + i + 1
                row = _row(metrics, i)
                row.update(update=u, agent_steps=u * steps_per_update, wall_s=time.time() - t0)
                curve.append(row)
            if log:
                log(curve[-1])
            if ckpt_dir is not None and ((c + 1 - start) % ckpt_every == 0 or c == n_chunks - 1):
                checkpoint.save(ckpt_dir, carry, curve, (c + 1) * self.chunk, meta, pool_sha=pool_sha)
        params, opt_state, extra, urng, hidden = carry[0], carry[1], carry[2], carry[3], carry[7]
        if self.n_dev > 1:
            first_dev = lambda x: x[0]  # noqa: E731
            params, opt_state = jax.tree_util.tree_map(first_dev, params), jax.tree_util.tree_map(first_dev, opt_state)
            extra = jax.tree_util.tree_map(first_dev, extra)
            urng, hidden = urng[0], jnp.reshape(hidden, (-1,) + hidden.shape[2:])
        ls = dict(ls, params=params, opt_state=opt_state, rng=urng, hidden=hidden,
                  n_updates=ls["n_updates"] + n_chunks * self.chunk)
        ls = self.L.store_extra(ls, extra)
        return ls, carry, curve


def rollout_metrics(fe: FunctionalEnv, learner, ls, n_rollouts: int, n_steps: int, env_key, key):
    """Training-time statistics of a non-learning policy over the same rollout schedule (controls)."""
    N = fe.n_worlds * fe.n_agents
    rollout = make_rollout(fe, learner, n_steps, keep_obs=False)
    params = learner.policy_params(ls)

    def one(carry, _):
        carry, tr = rollout(params, carry)
        return carry, episode_stats(tr["info"], tr["action"], tr["valid"], tr["reward"], fe.n_actions)

    env_state, obs = fe.reset(env_key)
    carry = (env_state, obs, jnp.ones((N,), bool), learner.initial_hidden(N), key)
    _, ms = jax.jit(lambda c: jax.lax.scan(one, c, None, n_rollouts))(carry)
    ms = jax.device_get(ms)
    return [_row(ms, i) for i in range(n_rollouts)]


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
        batch["last_grid"], batch["last_vec"] = fo["grid"], fo["vec"]
        ls, metrics = learner.update(ls, batch)
        metrics.update(update=u + 1, episodes=len(ep["ret"]),
                       ep_return=float(np.mean(ep["ret"])) if ep["ret"] else float("nan"),
                       ep_len=float(np.mean(ep["len"])) if ep["len"] else float("nan"),
                       reward_mean=float(batch["reward"][batch["valid"]].mean()) if bool(batch["valid"].any()) else 0.0)
        curve.append(metrics)
    return ls, curve
