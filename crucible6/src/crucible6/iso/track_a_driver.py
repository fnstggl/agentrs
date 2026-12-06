"""The Track A training driver of the isolation equivalence demo (acceptance E11.C12).

Copied into the Track A learner bundle as ``c6learner/drive.py`` (`crucible6.iso.bundle`): the learner's own code,
next to verbatim copies of crucible6.learn's PPO modules. The same file runs in both arms of the demo:

* isolated: in the jailed learner process, `env` = crucible6_client.RemoteVecEnv (the simulator process holds the
  world);
* in-process: in one unjailed process, `env` = `crucible6.iso.bundle.LocalEnv` around a crucible6.env.VecEnv, with
  the same world seeds, reset key and wire casting.

`run` is `crucible6.learn.train.train_python` restated against the RemoteVecEnv surface (``reset()`` without a key:
the simulator chooses the worlds; ``step`` -> obs, reward, done, {"valid"}), with every step's observations, actions,
rewards, done and valid flags hashed into a per-step digest list, per-update metrics, and the final parameter and
optimizer-state hashes.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np


def _tree_digest(tree) -> str:
    import jax
    h = hashlib.sha256()
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    h.update(str(treedef).encode())
    for x in leaves:
        a = np.asarray(x)
        h.update(a.dtype.str.encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run(env, seed: int = 0, n_updates: int = 2, hp: dict | None = None) -> dict:
    import jax
    import jax.numpy as jnp
    from .learn import PPOHParams, PPORNN

    spec = env.spec
    B, A = spec.n_worlds, spec.n_agents
    N = B * A
    learner = PPORNN(spec, int(seed), hp=PPOHParams(**dict(hp or {})), n_actors=N)
    ls = learner.init()
    n_steps = int(learner.hp.n_steps)
    key = jax.random.PRNGKey(int(seed) + 1)
    digests, curve, update_wall = [], [], []
    t_env = 0.0
    t0 = time.perf_counter()
    obs = env.reset()
    first = np.ones((N,), bool)
    ls = dict(ls, hidden=learner.initial_hidden(N))
    for u in range(int(n_updates)):
        tu = time.perf_counter()
        h0 = ls["hidden"]
        cols = {k: [] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
        for _ in range(n_steps):
            key, k = jax.random.split(key)
            a, ls = learner.act(ls, obs, k, first=first)
            acts = np.asarray(a, np.int32).reshape(B, A)
            te = time.perf_counter()
            obs2, r, done, info = env.step(acts)
            t_env += time.perf_counter() - te
            r = np.asarray(r, np.float32).reshape(N)
            done_f, valid = np.asarray(done, bool).reshape(N), np.asarray(info["valid"], bool).reshape(N)
            h = hashlib.sha256()
            for x in (obs["grid"], obs["vec"], acts, r, done_f, valid):
                x = np.ascontiguousarray(x)
                h.update(x.dtype.str.encode() + str(x.shape).encode() + x.tobytes())
            digests.append(h.hexdigest()[:32])
            cols["grid"].append(np.asarray(obs["grid"]).reshape((N,) + learner.obs_shapes["grid"]))
            cols["vec"].append(np.asarray(obs["vec"]).reshape((N,) + learner.obs_shapes["vec"]))
            cols["first"].append(first)
            cols["action"].append(acts.reshape(N))
            cols["logp"].append(np.asarray(ls["last_logp"]))
            cols["value"].append(np.asarray(ls["last_value"]))
            cols["reward"].append(r)
            cols["done"].append(done_f)
            cols["valid"].append(valid)
            first = done_f
            obs = obs2
        batch = {k: jnp.asarray(np.stack(v)) for k, v in cols.items()}
        fo = {k: jnp.asarray(np.asarray(obs[k]).reshape((N,) + learner.obs_shapes[k])) for k in ("grid", "vec")}
        batch["init_hidden"] = h0
        batch["last_value"] = learner.policy_value(learner.policy_params(ls), ls["hidden"], fo, jnp.asarray(first))
        ls, metrics = learner.update(ls, batch)
        row = {k: float(np.asarray(v)) for k, v in metrics.items() if np.ndim(v) == 0}
        row.update(update=u + 1, reward_sum=float(batch["reward"].sum()), valid_steps=int(batch["valid"].sum()))
        curve.append(row)
        update_wall.append(time.perf_counter() - tu)
    wall = time.perf_counter() - t0
    steps = int(n_updates) * n_steps * N
    return {"trace_sha256": hashlib.sha256("".join(digests).encode()).hexdigest(), "step_digests": digests,
            "curve": curve, "params_sha256": _tree_digest(ls["params"]), "opt_sha256": _tree_digest(ls["opt_state"]),
            "agent_steps": steps, "wall_s": wall, "env_s": t_env, "agent_steps_per_s": steps / wall if wall else None,
            "update_wall_s": update_wall,
            "steady_agent_steps_per_s": (n_steps * N * (len(update_wall) - 1) / sum(update_wall[1:])
                                         if len(update_wall) > 1 else None),
            "param_count": int(learner.param_count()), "n_worlds": B, "n_agents": A, "n_steps": n_steps}
