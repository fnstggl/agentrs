"""L1-A2 evaluation harness: the L1 episode pipeline (crucible6.env.vecenv) plus exact per-agent REACT attribution.

* `make_functional(cfg, pool, mode, horizon)`: wraps `crucible6.env.vecenv.make_functional` UNCHANGED (sequential
  order, one sealed world per slot) and adds per-agent episode accumulators (`l1a2.ACC_KEYS`, per-reaction counts)
  as extra `info` entries, plus running attribution checks against the world's own outcome. Every original info
  entry (ep_len, ep_energy_in, ep_energy_net, ep_return, ep_react_ok, ...) is passed through untouched.
* `make_scorer(fe, learner)`: jit(params, key) -> first-episode statistics of every agent slot, captured in the scan
  carry: {ep_*: [B, A], ep_rx_counts: [B, A, R], recorded: [B, A], action_hist: [n_actions], checks: {...}}.
* `RefHarness(cfg, pool, ...)`: the same accumulators over the reference backend (VecEnv backend="ref"), used by the
  tests (jax == ref) and by privileged Track D controllers that act from the full state in Python.
"""
from __future__ import annotations

import numpy as np

from .. import schema
from ..config import WorldConfig
from ..env.functional import FunctionalEnv
from . import l1a2 as P


def make_functional(cfg: WorldConfig, pool, mode: str = P.MODE, horizon: int = P.HORIZON) -> FunctionalEnv:
    from ..env.vecenv import make_functional as base_functional    # imports jaxb (x64 on)
    import jax.numpy as jnp

    B, A = len(pool), cfg.n_agents
    base = base_functional(cfg, pool, B, mode, horizon, order="sequential")
    R = int(pool.padded_params()["rx_reactants"].shape[1])

    def reset(key):
        es, obs = base.reset(key)
        return {"base": es, "x": P.zeros_acc(jnp, B, A, R)}, obs

    def step(es, actions):
        b = es["base"]
        actions = jnp.asarray(actions, jnp.int32)
        att = P.react_attribution(jnp, cfg, b["params"], b["state"], actions)
        b2, obs, r, done, info = base.step(b, actions)
        x = P.update_acc(jnp, b["params"], es["x"], att, b["state"], info, b["e0"], s_next=b2["state"])
        info = dict(info, **P.episode_info(x))
        x = P.reset_acc(jnp, x, info["world_done"])
        return {"base": b2, "x": x}, obs, r, done, info

    return FunctionalEnv(n_worlds=B, n_agents=A, n_actions=base.n_actions, obs_shapes=base.obs_shapes, reset=reset,
                         step=step, horizon=int(horizon),
                         info_keys=tuple(base.info_keys) + P.ACC_KEYS + ("ep_rx_counts",))


def make_scorer(fe: FunctionalEnv, learner, n_steps: int | None = None):
    """jit(params, key) -> first-episode statistics of every slot (sequential pool: slot b = sealed world b)."""
    import jax
    import jax.numpy as jnp

    n_steps = int(n_steps or fe.horizon)
    B, A, N = fe.n_worlds, fe.n_agents, fe.n_worlds * fe.n_agents
    n_act = fe.n_actions

    def run(params, key):
        es, obs = fe.reset(None)
        _, _, _, _, info0 = jax.eval_shape(fe.step, es, jnp.zeros((B, A), jnp.int32))
        cap0 = {k: jnp.zeros(v.shape, v.dtype) for k, v in info0.items() if k.startswith("ep_") and k != "ep_done"}

        def body(c, _):
            es, obs, first, hidden, key, cap, seen, hist = c
            key, k = jax.random.split(key)
            fo = {kk: jnp.reshape(v, (N,) + v.shape[2:]) for kk, v in obs.items()}
            hidden, action, _, _ = learner.policy_step(params, hidden, fo, first, k)
            act = jnp.reshape(action, (B, A)).astype(jnp.int32)
            es, obs, _, done, info = fe.step(es, act)
            new = info["ep_done"] & ~seen
            cap = {kk: jnp.where(new.reshape(new.shape + (1,) * (v.ndim - 2)), info[kk].astype(v.dtype), v)
                   for kk, v in cap.items()}
            counted = info["valid"] & ~seen
            hist = hist + jnp.sum(jax.nn.one_hot(act, n_act, dtype=jnp.int32) * counted[..., None].astype(jnp.int32),
                                  axis=(0, 1), dtype=jnp.int32)
            seen = seen | info["ep_done"]
            return (es, obs, jnp.reshape(done, (N,)), hidden, key, cap, seen, hist), None

        c0 = (es, obs, jnp.ones((N,), bool), learner.initial_hidden(N), key, cap0, jnp.zeros((B, A), bool),
              jnp.zeros((n_act,), jnp.int32))
        (es, _, _, _, _, cap, seen, hist), _ = jax.lax.scan(body, c0, None, n_steps)
        out = dict(cap)
        out["recorded"] = seen
        out["action_hist"] = hist
        out["checks"] = es["x"]["checks"]
        return out

    return jax.jit(run)


def evaluate(scorer, params, keys) -> tuple[dict, dict]:
    """Run `scorer` once per key. Returns (ev: name -> [K, B, A(, R)] numpy, checks summed over the K runs)."""
    import jax
    outs = [jax.device_get(scorer(params, k)) for k in keys]
    ev = {name: np.stack([np.asarray(o[name]) for o in outs]) for name in outs[0] if name != "checks"}
    checks = {k: int(sum(int(o["checks"][k]) for o in outs)) for k in P.CHECK_KEYS}
    return ev, checks


def policy_keys(arm: str, seed: int, n_episodes: int):
    import jax
    return [jax.random.PRNGKey(P.policy_key_int(arm, seed, k)) for k in range(n_episodes)]


# ---------------------------------------------------------------------------------------------- reference backend
class RefHarness:
    """VecEnv(backend="ref") with the L1-A2 accumulators; `step(actions)` returns (obs, reward, done, info) with the
    extra ep_* entries. `states()` / `params()` expose the current per-slot world (privileged Track D controllers)."""

    def __init__(self, cfg: WorldConfig, pool, mode: str = P.MODE, horizon: int = P.HORIZON):
        from ..env.vecenv import VecEnv
        self.cfg, self.pool = cfg, pool
        self.E = VecEnv(cfg, "ref", n_worlds=len(pool), mode=mode, pool=pool, horizon=horizon, order="sequential")
        self.padded = pool.padded_params()
        self.B, self.A = len(pool), cfg.n_agents
        self.R = int(self.padded["rx_reactants"].shape[1])

    def reset(self):
        obs = self.E.reset(None)
        self.x = P.zeros_acc(np, self.B, self.A, self.R)
        return obs

    def states(self):
        return self.E._impl.state

    def params(self):
        return self.E._impl.params

    def _stack(self):
        st = self.E._impl.state
        s = {k: np.stack([x[k] for x in st]) for k in ("agent_carry", "agent_energy", "agent_alive", "agent_last_ok")}
        p = {k: v[self.E._impl.slot_world] for k, v in self.padded.items()}
        return p, s

    def step(self, actions):
        actions = np.asarray(actions, np.int32)
        p, s = self._stack()
        e0 = self.E._impl.e0.copy()
        att = P.react_attribution(np, self.cfg, p, s, actions)
        obs, r, done, info = self.E.step(actions)
        _, s2 = self._stack()               # post-tick state for worlds that did not reset (checked only there)
        self.x = P.update_acc(np, p, self.x, att, s, info, e0, s_next=s2)
        info = dict(info, **{k: np.array(v) for k, v in P.episode_info(self.x).items()})
        self.x = P.reset_acc(np, self.x, info["world_done"])
        return obs, r, done, info


def ref_first_episodes(h: RefHarness, act_fn, n_steps: int | None = None) -> tuple[dict, dict]:
    """Run `act_fn(t, harness, obs) -> int32[B, A]` on a RefHarness until every slot's first episode ended; returns
    (ev with a leading K=1 axis like `evaluate`, checks)."""
    n_steps = int(n_steps or h.E.horizon)
    obs = h.reset()
    cap, seen = {}, np.zeros((h.B, h.A), bool)
    hist = np.zeros(schema.n_actions(h.cfg), np.int64)
    for t in range(n_steps):
        a = np.asarray(act_fn(t, h, obs), np.int32)
        obs, _, _, info = h.step(a)
        new = info["ep_done"] & ~seen
        counted = info["valid"] & ~seen
        np.add.at(hist, a[counted], 1)
        for k, v in info.items():
            if k.startswith("ep_") and k != "ep_done":
                v = np.asarray(v)
                if k not in cap:
                    cap[k] = np.zeros_like(v)
                cap[k][new] = v[new]
        seen |= info["ep_done"]
        if seen.all():
            break
    ev = {k: v[None] for k, v in cap.items()}
    ev["recorded"] = seen[None]
    ev["action_hist"] = hist[None]
    return ev, {k: int(v) for k, v in h.x["checks"].items()}


def evaluate_arms(fe: FunctionalEnv, runs, log=None) -> tuple[dict, dict, dict]:
    """runs: iterable of (arm, seed, learner, params, n_episodes). One jitted scorer per learner object (trained and
    frozen share the PPO network). Policy keys follow the registered rule (`l1a2.policy_key_int`).
    Returns (evals: arm -> [ev per seed in run order], seeds: arm -> [seed], checks summed over every run)."""
    import time
    scorers, evals, seeds = {}, {}, {}
    checks = {k: 0 for k in P.CHECK_KEYS}
    for arm, seed, learner, params, n_ep in runs:
        t0 = time.time()
        sc = scorers.get(id(learner))
        if sc is None:
            sc = scorers[id(learner)] = (make_scorer(fe, learner), learner)
        ev, ch = evaluate(sc[0], params, policy_keys(arm, seed, n_ep))
        evals.setdefault(arm, []).append(ev)
        seeds.setdefault(arm, []).append(int(seed))
        for k in checks:
            checks[k] += ch[k]
        if log:
            log(f"{arm} seed {seed}: net_chem {ev['ep_net_chem'].mean():.2f} len {ev['ep_len'].mean():.1f} "
                f"energy_in(gross) {ev['ep_energy_in'].mean():.1f} react_ok {ev['ep_react_ok'].mean():.2f} "
                f"({time.time() - t0:.0f}s)")
    return evals, seeds, checks


def arm_summary(evals: dict) -> dict:
    """Per-arm means over seeds, worlds, episodes and agents of every scalar ep_* statistic (+ beyond_wait,
    action fractions)."""
    out = {}
    for arm, evs in evals.items():
        keys = sorted(k for k in evs[0] if k.startswith("ep_") and np.asarray(evs[0][k]).ndim == 3)
        row = {k: float(np.mean([P.per_world_scores(ev, k).mean() for ev in evs])) for k in keys}
        row["beyond_wait"] = float(np.mean([P.per_world_scores(ev, "beyond_wait").mean() for ev in evs]))
        h = np.sum([np.asarray(ev["action_hist"]).sum(0) for ev in evs], axis=0)
        row["action_frac"] = (h / max(h.sum(), 1)).round(4).tolist()
        rx = np.sum([np.asarray(ev["ep_rx_counts"]).sum(axis=(0, 1, 2)) for ev in evs], axis=0)
        row["rx_counts_by_index"] = [int(v) for v in rx]
        row["n_seeds"] = len(evs)
        out[arm] = row
    return out
