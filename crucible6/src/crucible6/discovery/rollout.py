"""EVALUATOR-SIDE episode engine for frozen policies on v1 worlds, with exact event provenance (protocol section 4).

    fn = episode_fn(cfg, policy, T)                   # jitted; one compile per (policy object, shapes)
    ep = run_episode(cfg, policy, policy_params, world_set, key, T)    # -> Episode (numpy)

`policy` is any object with the learn.base functional API: ``initial_hidden(n)`` and
``policy_step(params, hidden, obs, first, key) -> (hidden, action, logp, value)`` over flat [N, ...] observations
(N = worlds x agents, actor n = world n // A, slot n % A). The engine gives it ONLY the learner observation
``env.observe(public_params(params), state)`` (the VecEnv reference observation) and a ``first`` flag at t = 0; it
never calls an update, never passes a reward, and the policy parameters are a read-only input of the jitted function
(the caller's checkpoint bytes are not touched; tests/test_discovery_isolation.py).

One episode per world: every world starts from its initial state and runs T ticks (agents that die stay dead; no
respawn). Per tick and agent the engine records the evaluator-side provenance (never returned to the policy):
actions, alive-before-the-tick (``valid``), the world's success flag, the credited chemistry of the agent's own REACT
(env.signals.intake_energy; cross-checked tick by tick against evalx.l1a2.react_attribution, any mismatch is counted
in ``checks``), the attributed reaction index, the energy change, position and heading, carried units, the world's
spontaneous (cell) and agent-catalysed reaction counts per reaction, and two float64 projections of the agent's
observation (exact equality of observations <=> equal projections, used by the observation-equivalence leak test).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .. import schema
from ..config import WorldConfig

REC_KEYS = ("actions", "valid", "ok", "credited", "r_star", "react_tried", "denergy", "energy", "pos", "dir",
            "carry_units", "obs_proj")
WORLD_KEYS = ("rx_cell", "rx_agent")


@dataclasses.dataclass
class Episode:
    """One rollout of one policy over a WorldSet: per-tick arrays [T, B, A(, ...)] / [T, B, R] and checks."""
    rec: dict
    world: dict
    checks: dict
    T: int
    B: int
    A: int

    # ---------------------------------------------------------------------------------- per agent-episode totals
    def totals(self) -> dict:
        """{name: [B, A]} over each agent's episode (its alive ticks)."""
        v = self.rec["valid"].astype(bool)
        cred = np.where(v, self.rec["credited"], 0).astype(np.int64)
        net = cred.sum(0)
        return {"net_chem": net, "net_positive": (net > 0).astype(np.int64),
                "rx_gain": np.maximum(cred, 0).sum(0), "rx_loss": np.minimum(cred, 0).sum(0),
                "pos_events": (cred > 0).sum(0), "ep_len": v.sum(0),
                "react_tries": (np.asarray(self.rec["react_tried"]).astype(bool) & v).sum(0),
                "react_ok": ((self.rec["r_star"] >= 0) & v).sum(0),
                **({"caused": np.any(self.rec["disc_agents"].astype(bool) & v, axis=0).astype(np.int64)}
                   if "disc_agents" in self.rec else {})}

    def per_world(self, name: str) -> np.ndarray:
        """[B] mean over the world's agents alive at the start (the agent-episodes)."""
        t = self.totals()[name].astype(np.float64)
        alive0 = self.rec["valid"][0].astype(bool)
        return np.where(alive0.any(1), (t * alive0).sum(1) / np.maximum(alive0.sum(1), 1), np.nan)


def _projections(cfg, D_grid: int, D_vec: int):
    rng = np.random.default_rng(0x0E5EED)
    return rng.standard_normal((2, D_grid)), rng.standard_normal((2, D_vec))


def _world_fns(cfg: WorldConfig, detector=None):
    """(obs_of, tick) for v1 worlds, shared by the fused (scan) and the object (Python loop) engines.
    tick(world_params, state, act, aux) -> (s1, rec_t, world_t, chk_t): the world's step and the evaluator-side
    provenance of the tick (the observation projections are computed by the caller from the observation it gave)."""
    if getattr(cfg, "m2", None) is not None or getattr(cfg, "m3", None) is not None:
        raise NotImplementedError("the discovery rollout engine covers v1 worlds; v3/v4 worlds use evalx.l2")
    from .. import jaxb                                 # enables x64
    import jax
    import jax.numpy as jnp

    from ..env.observe import observe
    from ..env.public import cell_solid, public_params
    from ..env.signals import intake_energy
    from ..evalx.l1a2 import react_attribution
    react = schema.a_react(cfg)

    def obs_of(p, s):
        return jax.vmap(lambda pp, ss: observe(jnp, cfg, public_params(pp), ss, solid=cell_solid(jnp, cfg, pp, ss)))(p, s)

    stateful = bool(getattr(detector, "stateful", False))

    def tick(world_params, state, act, aux, dmem=None):
        att = react_attribution(jnp, cfg, world_params, state, act)
        s1, ev = jaxb.batch_step(cfg, world_params, state, act)
        valid = state["agent_alive"] > 0
        cred = intake_energy(jnp, cfg, state, s1).astype(jnp.int32)
        tried = valid & (act == react)
        rec = {"actions": act, "valid": valid, "ok": ev["ok"].astype(jnp.int8), "credited": cred,
               "r_star": att["r_star"].astype(jnp.int16), "react_tried": tried,
               "denergy": s1["agent_last_denergy"].astype(jnp.int32),
               "energy": state["agent_energy"].astype(jnp.int32),
               "pos": state["agent_pos"].astype(jnp.int16), "dir": state["agent_dir"].astype(jnp.int8),
               "carry_units": jnp.sum(state["agent_carry"], axis=-1).astype(jnp.int16)}
        world = {"rx_cell": ev["rx_cell_count"].astype(jnp.int32), "rx_agent": ev["rx_agent_count"].astype(jnp.int32)}
        if detector is not None:
            if stateful:                     # DISC_D3 v2 heat attribution: the detector carries its memory
                agents, trig, seen, dmem = detector(world_params, state, s1, ev, aux, dmem)
            else:
                agents, trig, seen = detector(world_params, state, s1, ev, aux)
            rec["disc_agents"] = agents & valid
            world["disc_trigger"] = trig
            world["disc_observed"] = seen
        chk = {"credit_checked": jnp.sum(valid), "credit_mismatch": jnp.sum(valid & (cred != att["credited"])),
               "ok_checked": jnp.sum(tried),
               "ok_mismatch": jnp.sum(tried & ((s1["agent_last_ok"] > 0) != att["ok"]))}
        if stateful:
            return s1, rec, world, chk, dmem
        return s1, rec, world, chk

    return obs_of, tick


def _proj_fn(cfg):
    import jax.numpy as jnp
    shapes = schema.obs_shapes(cfg)
    Dg, Dv = int(np.prod(shapes["grid"])), int(np.prod(shapes["vec"]))
    wg, wv = _projections(cfg, Dg, Dv)

    def proj(grid, vec):                       # [B, A, ...] -> [B, A, 2] float64
        lead = grid.shape[:2]
        g = jnp.reshape(grid, lead + (Dg,)).astype(jnp.float64)
        v = jnp.reshape(vec, lead + (Dv,)).astype(jnp.float64)
        return jnp.stack([g @ wg[i] + v @ wv[i] for i in range(2)], axis=-1)
    return proj


def episode_fn(cfg: WorldConfig, policy, T: int, detector=None):
    """jit(policy_params, world_params, world_states, key, aux) -> (rec dict, world dict, checks dict) for B worlds.
    ``detector`` (optional): det(world_params, s0, s1, events, aux) -> (agents bool [B, A], trigger [B], observed
    [B]) adds rec["disc_agents"], world["disc_trigger"], world["disc_observed"] (e.g. disc_metric.attributed_detector).
    ``aux["action_map"]`` (optional, int [n_actions]): an evaluator ACTUATOR intervention; the body executes
    action_map[chosen] (e.g. the mechanism's trigger actions mapped to WAIT) and rec["actions"] records the executed
    action. The policy's inputs are unchanged (it sees the executed action's consequences only)."""
    import jax
    import jax.numpy as jnp
    obs_of, tick = _world_fns(cfg, detector)
    stateful = bool(getattr(detector, "stateful", False))
    proj = _proj_fn(cfg)
    A = cfg.n_agents
    shapes = schema.obs_shapes(cfg)

    def run(policy_params, world_params, world_states, key, aux):
        B = world_states["agent_alive"].shape[0]
        N = B * A

        def body(c, _):
            state, hidden, key, first, dmem = c
            obs = obs_of(world_params, state)
            fo = {k: jnp.reshape(v, (N,) + tuple(shapes[k])) for k, v in obs.items()}
            key, k = jax.random.split(key)
            hidden, action, _, _ = policy.policy_step(policy_params, hidden, fo, first, k)
            act = jnp.reshape(action, (B, A)).astype(jnp.int32)
            if "action_map" in aux:                 # evaluator actuator intervention: executed = map[chosen]
                act = jnp.asarray(aux["action_map"], jnp.int32)[act]
            if stateful:
                s1, rec, world, chk, dmem = tick(world_params, state, act, aux, dmem)
            else:
                s1, rec, world, chk = tick(world_params, state, act, aux)
            rec["obs_proj"] = proj(obs["grid"], obs["vec"])
            return (s1, hidden, key, jnp.zeros((N,), bool), dmem), (rec, world, chk)

        dm0 = detector.init_mem(B) if stateful else jnp.zeros((), jnp.int32)
        c0 = (world_states, policy.initial_hidden(N), key, jnp.ones((N,), bool), dm0)
        _, (rec, world, chk) = jax.lax.scan(body, c0, None, int(T))
        return rec, world, {k: jnp.sum(v) for k, v in chk.items()}

    return jax.jit(run)


_CACHE: dict = {}


def run_episode(cfg: WorldConfig, policy, policy_params, ws, key, T: int | None = None, padded=None, detector=None,
                aux=None) -> Episode:
    """Roll `policy` (frozen `policy_params`) over every world of `ws` for T ticks (default cfg.horizon) from each
    world's initial state. `key`: a jax PRNGKey (the action-sampling stream; identical keys and observations give
    identical actions for any observation-only policy). `padded`: optional precomputed ws.padded(). `detector` /
    `aux`: an optional per-tick mechanism detector and its per-world arrays (see episode_fn)."""
    import jax
    T = int(T or cfg.horizon)
    ck = (id(policy), T, cfg.to_json(), id(detector))
    fn = _CACHE.get(ck)
    if fn is None or fn[1] is not policy or fn[2] is not detector:
        fn = _CACHE[ck] = (episode_fn(cfg, policy, T, detector), policy, detector)
    pp, ps = padded if padded is not None else ws.padded()
    rec, world, chk = jax.device_get(fn[0](policy_params, pp, ps, key, aux if aux is not None else {}))
    rec = {k: np.asarray(v) for k, v in rec.items()}
    world = {k: np.asarray(v) for k, v in world.items()}
    return Episode(rec, world, {k: int(v) for k, v in chk.items()}, T, len(ws), cfg.n_agents)


_OBJ: dict = {}


def run_object_episode(cfg: WorldConfig, learner, ws, T: int | None = None, padded=None, detector=None, aux=None,
                       mode: str = "intake", observe_episode_state: bool = True) -> Episode:
    """The OBJECT path (v5 learners without a fused core, e.g. CAM): one batched ``act`` per tick for every actor
    (``learner`` is a learners.interface.FrozenView over a learner loaded from its checkpoint), the worlds stepped by
    the same jitted tick as the fused engine. The learner receives only the v5 observation (env.observation
    ObservationLayout(cfg).split of env.observe) and, when ``observe_episode_state`` and its FrozenView forwards
    observe, the v5 Transition (o_t, a_t, o_t+1, the declared signal ``mode``, terminated, truncated, active) so that
    its episode state advances; learning entry points stay blocked by the FrozenView. One episode per world from the
    initial state; reset_episode_state for every actor at the start."""
    import jax
    import jax.numpy as jnp

    from ..env.experience import Transition
    from ..env.observation import ObservationLayout
    from ..env.signals import signal
    from ..learners.interface import EvaluationViolation
    T = int(T or cfg.horizon)
    ck = (T, cfg.to_json(), id(detector), mode)
    if ck not in _OBJ:
        obs_of, tick = _world_fns(cfg, detector)
        proj = _proj_fn(cfg)

        def step(world_params, state, act, aux, dmem):
            obs = obs_of(world_params, state)
            if getattr(detector, "stateful", False):
                s1, rec, world, chk, dmem = tick(world_params, state, act, aux, dmem)
            else:
                s1, rec, world, chk = tick(world_params, state, act, aux)
            rec["obs_proj"] = proj(obs["grid"], obs["vec"])
            r = signal(jnp, cfg, mode, state, s1) if mode != "priced_intake" else jnp.zeros(act.shape, jnp.float32)
            return s1, rec, world, chk, obs_of(world_params, s1), r, dmem
        _OBJ[ck] = (jax.jit(obs_of), jax.jit(step), detector)
    obs_fn, step_fn = _OBJ[ck][0], _OBJ[ck][1]
    pp, ps = padded if padded is not None else ws.padded()
    aux = dict(aux) if aux is not None else {}
    amap = aux.pop("action_map", None)
    amap = None if amap is None else np.asarray(amap, np.int32)
    layout = ObservationLayout(cfg)
    B, A = len(ws), cfg.n_agents
    state = {k: jnp.asarray(v) for k, v in ps.items()}
    obs = {k: np.asarray(v) for k, v in jax.device_get(obs_fn(pp, state)).items()}
    ks = getattr(learner, "knowledge_state", None)
    ks0 = ks() if callable(ks) else None
    dmem = detector.init_mem(B) if getattr(detector, "stateful", False) else jnp.zeros((), jnp.int32)
    learner.reset_episode_state(None)          # every actor starts an episode (a fresh learner sizes its batch at act)
    recs, worlds, chks = [], [], []
    observe_ok = observe_episode_state
    for t in range(T):
        o5 = layout.split({k: v.reshape((B * A,) + v.shape[2:]) for k, v in obs.items()})
        action = learner.act(o5)
        act = np.asarray(getattr(action, "physical_action_id", action), np.int32).reshape(B, A)
        if amap is not None:                         # evaluator actuator intervention: the body executes map[chosen]
            act = amap[act]
            if hasattr(action, "_replace"):
                action = action._replace(physical_action_id=act.reshape(np.shape(action.physical_action_id)))
        s1, rec, world, chk, obs2, r, dmem = step_fn(pp, state, jnp.asarray(act), aux, dmem)
        rec, world, chk = jax.device_get((rec, world, chk))
        obs2 = {k: np.asarray(v) for k, v in jax.device_get(obs2).items()}
        if observe_ok:
            alive1 = np.asarray(s1["agent_alive"]) > 0
            active = np.asarray(rec["valid"], bool)
            term = (active & ~alive1).reshape(-1)
            trunc = (active & alive1).reshape(-1) if t == T - 1 else np.zeros(B * A, bool)
            tr = Transition(o5, action, layout.split({k: v.reshape((B * A,) + v.shape[2:]) for k, v in obs2.items()}),
                            np.where(active, np.asarray(r), 0.0).reshape(-1).astype(np.float32), term, trunc,
                            active.reshape(-1))
            try:
                learner.observe(tr)
            except EvaluationViolation:
                observe_ok = False                   # a FrozenView that blocks observe: act-only evaluation
        recs.append(rec)
        worlds.append(world)
        chks.append(chk)
        state, obs = s1, obs2
    rec = {k: np.stack([np.asarray(x[k]) for x in recs]) for k in recs[0]}
    world = {k: np.stack([np.asarray(x[k]) for x in worlds]) for k in worlds[0]}
    checks = {k: int(sum(int(c[k]) for c in chks)) for k in chks[0]}
    checks["observe_forwarded"] = int(bool(observe_ok))
    # v5 knowledge_state (weights, optimiser, long-term memory; never episode state) before and after: reported (a
    # learner that keeps the contract's default, save_checkpoint, while holding episode state reports a change)
    checks["knowledge_state_unchanged"] = (None if ks0 is None else int(ks() == ks0))
    return Episode(rec, world, checks, T, B, A)


def clear_cache() -> None:
    _CACHE.clear()


def policy_key(label: str):
    """A PRNGKey from sha256(label) (declared stream names, e.g. 'dx/verify/<claim>/<arm>/<seed>/<episode>')."""
    import hashlib

    import jax
    return jax.random.PRNGKey(int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "little"))
