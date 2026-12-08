"""Vectorised episode API over worlds (INTERFACE_CONTRACTS section 5, "Episode API").

    E = VecEnv(cfg, backend="jax", n_worlds=B, mode="viability", world_seeds=seeds, horizon=cfg.horizon)
    obs = E.reset(key) ; obs, r, done, info = E.step(actions[B, A])
    fe = E.functional()                       # pure reset/step for jitted trainers (backend="jax")

Semantics (identical on both backends; tested against each other):
* A WorldPool of admitted worlds is built on the host from `world_seeds` (crucible6.env.pool); a world slot resets by
  taking the next pool world in `order` ("shuffle": a permutation of the pool drawn from the reset key, cycled;
  "sequential": pool order, so with n_worlds == len(pool) slot b holds pool world b, which is what evaluation uses).
* Each world slot runs one episode for all its agents. An agent's episode ends at its death or when the world has
  run `horizon` ticks since its reset; the world resets as soon as every agent is done (all dead, or the horizon).
* reward = env.signal(mode) for agents alive at the start of the step, 0 otherwise.
* done[b, a] is True on the step that ends agent a's episode and for every slot of a world that resets on this step;
  the returned observation is then the first observation of the next episode (auto-reset).
* info (fixed shapes): valid (agent alive when it acted), ep_done (valid & episode ended now), world_done[B], and
  per-agent episode totals reported where ep_done: ep_return (signal sum), ep_len (ticks alive), ep_energy_net
  (energy at the end minus energy at the start; dead agents end at 0), ep_energy_in (sum of positive per-tick
  energy changes; GROSS, gameable by cycling a reaction and its reverse, review R-L1-1), ep_react_ok (successful REACT
  actions), ep_chem_net (NET chemical energy: signed sum over the agent's successful REACT ticks of the energy the
  reaction credited, = agent_last_denergy + basal_cost + react_cost on such a tick by the order of operations of
  contract 3.1 (a successful REACT implies upkeep and its cost were fully paid); a reaction followed by its reverse
  nets 0, cap losses make it <= 0).
* Learners receive only `obs` (env.observe) and the declared signal; info is evaluator/statistics data.
* `evaluator_events=True | {"detector": det} | {"attributed_detector": det, "aux": aux}` (jax backend, v1 worlds;
  default off = nothing computed): info["ev"] holds the evaluator-side per-tick provenance of _evaluator_events
  (WS-DX names; written by benchmarks.evaluator_stream). Never an observation input.
* `trial_episodes=k` (jax backend; default 1 = the rule above, unchanged): k-episode same-world trials. A slot whose
  world resets restarts the same pool world from its initial state until it has run k episodes there, then takes the
  next pool world; info adds trial_done [B] and trial_episode [B] (see _trial_slots).

v3 worlds (cfg.m3; contract v3 6): `step(actions[B, A], utter[B, A, Bw])` with the factorised action space (one
action over schema.n_actions(cfg) + Bw symbols over 0..n_symbols, 0 = silent; emit mode: Bw = 0, utter None), the
reference observation env.observe v3 from the simulator-side sensing input (env.public.sensing_v3 / sensing_v3_jax),
respawn episodes (the birth tick ends the dead slot's episode: done = True, fresh accumulators; a world resets at the
horizon, or when all agents are dead and respawn is off), signals incl. team_intake, and info born / heard_count.
The jax backend needs cfg.m2 (jaxb implements v3 on a v2 base); `deliver_filter(b, sent)` (receiver-side evaluation
controls) is reference-backend only.
"""
from __future__ import annotations

import copy
import itertools

import numpy as np

from .. import schema
from ..config import WorldConfig
from .functional import FunctionalEnv, ObjectEnv
from .observe import observe
from .pool import WorldPool
from .public import cell_solid, public_params
from .signals import MODES, intake_energy, signal

EP_KEYS = ("ep_return", "ep_len", "ep_energy_net", "ep_energy_in", "ep_react_ok", "ep_chem_net")


def _first_order(key, n_pool: int, order: str):
    if order == "sequential" or key is None:
        return np.arange(n_pool, dtype=np.int32)
    import jax
    return np.asarray(jax.random.permutation(key, n_pool)).astype(np.int32)


# ---------------------------------------------------------------------------------------------- jax backend
def _ramp_steps(mode: str, signal_schedule) -> int | None:
    """priced_intake's environment-side lambda schedule (D6-68): lambda = min(1, steps / ramp_steps)."""
    if mode != "priced_intake":
        if signal_schedule is not None:
            raise ValueError("signal_schedule applies to mode 'priced_intake' only")
        return None
    if not isinstance(signal_schedule, dict) or set(signal_schedule) != {"ramp_steps"}:
        raise ValueError("priced_intake needs signal_schedule={'ramp_steps': R} (R >= 0, fixed before training)")
    R = int(signal_schedule["ramp_steps"])
    if R < 0:
        raise ValueError("ramp_steps must be >= 0")
    return R


def _check_trials(trial_episodes) -> int:
    K = int(trial_episodes)
    if K < 1:
        raise ValueError("trial_episodes must be >= 1")
    return K


def _trial_slots(jnp, es, world_done, P: int, K: int, info: dict):
    """k-episode same-world trials (K > 1; lead ruling to WS-LI, 2026-12-08): a world slot whose world resets restarts
    the SAME pool world (its initial state) until it has run K episodes there, then takes the next pool world in
    `order`. Returns (new_idx, idx, nxt, trial_ep2) as the K = 1 rule does, and adds to `info` trial_done [B] (the
    slot's trial ended on this step: its next episode is in another world) and trial_episode [B] (index within the
    trial of the episode this step belonged to). Harness / evaluator data, like world_done. With K = 1 this function
    is not called and every computation is the original one."""
    tr_ep = es["trial_ep"]
    repeat = world_done & (tr_ep + 1 < K)
    fresh = world_done & ~repeat
    k = jnp.cumsum(fresh.astype(jnp.int32), dtype=jnp.int32) - 1
    new_idx = jnp.where(repeat, es["slot_world"], es["order"][(es["next"] + k) % P]).astype(jnp.int32)
    idx = jnp.where(world_done, new_idx, es["slot_world"]).astype(jnp.int32)
    nxt = ((es["next"] + jnp.sum(fresh, dtype=jnp.int32)) % P).astype(jnp.int32)
    info["trial_done"] = fresh
    info["trial_episode"] = tr_ep
    trial_ep2 = jnp.where(repeat, tr_ep + 1, jnp.where(fresh, 0, tr_ep)).astype(jnp.int32)
    return new_idx, idx, nxt, trial_ep2


TRIAL_INFO_KEYS = ("trial_done", "trial_episode")

# Evaluator-side event stream (lead request for WS-DX / WS-FAM, 2026-12-08; names of discovery.rollout).
from .experience import EV_DISC_KEYS, EV_REC_KEYS, EV_SLOT_KEYS, EV_WORLD_KEYS  # noqa: E402,F401  (stream names)


def _evaluator_events_cfg(cfg, evaluator_events, n_pool: int):
    """-> (on, spec). None / False: off (default; nothing is computed). True: on. With a mechanism detector:
    * {"detector": det}: a WS-FAM batched detector with episode memory, det(params_b, prev_b, next_b, events_b, cum_b)
      -> (trigger [B], observed [B], cum_b' [B, A], stage [B][, agents [B, A]]) (gen.disc.detect.jax_detector; the
      memory restarts at every world reset);
    * {"attributed_detector": det, "aux": {name: [P, ...]}}: the WS-DX per-agent detector det(params_b, prev_b,
      next_b, events_b, aux_b) -> (agents [B, A], trigger [B], observed [B]) (discovery.disc_metric
      .attributed_detector with aux = disc_metric.record_aux(records of the POOL worlds, pool order)); aux rows are
      gathered by each slot's pool world, and agents are masked by `valid` as discovery.rollout does.
    spec: None | ("memory", det) | ("attributed", det, aux)."""
    if not evaluator_events:
        return False, None
    if getattr(cfg, "m2", None) is not None or getattr(cfg, "m3", None) is not None:
        raise NotImplementedError("evaluator events cover v1 worlds (the scope of evalx.l1a2.react_attribution and "
                                  "the WS-DX rollout engine)")
    if evaluator_events is True:
        return True, None
    if not isinstance(evaluator_events, dict):
        raise ValueError("evaluator_events: True, {'detector': fn} or {'attributed_detector': fn, 'aux': {...}}")
    keys = set(evaluator_events)
    if keys == {"detector"}:
        return True, ("memory", evaluator_events["detector"])
    if keys == {"attributed_detector", "aux"}:
        aux = {k: np.asarray(v) for k, v in evaluator_events["aux"].items()}
        bad = [k for k, v in aux.items() if v.shape[:1] != (n_pool,)]
        if bad:
            raise ValueError(f"attributed detector aux {bad}: one row per pool world ({n_pool}) in pool order")
        return True, ("attributed", evaluator_events["attributed_detector"], aux)
    raise ValueError("evaluator_events: True, {'detector': fn} or {'attributed_detector': fn, 'aux': {...}}")


def _evaluator_events(jnp, cfg, p, s, s1, events, actions, es, spec, cum, aux=None):
    """EVALUATOR-SIDE per-tick provenance of one batched step (never an observation input): the fields of the WS-DX
    rollout engine (discovery.rollout.REC_KEYS / WORLD_KEYS, same functions and dtypes, pre-tick state), deaths, the
    per-agent change of carried matter, the world's external energy / matter flows (jaxb events energy_in, energy_out,
    atoms_in), the slot's pool world and tick, and optional mechanism-detector flags. Returns (ev dict, cum')."""
    from ..evalx.l1a2 import react_attribution
    act = jnp.asarray(actions, jnp.int32)
    att = react_attribution(jnp, cfg, p, s, act)
    valid = s["agent_alive"] > 0
    ev = {"actions": act, "valid": valid, "ok": events["ok"].astype(jnp.int8),
          "credited": intake_energy(jnp, cfg, s, s1).astype(jnp.int32), "r_star": att["r_star"].astype(jnp.int16),
          "react_tried": valid & (act == schema.a_react(cfg)),
          "denergy": s1["agent_last_denergy"].astype(jnp.int32), "energy": s["agent_energy"].astype(jnp.int32),
          "pos": s["agent_pos"].astype(jnp.int16), "dir": s["agent_dir"].astype(jnp.int8),
          "carry_units": jnp.sum(s["agent_carry"], axis=-1).astype(jnp.int16),
          "died": events["died"] > 0,
          "dcarry": (s1["agent_carry"].astype(jnp.int32) - s["agent_carry"].astype(jnp.int32)).astype(jnp.int16),
          "rx_cell": events["rx_cell_count"].astype(jnp.int32), "rx_agent": events["rx_agent_count"].astype(jnp.int32),
          "energy_in": events["energy_in"].astype(jnp.int64), "energy_out": events["energy_out"].astype(jnp.int64),
          "atoms_in": events["atoms_in"].astype(jnp.int64),
          "slot_world": es["slot_world"].astype(jnp.int32), "tick": es["t"].astype(jnp.int32)}
    if spec is not None and spec[0] == "memory":
        out = spec[1](p, s, s1, events, cum)
        trig, seen, cum, stage = out[:4]
        ev.update(disc_trigger=jnp.asarray(trig, bool), disc_observed=jnp.asarray(seen, bool),
                  disc_stage=jnp.asarray(stage, bool))
        if len(out) > 4:                                   # optional per-agent attribution
            ev["disc_agents"] = jnp.asarray(out[4], bool) & valid
    elif spec is not None:                                 # WS-DX attributed detector, per-world aux of the slot
        aux_b = {k: jnp.take(v, es["slot_world"], axis=0) for k, v in aux.items()}
        agents, trig, seen = spec[1](p, s, s1, events, aux_b)
        ev.update(disc_agents=jnp.asarray(agents, bool) & valid, disc_trigger=jnp.asarray(trig, bool),
                  disc_observed=jnp.asarray(seen, bool))
    return ev, cum


def make_functional(cfg: WorldConfig, pool: WorldPool, n_worlds: int, mode: str, horizon: int,
                    order: str = "shuffle", signal_schedule=None, trial_episodes: int = 1,
                    evaluator_events=None) -> FunctionalEnv:
    from .. import jaxb                                    # enables x64
    import jax
    import jax.numpy as jnp

    if mode not in MODES:
        raise ValueError(f"unknown signal mode {mode!r}")
    ramp = _ramp_steps(mode, signal_schedule)
    K = _check_trials(trial_episodes)
    EV, ev_spec = _evaluator_events_cfg(cfg, evaluator_events, len(pool))
    ev_mem = ev_spec is not None and ev_spec[0] == "memory"
    ev_aux = {k: jnp.asarray(v) for k, v in ev_spec[2].items()} if ev_spec is not None and ev_spec[0] == "attributed" \
        else None
    B, A, P = int(n_worlds), cfg.n_agents, len(pool)
    pool_p = {k: jnp.asarray(v) for k, v in pool.padded_params().items()}
    pool_s = {k: jnp.asarray(v) for k, v in pool.stacked_states().items()}
    react = schema.a_react(cfg)

    def obs_of(p, s):
        return jax.vmap(lambda pp, ss: observe(jnp, cfg, public_params(pp), ss, solid=cell_solid(jnp, cfg, pp, ss)))(p, s)

    def take(tree, idx):
        return {k: jnp.take(v, idx, axis=0) for k, v in tree.items()}

    def zeros_acc():
        return {k: jnp.zeros((B, A), jnp.float32) for k in ("ret", "ein", "react", "chem")} | \
            {"len": jnp.zeros((B, A), jnp.int32)}

    def reset(key):
        if order == "sequential":
            ordr = jnp.arange(P, dtype=jnp.int32)
        else:
            ordr = jax.random.permutation(key, P).astype(jnp.int32)
        idx = ordr[jnp.arange(B) % P]
        p, s = take(pool_p, idx), take(pool_s, idx)
        es = {"pool_p": pool_p, "pool_s": pool_s, "order": ordr, "next": jnp.asarray(B % P, jnp.int32),
              "params": p, "state": s, "t": jnp.zeros((B,), jnp.int32), "acc": zeros_acc(),
              "e0": s["agent_energy"], "slot_world": idx.astype(jnp.int32)}
        if K > 1:
            es["trial_ep"] = jnp.zeros((B,), jnp.int32)          # episodes completed in the slot's current trial
        if ramp is not None:
            es["sig_steps"] = jnp.zeros((), jnp.int32)          # env steps since reset (the lambda schedule clock)
        if ev_mem:
            es["disc_cum"] = jnp.zeros((B, A), jnp.int64)      # detector episode memory (evaluator side)
        return es, obs_of(p, s)

    def step(es, actions):
        p, s = es["params"], es["state"]
        s1, events = jaxb.batch_step(cfg, p, s, jnp.asarray(actions, jnp.int32))
        lam = None
        if ramp is not None:
            lam = jnp.minimum(1.0, es["sig_steps"].astype(jnp.float32) / max(ramp, 1)) if ramp else jnp.float32(1.0)
        r = signal(jnp, cfg, mode, s, s1, lam=lam)
        alive_prev = s["agent_alive"] > 0
        alive_next = s1["agent_alive"] > 0
        t1 = es["t"] + 1
        horizon_hit = t1 >= horizon
        world_done = horizon_hit | ~jnp.any(alive_next, axis=-1)
        done = (alive_prev & (~alive_next | horizon_hit[:, None])) | world_done[:, None]
        ep_done = done & alive_prev
        vf = alive_prev.astype(jnp.float32)
        den = s1["agent_last_denergy"].astype(jnp.float32)
        acc = es["acc"]
        react_ok = ((s1["agent_last_action"] == react) & (s1["agent_last_ok"] > 0)) * vf
        chem = intake_energy(jnp, cfg, s, s1).astype(jnp.float32)
        acc = {"ret": acc["ret"] + r, "ein": acc["ein"] + jnp.maximum(den, 0.0) * vf,
               "react": acc["react"] + react_ok, "chem": acc["chem"] + chem,
               "len": acc["len"] + alive_prev.astype(jnp.int32)}
        info = {"valid": alive_prev, "ep_done": ep_done, "world_done": world_done,
                "ep_return": acc["ret"], "ep_len": acc["len"],
                "ep_energy_net": (s1["agent_energy"] - es["e0"]).astype(jnp.float32),
                "ep_energy_in": acc["ein"], "ep_react_ok": acc["react"], "ep_chem_net": acc["chem"],
                "chem_step": chem}                                    # this tick's chemical energy (diagnostics)
        if EV:
            info["ev"], cum2 = _evaluator_events(jnp, cfg, p, s, s1, events, actions, es, ev_spec,
                                                 es.get("disc_cum"), ev_aux)
        # world resets from the pool (optimistic: indexing, no generation)
        if K > 1:
            new_idx, idx, nxt, trial_ep2 = _trial_slots(jnp, es, world_done, P, K, info)
        else:
            k = jnp.cumsum(world_done.astype(jnp.int32), dtype=jnp.int32) - 1
            new_idx = es["order"][(es["next"] + k) % P]
            idx = jnp.where(world_done, new_idx, es["slot_world"]).astype(jnp.int32)
            nxt = ((es["next"] + jnp.sum(world_done, dtype=jnp.int32)) % P).astype(jnp.int32)
        fresh_p, fresh_s = take(es["pool_p"], new_idx), take(es["pool_s"], new_idx)

        def sel(new, cur):
            m = world_done.reshape((B,) + (1,) * (cur.ndim - 1))
            return jnp.where(m, new, cur)

        p2 = {kk: sel(fresh_p[kk], p[kk]) for kk in p}
        s2 = {kk: sel(fresh_s[kk], s1[kk]) for kk in s1}
        wd = world_done[:, None]
        acc = {kk: jnp.where(wd, jnp.zeros_like(v), v) for kk, v in acc.items()}
        es2 = dict(es, params=p2, state=s2, t=jnp.where(world_done, 0, t1), acc=acc, next=nxt, slot_world=idx,
                   e0=jnp.where(wd, s2["agent_energy"], es["e0"]))
        if ramp is not None:
            es2["sig_steps"] = es["sig_steps"] + 1
        if K > 1:
            es2["trial_ep"] = trial_ep2
        if ev_mem:
            es2["disc_cum"] = jnp.where(world_done[:, None], jnp.zeros_like(cum2), cum2)
        return es2, obs_of(p2, s2), r, done, info

    return FunctionalEnv(n_worlds=B, n_agents=A, n_actions=schema.n_actions(cfg), obs_shapes=schema.obs_shapes(cfg),
                         reset=reset, step=step, horizon=int(horizon),
                         info_keys=("valid", "ep_done", "world_done") + EP_KEYS + (TRIAL_INFO_KEYS if K > 1 else ())
                         + (("ev",) if EV else ()), trial_episodes=K, evaluator_events=EV)


V3_INFO_KEYS = ("valid", "ep_done", "world_done", "born", "heard_count") + EP_KEYS


def make_functional_v3(cfg: WorldConfig, pool: WorldPool, n_worlds: int, mode: str, horizon: int,
                       order: str = "shuffle", deliver: str = "intact", trial_episodes: int = 1) -> FunctionalEnv:
    """v3 worlds on the jax backend (contract v3 6): jaxb.batch_step with the utterance, the reference observation
    env.observe v3 traced with jnp from the simulator-side jax sensing input (env.public.sensing_v3_jax), the same
    episode semantics as _RefVecEnvV3 (respawn: the birth tick ends the dead slot's episode with done = True and
    starts fresh accumulators; a world resets at the horizon, or when all agents are dead and respawn is off).
    step(env_state, actions int32[B, A], utter int32[B, A, Bw]) in parallel mode; step(env_state, actions) in emit
    mode (Bw = 0).

    Receiver-side delivery (what the returned observation shows; the world state, costs and events are untouched):
    deliver = "intact" (default) or "ablated" (receivers always get silence: the no-channel training condition C5 /
    evaluation control C1, same world, action and observation spaces); or per step `frames` int32[B, A(receiver),
    A(sender), B_obs], the frames each receiver gets from each sender in the returned observation (evaluation
    controls C2 / C3 / C4 on the jax backend), masked by reach; `frames` may also be a traceable function of this
    tick's sent frames int32[B, A, B_obs] returning that array. info adds `sent` [B, A, B_obs] (frames sent this
    tick) and `reach` [B, A(receiver), A(sender)] (delivery geometry of the end-of-tick state, before any reset)."""
    from .. import jaxb                                    # enables x64
    import jax
    import jax.numpy as jnp
    from .public import sensing_v3_jax

    if mode not in MODES:
        raise ValueError(f"unknown signal mode {mode!r}")
    B, A, P = int(n_worlds), cfg.n_agents, len(pool)
    Bw = schema.utter_bandwidth(cfg)
    respawn = bool(cfg.m3.respawn)
    K = _check_trials(trial_episodes)
    pool_p = {k: jnp.asarray(v) for k, v in pool.padded_params().items()}
    pool_s = {k: jnp.asarray(v) for k, v in pool.stacked_states().items()}
    react = schema.a_react(cfg)

    if deliver not in ("intact", "ablated"):
        raise ValueError("deliver must be 'intact' or 'ablated'")
    Bo = schema.obs_bandwidth(cfg)

    def obs_of(p, s, frames=None):
        if frames is None and deliver == "ablated":
            frames = jnp.zeros((B, A, A, Bo), jnp.int32)
        if frames is None:
            return jax.vmap(lambda pp, ss: observe(jnp, cfg, public_params(pp), ss,
                                                   sensing=sensing_v3_jax(cfg, pp, ss)))(p, s)
        return jax.vmap(lambda pp, ss, ff: observe(jnp, cfg, public_params(pp), ss,
                                                   sensing=sensing_v3_jax(cfg, pp, ss, ff)))(p, s, frames)

    def take(tree, idx):
        return {k: jnp.take(v, idx, axis=0) for k, v in tree.items()}

    def zeros_acc():
        return {k: jnp.zeros((B, A), jnp.float32) for k in ("ret", "ein", "react", "chem")} | \
            {"len": jnp.zeros((B, A), jnp.int32)}

    def reach_sent(p, s1):
        from ..jaxb.core_v2 import delivery
        rch = jax.vmap(lambda pp, ss: delivery(cfg, pp, ss["cell_terrain"], ss["agent_pos"].astype(jnp.int32),
                                               ss["agent_alive"] != 0))(p, s1)
        sent = s1["agent_utter"].astype(jnp.int32) if Bw else s1["agent_signal"].astype(jnp.int32)[..., None]
        return rch, sent

    def reset(key):
        if order == "sequential":
            ordr = jnp.arange(P, dtype=jnp.int32)
        else:
            ordr = jax.random.permutation(key, P).astype(jnp.int32)
        idx = ordr[jnp.arange(B) % P]
        p, s = take(pool_p, idx), take(pool_s, idx)
        es = {"pool_p": pool_p, "pool_s": pool_s, "order": ordr, "next": jnp.asarray(B % P, jnp.int32),
              "params": p, "state": s, "t": jnp.zeros((B,), jnp.int32), "acc": zeros_acc(),
              "e0": s["agent_energy"], "slot_world": idx.astype(jnp.int32)}
        if K > 1:
            es["trial_ep"] = jnp.zeros((B,), jnp.int32)          # episodes completed in the slot's current trial
        return es, obs_of(p, s)

    def step(es, actions, utter=None, frames=None):
        p, s = es["params"], es["state"]
        if Bw:
            utter = jnp.zeros((B, A, Bw), jnp.int32) if utter is None else jnp.asarray(utter, jnp.int32)
            s1, ev = jaxb.batch_step(cfg, p, s, jnp.asarray(actions, jnp.int32), utter)
        else:
            s1, ev = jaxb.batch_step(cfg, p, s, jnp.asarray(actions, jnp.int32))
        rch, sent = reach_sent(p, s1)
        if callable(frames):                               # traced receiver-side filter of this tick's sent frames
            frames = frames(sent)
        r = signal(jnp, cfg, mode, s, s1)
        alive_prev = s["agent_alive"] > 0
        alive_next = s1["agent_alive"] > 0
        born = ev["born"] > 0
        t1 = es["t"] + 1
        horizon_hit = t1 >= horizon
        world_done = horizon_hit | (~jnp.any(alive_next, axis=-1) & (not respawn))
        agent_done = alive_prev & (~alive_next | horizon_hit[:, None])
        done = agent_done | world_done[:, None] | born
        vf = alive_prev.astype(jnp.float32)
        den = s1["agent_last_denergy"].astype(jnp.float32)
        acc = es["acc"]
        react_ok = ((s1["agent_last_action"] == react) & (s1["agent_last_ok"] > 0)) * vf
        chem = intake_energy(jnp, cfg, s, s1).astype(jnp.float32)
        acc = {"ret": acc["ret"] + r, "ein": acc["ein"] + jnp.maximum(den, 0.0) * vf,
               "react": acc["react"] + react_ok, "chem": acc["chem"] + chem,
               "len": acc["len"] + alive_prev.astype(jnp.int32)}
        info = {"valid": alive_prev, "ep_done": agent_done | (world_done[:, None] & alive_prev),
                "world_done": world_done, "born": born, "heard_count": ev["heard_count"],
                "ep_return": acc["ret"], "ep_len": acc["len"],
                "ep_energy_net": (s1["agent_energy"] - es["e0"]).astype(jnp.float32),
                "ep_energy_in": acc["ein"], "ep_react_ok": acc["react"], "ep_chem_net": acc["chem"],
                "chem_step": chem, "sent": sent, "reach": rch}
        acc = {kk: jnp.where(born, jnp.zeros_like(v), v) for kk, v in acc.items()}      # newborns: fresh episode
        e0 = jnp.where(born, s1["agent_energy"], es["e0"])
        if K > 1:
            new_idx, idx, nxt, trial_ep2 = _trial_slots(jnp, es, world_done, P, K, info)
        else:
            k = jnp.cumsum(world_done.astype(jnp.int32), dtype=jnp.int32) - 1
            new_idx = es["order"][(es["next"] + k) % P]
            idx = jnp.where(world_done, new_idx, es["slot_world"]).astype(jnp.int32)
            nxt = ((es["next"] + jnp.sum(world_done, dtype=jnp.int32)) % P).astype(jnp.int32)
        fresh_p, fresh_s = take(es["pool_p"], new_idx), take(es["pool_s"], new_idx)

        def sel(new, cur):
            m = world_done.reshape((B,) + (1,) * (cur.ndim - 1))
            return jnp.where(m, new, cur)

        p2 = {kk: sel(fresh_p[kk], p[kk]) for kk in p}
        s2 = {kk: sel(fresh_s[kk], s1[kk]) for kk in s1}
        wd = world_done[:, None]
        acc = {kk: jnp.where(wd, jnp.zeros_like(v), v) for kk, v in acc.items()}
        es2 = dict(es, params=p2, state=s2, t=jnp.where(world_done, 0, t1), acc=acc, next=nxt, slot_world=idx,
                   e0=jnp.where(wd, s2["agent_energy"], e0))
        if K > 1:
            es2["trial_ep"] = trial_ep2
        return es2, obs_of(p2, s2, frames), r, done, info

    return FunctionalEnv(n_worlds=B, n_agents=A, n_actions=schema.n_actions(cfg), obs_shapes=schema.obs_shapes(cfg),
                         reset=reset, step=step, horizon=int(horizon),
                         info_keys=V3_INFO_KEYS + ("sent", "reach") + (TRIAL_INFO_KEYS if K > 1 else ()),
                         utter_bandwidth=Bw, n_symbols=int(cfg.n_symbols), trial_episodes=K)


# ---------------------------------------------------------------------------------------------- reference backend
class _RefVecEnv:
    """Same semantics with crucible6.ref.step in a Python loop over worlds (tests, replay-grade checks)."""

    def __init__(self, cfg, pool, n_worlds, mode, horizon, order, signal_schedule=None):
        if mode not in MODES:
            raise ValueError(f"unknown signal mode {mode!r}")
        self.cfg, self.pool, self.B, self.mode, self.horizon, self.order_kind = cfg, pool, n_worlds, mode, horizon, order
        self.A, self.P = cfg.n_agents, len(pool)
        self.ramp = _ramp_steps(mode, signal_schedule)
        self.sig_steps = 0

    def _obs(self):
        cfg = self.cfg
        outs = [observe(np, cfg, public_params(p), s, solid=cell_solid(np, cfg, p, s)) for p, s in zip(self.params, self.state)]
        return {k: np.stack([o[k] for o in outs]) for k in ("grid", "vec")}

    def _load(self, b, w):
        self.params[b] = self.pool.params[w]
        self.state[b] = copy.deepcopy(self.pool.states[w])
        self.slot_world[b] = w

    def reset(self, key):
        self.order = _first_order(key, self.P, self.order_kind)
        self.params, self.state = [None] * self.B, [None] * self.B
        self.slot_world = np.zeros(self.B, np.int32)
        for b in range(self.B):
            self._load(b, int(self.order[b % self.P]))
        self.next = self.B % self.P
        self.t = np.zeros(self.B, np.int32)
        self.acc = {k: np.zeros((self.B, self.A), np.float32) for k in ("ret", "ein", "react", "chem")}
        self.acc["len"] = np.zeros((self.B, self.A), np.int32)
        self.e0 = np.stack([s["agent_energy"] for s in self.state])
        self.sig_steps = 0
        return self._obs()

    def step(self, actions):
        from .. import ref
        cfg, B = self.cfg, self.B
        actions = np.asarray(actions, np.int32)
        prev = self.state
        nxt = [ref.step(cfg, self.params[b], prev[b], actions[b])[0] for b in range(B)]
        stackp = {k: np.stack([s[k] for s in prev]) for k in ("agent_alive", "agent_energy")}
        stackn = {k: np.stack([s[k] for s in nxt]) for k in ("agent_alive", "agent_last_denergy", "agent_energy",
                                                             "agent_last_action", "agent_last_ok")}
        lam = None
        if self.ramp is not None:
            lam = np.float32(min(1.0, np.float32(self.sig_steps) / np.float32(max(self.ramp, 1)))) if self.ramp \
                else np.float32(1.0)
            self.sig_steps += 1
        r = signal(np, cfg, self.mode, stackp, stackn, lam=lam)
        alive_prev, alive_next = stackp["agent_alive"] > 0, stackn["agent_alive"] > 0
        t1 = self.t + 1
        horizon_hit = t1 >= self.horizon
        world_done = horizon_hit | ~alive_next.any(-1)
        done = (alive_prev & (~alive_next | horizon_hit[:, None])) | world_done[:, None]
        vf = alive_prev.astype(np.float32)
        den = stackn["agent_last_denergy"].astype(np.float32)
        a = self.acc
        a["ret"] = a["ret"] + r
        a["ein"] = a["ein"] + np.maximum(den, 0) * vf
        react_ok = ((stackn["agent_last_action"] == schema.a_react(cfg)) & (stackn["agent_last_ok"] > 0)) * vf
        chem = intake_energy(np, cfg, stackp, stackn).astype(np.float32)
        a["react"] = a["react"] + react_ok
        a["chem"] = a["chem"] + chem
        a["len"] = a["len"] + alive_prev.astype(np.int32)
        info = {"valid": alive_prev, "ep_done": done & alive_prev, "world_done": world_done,
                "ep_return": a["ret"].copy(), "ep_len": a["len"].copy(),
                "ep_energy_net": (stackn["agent_energy"] - self.e0).astype(np.float32),
                "ep_energy_in": a["ein"].copy(), "ep_react_ok": a["react"].copy(), "ep_chem_net": a["chem"].copy(),
                "chem_step": chem}
        self.state = nxt
        for b in range(B):
            if world_done[b]:
                self._load(b, int(self.order[self.next % self.P]))
                self.next = (self.next + 1) % self.P
                for k in a:
                    a[k][b] = 0
                self.e0[b] = self.state[b]["agent_energy"]
        self.t = np.where(world_done, 0, t1).astype(np.int32)
        return self._obs(), r, done, info


# ---------------------------------------------------------------------------------------------- v3 reference backend
class _RefVecEnvV3:
    """v3 worlds (contract v3 6) on the reference backend: ref.step3.step_v3 per world, observations from the reference
    env.observe v3 with the simulator-side sensing input (env.public.sensing_v3; optional receiver-side
    deliver_filter(b, sent) for the evaluation controls).

    step(actions[B, A], utter[B, A, Bw] or None) -> obs, r[B, A], done[B, A], info. Bw = the parallel bandwidth
    (None / ignored in emit mode, where EMIT ids are the channel). Episodes (respawn, contract v3 3.9): an agent's
    episode ends at its death or at the world horizon; a dead slot that is BORN again starts a new episode: done is
    also True on the birth tick (so the newborn's first action has first = True and a fresh recurrent state) and its
    accumulators and start energy restart. A world resets at the horizon, or when every agent is dead and respawn is
    off. info: valid, ep_done, world_done, born, heard_count (events, M13) and the episode totals of EP_KEYS."""

    def __init__(self, cfg, pool, n_worlds, mode, horizon, order, deliver_filter=None):
        if mode not in MODES:
            raise ValueError(f"unknown signal mode {mode!r}")
        self.cfg, self.pool, self.B, self.mode, self.horizon, self.order_kind = cfg, pool, n_worlds, mode, horizon, order
        self.A, self.P = cfg.n_agents, len(pool)
        self.Bw = schema.utter_bandwidth(cfg)
        self.deliver_filter = deliver_filter

    def _obs(self):
        from .public import sensing_v3
        cfg = self.cfg
        outs = []
        for b, (p, s) in enumerate(zip(self.params, self.state)):
            f = None if self.deliver_filter is None else (lambda sent, b=b: self.deliver_filter(b, sent))
            outs.append(observe(np, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s, deliver_filter=f)))
        return {k: np.stack([o[k] for o in outs]) for k in ("grid", "vec")}

    _load = _RefVecEnv._load

    def reset(self, key):
        return _RefVecEnv.reset(self, key)

    def step(self, actions, utter=None):
        from ..ref import step3
        cfg, B, A = self.cfg, self.B, self.A
        actions = np.asarray(actions, np.int32)
        if self.Bw:
            utter = np.zeros((B, A, self.Bw), np.int32) if utter is None else np.asarray(utter, np.int32)
            if utter.shape != (B, A, self.Bw):
                raise ValueError(f"utter must be int32[{B}, {A}, {self.Bw}], got {utter.shape}")
        prev = self.state
        from ..ref import step as ref_step              # v4 worlds: ref.step dispatches to step4.step_v4
        res = [ref_step(cfg, self.params[b], prev[b], actions[b], utter[b] if self.Bw else None)
               for b in range(B)]
        nxt = [r_[0] for r_ in res]
        ev = {k: np.stack([r_[1][k] for r_ in res]) for k in ("born", "heard_count")}
        keys = ("agent_alive", "agent_last_denergy", "agent_energy", "agent_last_action", "agent_last_ok",
                "agent_recv_energy", "agent_utter")
        stackp = {k: np.stack([s[k] for s in prev]) for k in keys}
        stackn = {k: np.stack([s[k] for s in nxt]) for k in keys}
        r = signal(np, cfg, self.mode, stackp, stackn)
        alive_prev, alive_next = stackp["agent_alive"] > 0, stackn["agent_alive"] > 0
        born = ev["born"] > 0
        t1 = self.t + 1
        horizon_hit = t1 >= self.horizon
        respawn = bool(cfg.m3.respawn)
        world_done = horizon_hit | (~alive_next.any(-1) & (not respawn))
        agent_done = alive_prev & (~alive_next | horizon_hit[:, None])
        done = agent_done | world_done[:, None] | born
        vf = alive_prev.astype(np.float32)
        den = stackn["agent_last_denergy"].astype(np.float32)
        a = self.acc
        a["ret"] = a["ret"] + r
        a["ein"] = a["ein"] + np.maximum(den, 0) * vf
        react_ok = ((stackn["agent_last_action"] == schema.a_react(cfg)) & (stackn["agent_last_ok"] > 0)) * vf
        chem = intake_energy(np, cfg, stackp, stackn).astype(np.float32)
        a["react"] = a["react"] + react_ok
        a["chem"] = a["chem"] + chem
        a["len"] = a["len"] + alive_prev.astype(np.int32)
        info = {"valid": alive_prev, "ep_done": agent_done | (world_done[:, None] & alive_prev),
                "world_done": world_done, "born": born, "heard_count": ev["heard_count"],
                "ep_return": a["ret"].copy(), "ep_len": a["len"].copy(),
                "ep_energy_net": (stackn["agent_energy"] - self.e0).astype(np.float32),
                "ep_energy_in": a["ein"].copy(), "ep_react_ok": a["react"].copy(), "ep_chem_net": a["chem"].copy(),
                "chem_step": chem,
                "sent": np.stack([step3.sent_frames(cfg, s) for s in nxt]).astype(np.int32),
                "reach": np.stack([step3.reach(cfg, self.params[b], nxt[b]).T for b in range(B)])}
        self.state = nxt
        for k in a:                                      # newborns start a fresh episode
            a[k][born] = 0
        self.e0 = np.where(born, stackn["agent_energy"], self.e0)
        for b in range(B):
            if world_done[b]:
                self._load(b, int(self.order[self.next % self.P]))
                self.next = (self.next + 1) % self.P
                for k in a:
                    a[k][b] = 0
                self.e0[b] = self.state[b]["agent_energy"]
        self.t = np.where(world_done, 0, t1).astype(np.int32)
        return self._obs(), r, done, info


# ---------------------------------------------------------------------------------------------- public class
class VecEnv:
    def __init__(self, cfg: WorldConfig, backend: str = "jax", n_worlds: int = 1, mode: str = "viability",
                 world_seeds=(), horizon: int | None = None, *, pool: WorldPool | None = None,
                 pool_size: int | None = None, order: str = "shuffle", workers: int = 8, cache_dir=None, log=None,
                 deliver_filter=None, deliver: str = "intact", signal_schedule=None, trial_episodes: int = 1,
                 evaluator_events=None):
        if pool is None:
            seeds = list(itertools.islice(iter(world_seeds), pool_size) if pool_size else world_seeds)
            if not seeds:
                raise ValueError("VecEnv needs world_seeds (or a prebuilt pool)")
            pool = WorldPool.build(cfg, seeds, workers=workers, cache_dir=cache_dir, log=log)
        if order not in ("shuffle", "sequential"):
            raise ValueError("order must be 'shuffle' or 'sequential'")
        self.cfg, self.pool, self.backend, self.mode = cfg, pool, backend, mode
        self.n_worlds, self.n_agents = int(n_worlds), cfg.n_agents
        from .observe import shapes as obs_shapes
        self.n_actions, self.obs_shapes = schema.n_actions(cfg), obs_shapes(cfg)
        self.horizon = int(horizon if horizon is not None else cfg.horizon)
        self.order = order
        self.trial_episodes = _check_trials(trial_episodes)   # k-episode same-world trials (jax backend)
        self.evaluator_events = bool(evaluator_events)          # evaluator-side event stream in info["ev"]
        if evaluator_events and (backend != "jax" or getattr(cfg, "m3", None) is not None):
            raise NotImplementedError("evaluator_events: jax backend, v1 worlds")
        if self.trial_episodes > 1 and backend != "jax":
            raise NotImplementedError("trial_episodes > 1 is implemented on the jax backend only")
        self.v3 = getattr(cfg, "m3", None) is not None
        # factorised v3 action space (contract v3 6): one action head + utter_bandwidth symbol heads over 0..S
        self.utter_bandwidth = schema.utter_bandwidth(cfg)
        self.n_symbols = int(cfg.n_symbols)
        if self.v3:
            if mode == "priced_intake" or signal_schedule is not None:
                raise ValueError("priced_intake is a v1 signal (D6-68)")
            if backend == "ref":
                if deliver == "ablated":
                    if deliver_filter is not None:
                        raise ValueError("deliver='ablated' and a deliver_filter are exclusive")
                    deliver_filter = lambda b, sent: np.zeros_like(sent)           # noqa: E731 (receivers: silence)
                elif deliver != "intact":
                    raise ValueError("deliver must be 'intact' or 'ablated'")
                self._fe = None
                self._impl = _RefVecEnvV3(cfg, pool, self.n_worlds, mode, self.horizon, order, deliver_filter)
                return
            if backend != "jax":
                raise ValueError(f"unknown backend {backend!r} (jax | ref)")
            if deliver_filter is not None:
                raise ValueError("deliver_filter (evaluation controls) runs on backend='ref'")
            if getattr(cfg, "m2", None) is None:
                raise NotImplementedError("jaxb implements v3 on a v2 base only (cfg.m2 set); use backend='ref'")
            self._fe = make_functional_v3(cfg, pool, self.n_worlds, mode, self.horizon, order, deliver=deliver,
                                          trial_episodes=self.trial_episodes)
            self._impl = ObjectEnv(self._fe)
            return
        if backend == "jax":
            self._fe = make_functional(cfg, pool, self.n_worlds, mode, self.horizon, order, signal_schedule,
                                       trial_episodes=self.trial_episodes, evaluator_events=evaluator_events)
            self._impl = ObjectEnv(self._fe)
        elif backend == "ref":
            self._fe = None
            self._impl = _RefVecEnv(cfg, pool, self.n_worlds, mode, self.horizon, order, signal_schedule)
        else:
            raise ValueError(f"unknown backend {backend!r} (jax | ref)")

    def functional(self) -> FunctionalEnv:
        if self._fe is None:
            raise ValueError("functional() needs backend='jax'")
        return self._fe

    def reset(self, key):
        return self._impl.reset(key)

    def step(self, actions, utter=None):
        if self.v3:
            B, A, Bw = self.n_worlds, self.n_agents, self.utter_bandwidth
            if Bw:
                utter = np.zeros((B, A, Bw), np.int32) if utter is None else np.asarray(utter, np.int32)
                if utter.shape != (B, A, Bw):
                    raise ValueError(f"utter must be int32[{B}, {A}, {Bw}], got {utter.shape}")
                if (utter < 0).any() or (utter > self.n_symbols).any():
                    raise ValueError(f"utterance symbols must be in [0, {self.n_symbols}] (0 = silent)")
            elif utter is not None and np.size(utter):
                raise ValueError("emit mode: the channel is the EMIT action; utter must be None")
            else:
                utter = None
            return self._impl.step(actions, utter)
        if utter is not None:
            raise ValueError("utter exists only in v3 worlds")
        return self._impl.step(actions)
