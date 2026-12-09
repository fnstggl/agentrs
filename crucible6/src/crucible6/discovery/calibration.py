"""Learnability calibration of the discovery families (WS-FAM; DISCOVERY_DIRECTIVE Part III 14).

For every family and mechanism type this module establishes, on evaluator-side development worlds:

1. **physically possible**: the privileged feasibility reference (gen.disc.controllers.privileged, which reads the
   hidden record and the full state) triggers the mechanism with relaxed resources (energy at the cap, 4x horizon);
2. **reachable from ordinary initial conditions**: the same controller from state0 (own position, empty carry,
   initial energy, the normal horizon), and its control (the causal intervention replaced by WAIT) does not;
3. **observable**: the observation-only reference experimenter (gen.disc.controllers.ObsExperimenter: ONLY the
   learner observation env.observe + declared action ids and costs) perceives a consequence that the evaluator's
   detector confirms; run type-informed (the type's protocol) and type-blind (every protocol);
4. **identifiable through feasible interventions**: the experimenter's protocol, run in the true world and in each
   alternative-hypothesis world (same layout; the hidden law changed: another species in a role, another threshold),
   yields different learner observation streams -> the hypotheses are distinguishable by that intervention protocol;
   the threshold resolution is reported;
5. **discoverable within budget**: the probability that a uniform-random policy, and a random policy with a declared
   survival heuristic, triggers the mechanism (and that some agent observes it) within N real agent transitions,
   N = 1e3 ... 1e7, from batched jaxb rollouts over a pool, with exact CIs; analytic extrapolation where the
   episode-level rate is the only thing that matters.

SCRIPTED AND PRIVILEGED CONTROLLERS ARE FEASIBILITY REFERENCES ONLY, NEVER EVIDENCE OF DISCOVERY. Random-policy
rates are the null reference for discovery-efficiency claims; they are not learner results.

Transition accounting (Part III 11): one real agent-environment transition = one alive agent acting for one tick.
A world-episode of A agents contributes the sum of its agents' alive ticks. Every world-episode starts from a pool
world's state0 (the next world of a shuffled cycle) and ends at the horizon or when every agent is dead.

Policies (declared; neither reads anything but the observation and the declared action table):
* ``uniform``: every action id of the configuration with equal probability, every tick (v1 worlds have no separate
  utterance channel; EMIT ids are part of the uniform draw). v3+ worlds: utterances silent.
* ``random_survival``: uniform over the physical action ids except EMIT (silent), and while the agent's own observed
  energy is below a reserve (one third of the initial energy) uniform over the actions that cost at most 1 and move
  no energy out of the body (WAIT, TURN_L, TURN_R, GRASP(k), RELEASE(k), REACT; MEASURE / READ in v4 worlds).
* ``categorical``: i.i.d. actions from a given distribution over action ids (used to replay a learner's measured
  action marginal in the L2 case study).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np

CAL_SCHEMA = "crucible6/disc-calibration/v1"
BUDGETS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000)
LABEL_NOTE = ("scripted and privileged controllers are feasibility references only, never evidence of discovery; "
              "random-policy rates are null references, not learner results")


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def p_within_analytic(q: float, Lbar: float, N: float) -> float:
    """P(at least one triggering world-episode among the floor(N / Lbar) whole episodes in N transitions), episodes
    i.i.d. with trigger probability q. A lower bound on P(first trigger within N) (the partial last episode is
    ignored)."""
    m = math.floor(N / Lbar) if Lbar > 0 else 0
    if q <= 0 or m <= 0:
        return 0.0
    if q >= 1:
        return 1.0
    return 1.0 - math.exp(m * math.log1p(-q))


def p_within_renewal(L: np.ndarray, first: np.ndarray, N: int, n_streams: int, seed: int) -> float:
    """Monte Carlo renewal estimate: streams of i.i.d. resampled world-episodes (transitions L_i; first trigger at
    transition offset first_i, or -1); P(the first trigger occurs within the first N transitions of a stream)."""
    rng = np.random.default_rng(seed)
    n = len(L)
    M = int(math.ceil(N / max(1, int(L.min())))) + 1
    hit = 0
    step = max(1, min(n_streams, 4_000_000 // max(M, 1)))
    for s0 in range(0, int(n_streams), step):
        m = min(step, int(n_streams) - s0)
        idx = rng.integers(0, n, size=(m, M))
        Ls, fs = L[idx], first[idx]
        start = np.cumsum(Ls, axis=1) - Ls
        hit += int(np.any((fs >= 0) & (start + fs <= N), axis=1).sum())
    return hit / n_streams


def discoverability_table(L: np.ndarray, first: np.ndarray, budgets=BUDGETS, n_streams: int = 2000,
                          seed: int = 0) -> list[dict]:
    """Per budget N: P(first trigger within N transitions) with (i) the Monte Carlo renewal estimate over the
    measured episodes (for N <= 1e5) and (ii) the analytic whole-episode estimate with its 95% interval from the
    exact (Clopper-Pearson) interval of the per-episode trigger probability."""
    n = len(L)
    k = int((first >= 0).sum())
    q = k / n if n else 0.0
    lo, hi = clopper_pearson(k, n) if n else (0.0, 1.0)
    Lbar = float(L.mean()) if n else float("nan")
    out = []
    for N in budgets:
        row = {"N": int(N), "analytic": p_within_analytic(q, Lbar, N),
               "analytic_ci95": [p_within_analytic(lo, Lbar, N), p_within_analytic(hi, Lbar, N)]}
        if N <= 100_000 and n:
            row["renewal_mc"] = p_within_renewal(L, first, int(N), n_streams, seed + int(N))
            row["renewal_mc_se"] = math.sqrt(max(row["renewal_mc"] * (1 - row["renewal_mc"]), 1e-12) / n_streams)
        out.append(row)
    return out


def summarise_episodes(L: np.ndarray, first: np.ndarray, first_obs: np.ndarray) -> dict:
    n = len(L)
    k = int((first >= 0).sum())
    ko = int((first_obs >= 0).sum())
    tot = float(L.sum())
    out = {"world_episodes": n, "transitions": tot, "mean_transitions_per_episode": float(L.mean()) if n else None,
           "episodes_triggered": k, "episodes_observed": ko,
           "q_trigger": k / n if n else None, "q_trigger_ci95": list(clopper_pearson(k, n)) if n else None,
           "q_observed": ko / n if n else None, "q_observed_ci95": list(clopper_pearson(ko, n)) if n else None,
           "rate_per_transition": k / tot if tot else None,
           "rate_per_transition_ci95": [x * n / tot for x in clopper_pearson(k, n)] if tot else None}
    if k:
        out["expected_transitions_to_first_trigger"] = tot / k
        out["median_first_offset_in_triggering_episode"] = float(np.median(first[first >= 0]))
    else:
        out["expected_transitions_to_first_trigger_lower_bound_95"] = tot / 3.0   # rule of three
    return out


# ------------------------------------------------------------------------------------------------ per-world checks
def world_checks(world, identify: bool = True, n_alt_species: int = 3) -> dict:
    """possible / reachable / control / observable (type-informed and type-blind) / identifiable for one world."""
    from ..gen.disc import controllers as CT
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    out = {"family": world.family, "seed_used": world.seed_used, "mtype": rec["mtype"]}
    A = cfg.n_agents
    poss = [CT.privileged(cfg, p, s0, rec, j, energy=cfg.agent_energy_cap, horizon=4 * cfg.horizon) for j in range(A)]
    reach = [CT.privileged(cfg, p, s0, rec, j) for j in range(A)]
    ctrl = [CT.privileged(cfg, p, s0, rec, j, control=True) for j in range(A)]
    out["possible"] = any(r["success"] for r in poss)
    out["reachable"] = any(r["success"] for r in reach)
    ok = [r for r in reach if r["success"]]
    if ok:
        b = min(ok, key=lambda r: r["tick"])
        out["reach_best"] = {k: b[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")}
    out["control_clean"] = not any(r["success"] or r["any_trigger"] for r in ctrl)
    proto = protocol_of(rec)
    relaxed = dict(energy=cfg.agent_energy_cap, horizon=4 * cfg.horizon)
    pp = dict(rec.get("protocol_params", {}))     # A v2: longer heating (its thresholds reach the one-agent peak)
    obs_inf = [CT.ObsExperimenter(cfg, p, s0, rec, j, protocols=proto, **relaxed, **pp).experiment() for j in range(A)]
    obs_life = [CT.ObsExperimenter(cfg, p, s0, rec, j, protocols=proto, **pp).experiment() for j in range(A)]
    blind = ("react", "heat", "mix") if rec["family_letter"] == "A" else ("react", "heat", "mix", "mixheat",
                                                                           "heatcells")
    obs_blind = [CT.ObsExperimenter(cfg, p, s0, rec, j, protocols=blind, stop_on_first=False, **pp,
                                    **relaxed).experiment() for j in range(A)]
    out["observable"] = any(o["confirmed"] for o in obs_inf)
    out["observable_one_life"] = any(o["confirmed"] for o in obs_life)
    out["observable_type_blind"] = any(o["confirmed"] for o in obs_blind)
    out["observable_type_blind_any_manifestation"] = any(o["confirmed_any"] for o in obs_blind)
    out["obs_false_positive"] = any(o["false_positive"] for o in obs_inf + obs_life + obs_blind)
    oi = [o for o in obs_life if o["confirmed"]]
    if oi:
        out["obs_one_life_ticks"] = min(o["ticks_run"] for o in oi)
    if identify:
        out["identifiability"] = identifiability(world, n_alt_species=n_alt_species)
    return out


def protocol_of(rec) -> tuple:
    m = rec["mtype"]
    if m == "intake":
        return ("react",)
    if m in ("thermal", "ignition"):
        return ("heat",)
    if m in ("mixing", "catalysis"):
        return ("mix",)
    if m in ("mixheat", "catheat"):
        return ("mixheat",)
    if m == "position":
        return ("heatcells",)
    return ("react", "heat", "mix")


def _obs_stream(cfg, params, state0, rec, slot, protocols) -> tuple:
    """Run the experimenter (relaxed resources: energy at the cap, 4x horizon) and return the hash of its
    learner-visible observation stream (and its result)."""
    from ..gen.disc import controllers as CT
    ex = CT.ObsExperimenter(cfg, params, state0, rec, slot, protocols=protocols, **dict(rec.get("protocol_params", {})),
                            energy=cfg.agent_energy_cap,
                            horizon=4 * cfg.horizon)
    h = hashlib.sha256()
    orig = ex.run.step

    def step(a):
        d = orig(a)
        o = CT.learner_obs(cfg, params, ex.run.s)
        h.update(np.asarray(o["grid"][slot]).tobytes())
        h.update(np.asarray(o["vec"][slot]).tobytes())
        return d
    ex.run.step = step
    res = ex.experiment()
    return h.hexdigest(), res


def alternatives(world, n_alt_species: int = 3) -> list[dict]:
    """Alternative hypotheses about the hidden law (evaluator-side): another present species in each role (same
    threshold) and, for thresholds, T + delta for delta in +-{1, 2, 4, 8}. Each is (name, params)."""
    from ..gen.draws import Draws
    from .. import rng
    from ..gen.disc.common import PH_ALT
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    K = cfg.chemistry.n_species
    present = [k for k in range(K) if int(np.asarray(s0["cell_matter"])[:, :, k].sum()) > 0]
    roles = rec["roles"]
    d = Draws(world.seed_used, rng.STREAM_GEN, PH_ALT)
    out = []
    reac = np.asarray(p["rx_reactants"][0]).copy()
    for role in [r for r in ("X", "Y", "C") if r in roles]:
        cur = int(roles[role])
        cand = [k for k in present if k != cur and k not in [int(roles[o]) for o in ("X", "Y", "C") if o in roles]]
        for i in d.sample(len(cand), n_alt_species):
            k = cand[i]
            q = {kk: np.array(v, copy=True) for kk, v in p.items()}
            if role == "C":
                q["rx_catalyst"][0] = k
            else:
                r2 = reac.copy()
                r2[k], r2[cur] = r2[cur], 0
                q["rx_reactants"][0] = r2
            out.append({"name": f"{role}->{k}", "kind": "role", "params": q})
    T = rec["hidden_parameters"].get("threshold")
    if T is not None:
        for delta in (-8, -4, -2, -1, 1, 2, 4, 8):
            q = {kk: np.array(v, copy=True) for kk, v in p.items()}
            q["rx_activation"][0] = int(T) + delta
            out.append({"name": f"T{delta:+d}", "kind": "threshold", "delta": delta, "params": q})
    return out


def identifiability(world, n_alt_species: int = 3) -> dict:
    """Whether the type-informed observation-only protocol distinguishes the true law from each alternative (by the
    learner-visible observation stream of the slot that discovers it in the true world)."""
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    proto = protocol_of(rec)
    slot, truth = None, None
    for j in range(cfg.n_agents):
        h, res = _obs_stream(cfg, p, s0, rec, j, proto)
        if res["confirmed"]:
            slot, truth = j, h
            break
    if slot is None:
        return {"protocol": list(proto), "evaluated": False, "reason": "protocol does not reveal the mechanism"}
    rows = []
    for alt in alternatives(world, n_alt_species):
        h, _ = _obs_stream(cfg, alt["params"], s0, rec, slot, proto)
        rows.append({"name": alt["name"], "kind": alt["kind"], "delta": alt.get("delta"),
                     "distinguished": h != truth})
    roles_ok = all(r["distinguished"] for r in rows if r["kind"] == "role")
    th = [r for r in rows if r["kind"] == "threshold"]
    res = None
    if th:
        und = [abs(r["delta"]) for r in th if not r["distinguished"]]
        res = (max(und) if und else 0)
    return {"protocol": list(proto), "evaluated": True, "slot": slot, "n_alternatives": len(rows),
            "roles_identified": roles_ok, "all_distinguished": all(r["distinguished"] for r in rows),
            "threshold_max_undistinguished_delta": res, "alternatives": rows}


# ------------------------------------------------------------------------------------------------ random rollouts
def make_policy(cfg, kind: str, probs=None):
    """jax policy(key, state_b) -> actions int32[B, A] (reads only the agents' own energy, = observation vec[0])."""
    import jax
    import jax.numpy as jnp
    from .. import schema
    nA = schema.n_actions(cfg)
    if kind == "uniform":
        def pol(key, s):
            B, A = s["agent_alive"].shape
            return jax.random.randint(key, (B, A), 0, nA, dtype=jnp.int32)
        return pol
    if kind == "random_survival":
        names = [schema.decode_action(cfg, a)[0] for a in range(nA)]
        costs = schema.action_cost_table(cfg)
        phys = np.array([n not in ("EMIT",) for n in names])
        cheap = np.array([n in ("WAIT", "TURN_L", "TURN_R", "GRASP", "RELEASE", "REACT", "MEASURE", "READ")
                          and costs[a] <= 1 for a, n in enumerate(names)])
        reserve = cfg.agent_energy_init // 3
        lg_all = jnp.where(jnp.asarray(phys), 0.0, -jnp.inf)
        lg_low = jnp.where(jnp.asarray(cheap & phys), 0.0, -jnp.inf)

        def pol(key, s):
            low = (s["agent_energy"] < reserve)[..., None]
            lg = jnp.where(low, lg_low, lg_all)
            return jax.random.categorical(key, lg).astype(jnp.int32)
        return pol
    if kind == "categorical":
        lg = jnp.log(jnp.asarray(np.asarray(probs, np.float64)) + 1e-30)

        def pol(key, s):
            B, A = s["agent_alive"].shape
            return jax.random.categorical(key, lg, shape=(B, A)).astype(jnp.int32)
        return pol
    raise ValueError(kind)


def random_rollouts(cfg, pool, record, policy: str, total_transitions: float, n_slots: int = 1024, seed: int = 0,
                    horizon: int | None = None, chunk: int = 128, probs=None, detector=None, log=None) -> dict:
    """Batched jaxb rollouts of ``policy`` over the pool (shuffled cycle; every world-episode starts at a pool
    world's state0), until at least ``total_transitions`` agent transitions. ``record`` gives the detector (all pool
    worlds must share its kind and reaction index). Returns per world-episode arrays: L (transitions), first (the
    transition offset, within the episode, of the first trigger, or -1), first_obs (same for an observed trigger),
    world (pool index), and the stream id of each episode (for direct per-stream estimates)."""
    import jax
    import jax.numpy as jnp
    from .. import jaxb
    from ..gen.disc.detect import jax_detector
    H = int(cfg.horizon if horizon is None else horizon)
    B, A, P = int(n_slots), cfg.n_agents, len(pool)
    pool_p = {k: jnp.asarray(v) for k, v in pool.padded_params().items()}
    pool_s = {k: jnp.asarray(v) for k, v in pool.stacked_states().items()}
    det = detector if detector is not None else jax_detector(cfg, record)
    pol = make_policy(cfg, policy, probs)
    from .. import schema
    Bw = schema.utter_bandwidth(cfg)

    def take(tree, idx):
        return {k: jnp.take(v, idx, axis=0) for k, v in tree.items()}

    def tick(carry, key):
        es = carry
        k1, k2 = jax.random.split(key)
        s, p = es["s"], es["p"]
        a = pol(k1, s)
        if Bw:
            s1, ev = jaxb.batch_step(cfg, p, s, a, jnp.zeros((B, A, Bw), jnp.int32))
        else:
            s1, ev = jaxb.batch_step(cfg, p, s, a)
        nv = jnp.sum(s["agent_alive"] > 0, axis=-1).astype(jnp.int64)
        trig, seen, cum, stg = det(p, s, s1, ev, es["cum"])
        L = es["L"] + nv
        first = jnp.where((es["first"] < 0) & trig, L, es["first"])
        fobs = jnp.where((es["fobs"] < 0) & seen, L, es["fobs"])
        fstg = jnp.where((es["fstg"] < 0) & stg, L, es["fstg"])
        t1 = es["t"] + 1
        done = (t1 >= H) | ~jnp.any(s1["agent_alive"] > 0, axis=-1)
        out = (done, L, first, fobs, fstg, es["w"])
        kk = jnp.cumsum(done.astype(jnp.int32)) - 1
        nidx = es["order"][(es["next"] + kk) % P].astype(jnp.int32)
        fresh_p, fresh_s = take(pool_p, nidx), take(pool_s, nidx)

        def sel(new, cur):
            m = done.reshape((B,) + (1,) * (cur.ndim - 1))
            return jnp.where(m, new, cur)
        es2 = {"p": {q: sel(fresh_p[q], p[q]) for q in p}, "s": {q: sel(fresh_s[q], s1[q]) for q in s1},
               "t": jnp.where(done, 0, t1), "L": jnp.where(done, 0, L), "first": jnp.where(done, -1, first),
               "fobs": jnp.where(done, -1, fobs), "fstg": jnp.where(done, -1, fstg),
               "cum": jnp.where(done[:, None], 0, cum), "w": jnp.where(done, nidx, es["w"]),
               "next": ((es["next"] + jnp.sum(done.astype(jnp.int32))) % P).astype(jnp.int32), "order": es["order"]}
        return es2, out

    @jax.jit
    def run_chunk(es, key):
        return jax.lax.scan(tick, es, jax.random.split(key, chunk))

    key = jax.random.PRNGKey(int(seed))
    key, k0 = jax.random.split(key)
    order = jax.random.permutation(k0, P).astype(jnp.int32)
    idx = order[jnp.arange(B) % P]
    es = {"p": take(pool_p, idx), "s": take(pool_s, idx), "t": jnp.zeros(B, jnp.int32),
          "L": jnp.zeros(B, jnp.int64), "first": jnp.full(B, -1, jnp.int64), "fobs": jnp.full(B, -1, jnp.int64),
          "fstg": jnp.full(B, -1, jnp.int64), "cum": jnp.zeros((B, A), jnp.int64),
          "w": idx, "next": jnp.asarray(B % P, jnp.int32), "order": order}
    Ls, Fs, Os, Gs, Ws, Ss = [], [], [], [], [], []
    total, t0 = 0, time.time()
    slots = np.arange(B)
    while total < total_transitions:
        key, kc = jax.random.split(key)
        es, (done, L, first, fobs, fstg, w) = run_chunk(es, kc)
        done, L, first, fobs, fstg, w = (np.asarray(x) for x in (done, L, first, fobs, fstg, w))
        m = done
        Ls.append(L[m])
        Fs.append(first[m])
        Os.append(fobs[m])
        Gs.append(fstg[m])
        Ws.append(w[m])
        Ss.append(np.broadcast_to(slots, done.shape)[m])
        total += int(L[m].sum())
        if log:
            log(f"{policy}: {total:,} transitions in completed episodes, {time.time() - t0:.0f}s")
    return {"L": np.concatenate(Ls).astype(np.int64), "first": np.concatenate(Fs).astype(np.int64),
            "first_obs": np.concatenate(Os).astype(np.int64), "first_stage": np.concatenate(Gs).astype(np.int64),
            "world": np.concatenate(Ws).astype(np.int64),
            "stream": np.concatenate(Ss).astype(np.int64), "wall_seconds": time.time() - t0,
            "n_slots": B, "horizon": H, "policy": policy}


def event_rollouts(cfg, pool, events_fn, policy: str, total_transitions: float, n_slots: int = 1024, seed: int = 0,
                   horizon: int | None = None, chunk: int = 128, probs=None, aux=None, log=None,
                   max_seconds: float | None = None) -> dict:
    """Generic batched jaxb rollouts with several named per-world events. ``events_fn(p, s0, s1, ev, aux_b, mem)``
    -> ({name: bool[B]}, mem') where ``mem`` is int64 [B, A] per-agent episode memory (zeros at each episode
    start) and ``aux_b`` the per-world auxiliary arrays (``aux``: {name: array [P, ...]}, indexed like the pool).
    Episodes end at the ABSOLUTE tick ``horizon`` (pool states may start at tick > 0: staged starts) or when every
    agent is dead. Returns per world-episode L and, per event, the transition offset of its first occurrence (-1)."""
    import jax
    import jax.numpy as jnp
    from .. import jaxb, schema
    H = int(cfg.horizon if horizon is None else horizon)
    B, A, P = int(n_slots), cfg.n_agents, len(pool)
    pool_p = {k: jnp.asarray(v) for k, v in pool.padded_params().items()}
    pool_s = {k: jnp.asarray(v) for k, v in pool.stacked_states().items()}
    pool_x = {k: jnp.asarray(v) for k, v in (aux or {}).items()}
    pol = make_policy(cfg, policy, probs)
    Bw = schema.utter_bandwidth(cfg)

    def take(tree, idx):
        return {k: jnp.take(v, idx, axis=0) for k, v in tree.items()}

    probe = None

    def tick(es, key):
        s, p, x = es["s"], es["p"], es["x"]
        a = pol(key, s)
        if Bw:
            s1, ev = jaxb.batch_step(cfg, p, s, a, jnp.zeros((B, A, Bw), jnp.int32))
        else:
            s1, ev = jaxb.batch_step(cfg, p, s, a)
        nv = jnp.sum(s["agent_alive"] > 0, axis=-1).astype(jnp.int64)
        evs, mem = events_fn(p, s, s1, ev, x, es["mem"])
        L = es["L"] + nv
        first = {k: jnp.where((es["first"][k] < 0) & evs[k], L, es["first"][k]) for k in es["first"]}
        done = (s1["tick"] >= H) | ~jnp.any(s1["agent_alive"] > 0, axis=-1)
        out = (done, L, first, es["w"])
        kk = jnp.cumsum(done.astype(jnp.int32)) - 1
        nidx = es["order"][(es["next"] + kk) % P].astype(jnp.int32)
        fp, fs, fx = take(pool_p, nidx), take(pool_s, nidx), take(pool_x, nidx)

        def sel(new, cur):
            m = done.reshape((B,) + (1,) * (cur.ndim - 1))
            return jnp.where(m, new, cur)
        es2 = {"p": {q: sel(fp[q], p[q]) for q in p}, "s": {q: sel(fs[q], s1[q]) for q in s1},
               "x": {q: sel(fx[q], x[q]) for q in x}, "L": jnp.where(done, 0, L),
               "first": {k: jnp.where(done, -1, v) for k, v in first.items()},
               "mem": jnp.where(done[:, None], 0, mem), "w": jnp.where(done, nidx, es["w"]),
               "next": ((es["next"] + jnp.sum(done.astype(jnp.int32))) % P).astype(jnp.int32),
               "order": es["order"]}
        return es2, out

    key = jax.random.PRNGKey(int(seed))
    key, k0 = jax.random.split(key)
    order = jax.random.permutation(k0, P).astype(jnp.int32)
    idx = order[jnp.arange(B) % P]
    # the event names: evaluate events_fn once on the initial batch
    p0, s0, x0 = take(pool_p, idx), take(pool_s, idx), take(pool_x, idx)
    a0 = jnp.zeros((B, A), jnp.int32)
    s1_, ev_ = (jaxb.batch_step(cfg, p0, s0, a0, jnp.zeros((B, A, Bw), jnp.int32)) if Bw else
                jaxb.batch_step(cfg, p0, s0, a0))
    names = sorted(events_fn(p0, s0, s1_, ev_, x0, jnp.zeros((B, A), jnp.int64))[0])
    es = {"p": p0, "s": s0, "x": x0, "L": jnp.zeros(B, jnp.int64),
          "first": {k: jnp.full(B, -1, jnp.int64) for k in names}, "mem": jnp.zeros((B, A), jnp.int64),
          "w": idx, "next": jnp.asarray(B % P, jnp.int32), "order": order}

    @jax.jit
    def run_chunk(es, key):
        return jax.lax.scan(tick, es, jax.random.split(key, chunk))
    Ls, Ws, Ss = [], [], []
    Fs = {k: [] for k in names}
    total, t0 = 0, time.time()
    slots = np.arange(B)
    while total < total_transitions:
        if max_seconds is not None and time.time() - t0 > max_seconds:
            break
        key, kc = jax.random.split(key)
        es, (done, L, first, w) = run_chunk(es, kc)
        done, L, w = np.asarray(done), np.asarray(L), np.asarray(w)
        Ls.append(L[done])
        Ws.append(w[done])
        Ss.append(np.broadcast_to(slots, done.shape)[done])
        for k in names:
            Fs[k].append(np.asarray(first[k])[done])
        total += int(L[done].sum())
        if log:
            log(f"{policy}: {total:,} transitions in completed episodes, {time.time() - t0:.0f}s")
    return {"L": np.concatenate(Ls).astype(np.int64), "first": {k: np.concatenate(v).astype(np.int64)
                                                                  for k, v in Fs.items()},
            "world": np.concatenate(Ws).astype(np.int64), "stream": np.concatenate(Ss).astype(np.int64),
            "wall_seconds": time.time() - t0, "n_slots": B, "horizon": H, "policy": policy}


# ------------------------------------------------------------------------------------------------ chain stages
CHAIN_EVENTS = ("grasp_reactant", "kit", "loaded", "fire", "fuel", "credit", "measure")
CHAIN_STAGES = ("start", "kit", "lab", "loaded", "fire", "fuel")


def chain_events(cfg):
    """Stage events of a fuel chain (family C rungs and gen.l2 worlds), per world-episode, from per-world auxiliary
    arrays (``chain_aux_*``): grasp_reactant (an agent carries a unit of r*'s reactants or catalyst), kit (an agent
    carries one reactant set of r* plus its catalyst), loaded (a cell not loaded at the episode start holds one set
    plus the catalyst), fire (r* fires in a cell: fuel made), fuel (an agent carries the fuel the burning reaction
    needs with no credit debt, i.e. not fuel it made itself by REACTing r*), credit (an agent's cumulative credited chemistry over REACTs of the credit set turns positive), measure
    (any MEASURE action; v4 worlds)."""
    import jax.numpy as jnp
    from .. import schema
    from ..env.signals import intake_energy
    rc = schema.a_react(cfg)
    if getattr(cfg, "m4", None) is not None:
        d0, Q = schema.v3_n_actions(cfg), schema.n_quantities(cfg)
    else:
        d0, Q = schema.n_actions(cfg), 0

    def f(p, s0, s1, ev, x, cum):
        a0 = s0["agent_alive"] > 0
        carry = s1["agent_carry"].astype(jnp.int64)
        kit1 = x["kit1"][:, None, :]
        grasp_r = jnp.any(jnp.any((carry > 0) & (kit1 > 0), -1) & a0, -1)
        kit = jnp.any(jnp.all(carry >= kit1, -1) & a0, -1)
        m = s1["cell_matter"].astype(jnp.int64)
        cat = x["catT"]
        catm = jnp.take_along_axis(m, jnp.clip(cat, 0, None)[:, None, None, None], axis=-1)[..., 0]
        catok = (cat < 0)[:, None, None] | (catm >= 1)
        loaded = jnp.any(jnp.all(m >= x["reacT"][:, None, None, :], -1) & catok & ~x["loaded0"], axis=(1, 2))
        fire = jnp.take_along_axis(ev["rx_cell_count"], x["target"][:, None].astype(jnp.int32), axis=1)[:, 0] > 0
        dc = s1["agent_carry"].astype(jnp.int64) - s0["agent_carry"].astype(jnp.int64)          # [B, A, K]
        d = (p["rx_products"] - p["rx_reactants"]).astype(jnp.int64)                             # [B, R, K]
        ok = a0 & (s1["agent_last_action"] == rc) & (s1["agent_last_ok"] > 0)
        applied = jnp.all(dc[:, :, None, :] == d[:, None, :, :], -1) & ok[:, :, None]           # [B, A, R]
        counted = jnp.any(applied & x["cmask"][:, None, :], -1)
        credit = intake_energy(jnp, cfg, s0, s1).astype(jnp.int64)
        cum2 = cum + jnp.where(counted, credit, 0)
        succ = jnp.any((cum <= 0) & (cum2 > 0), -1)
        # fuel carried WITHOUT a credit debt: fuel made by the agent's own REACT of r* (the ungated route) leaves its
        # cumulative credit negative, so this counts fuel that came from a cell (r* fired there)
        fuel = jnp.any(jnp.all(carry >= x["fuel"][:, None, :], -1) & a0 & (cum2 >= 0) &
                       jnp.any(x["fuel"] > 0, -1)[:, None], -1)
        la = s1["agent_last_action"]
        measure = jnp.any(a0 & (la >= d0) & (la < d0 + Q), -1)
        return {"grasp_reactant": grasp_r, "kit": kit, "loaded": loaded, "fire": fire, "fuel": fuel,
                "credit": succ, "measure": measure}, cum2
    return f


def chain_aux(cfg, params, state, target: int, catalyst: int, fuel: dict, credit_reactions) -> dict:
    """Per-world arrays for ``chain_events``: r* (target), its reactant set and catalyst, the fuel units the burning
    reaction needs ({species: units}), the credit reaction set, and the cells already loaded in ``state``."""
    from ..jaxb.layout import r_max
    K = cfg.chemistry.n_species
    reac = np.asarray(params["rx_reactants"][target]).astype(np.int64)
    kit1 = reac.copy()
    if catalyst >= 0:
        kit1[catalyst] = max(kit1[catalyst], 1)
    fv = np.zeros(K, np.int64)
    for k, n in fuel.items():
        fv[int(k)] = int(n)
    cm = np.zeros(r_max(cfg), bool)
    for g in credit_reactions:
        cm[int(g)] = True
    m = np.asarray(state["cell_matter"]).astype(np.int64)
    loaded0 = np.all(m >= reac[None, None, :], -1) & ((catalyst < 0) | (m[:, :, max(catalyst, 0)] >= 1))
    return {"target": np.int32(target), "kit1": kit1, "fuel": fv, "cmask": cm, "loaded0": loaded0,
            "reacT": reac, "catT": np.int32(catalyst)}


def chain_aux_from_record(cfg, params, state, record) -> dict:
    """chain_aux of a family C record (gated rungs: r* = the gated cell reaction; fuel rungs: the fuel itself)."""
    det = record["detector"]
    r = int(det["reaction"])
    q = int(det["fuel_reaction"])
    fuel = {int(k): int(v) for k, v in record["laws"][q]["reactants"].items()}
    cat = int(record["laws"][r]["catalyst"])
    return chain_aux(cfg, params, state, r, cat, fuel, det["credit_reactions"])


def stack_aux(rows):
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}


def summarise_events(ro, names=CHAIN_EVENTS) -> dict:
    L = ro["L"]
    n = len(L)
    out = {"world_episodes": n, "transitions": int(L.sum()), "mean_transitions_per_episode": float(L.mean())}
    for k in names:
        if k not in ro["first"]:
            continue
        c = int((ro["first"][k] >= 0).sum())
        out[k] = {"episodes": c, "q": c / n, "ci95": list(clopper_pearson(c, n))}
    return out


def staged_snapshots(world, slot=None) -> tuple:
    """Run the record's privileged plan from state0 and snapshot the state at the canonical chain stages: start, kit
    (after the last GRASP of a reagent), lab (facing the reaction cell), loaded (after the last RELEASE), fire (after
    heating made the fuel), fuel (after the last GRASP of fuel). Returns ({stage: state}, slot, success)."""
    from ..gen.disc import controllers as CT
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    slot = int(rec["feasibility"]["best"]["slot"]) if slot is None else int(slot)
    run = CT.Run(cfg, p, s0, rec, slot)
    plan = [tuple(x) for x in rec["plan"]]
    snaps = {"start": {k: np.array(v, copy=True) for k, v in s0.items()}}
    kinds = [st[0] for st in plan]
    for i, st in enumerate(plan):
        CT.run_plan(run, [st])
        snap = {k: np.array(v, copy=True) for k, v in run.s.items()}
        nxt = kinds[i + 1] if i + 1 < len(kinds) else None
        if st[0] == "grasp" and nxt != "grasp":
            snaps["kit"] = snap
        if st[0] in ("face", "face_cell", "face_empty"):
            snaps["lab"] = snap
        if st[0] == "release" and nxt != "release":
            snaps["loaded"] = snap
        if st[0] in ("heat_until", "heat"):
            snaps["fire"] = snap
        if st[0] == "grasp_front" and nxt != "grasp_front":
            snaps["fuel"] = snap
    return snaps, slot, run.first is not None


def chain_estimate(direct: dict, conditional: dict, pol: str, factors) -> dict:
    """P(success per world-episode) ~= the product of per-stage conditional probabilities: the first factor from
    state0 rollouts (``direct``), the others from staged starts (``conditional[stage][pol]``). ``factors`` = [(event,
    from_stage)]. Interval: the product of the per-factor 95% bounds (conservative)."""
    est, lo, hi, rows = 1.0, 1.0, 1.0, []
    for ev, frm in factors:
        d = (direct[pol] if frm == "start" else conditional[frm][pol])
        e = d[ev]
        est *= e["q"]
        lo *= e["ci95"][0]
        hi *= e["ci95"][1]
        rows.append({"factor": f"P({ev} | {frm})", "q": e["q"], "ci95": e["ci95"], "episodes": e["episodes"],
                     "n": d["world_episodes"]})
    return {"factors": rows, "p_success_per_episode": est, "ci95_conservative": [lo, hi]}


def direct_stream_estimates(ro: dict, budgets=BUDGETS) -> list[dict]:
    """Per budget N <= the shortest stream: the fraction of the n_slots independent streams (each a sequence of
    world-episodes on one slot) whose first trigger came within their first N transitions (exact CI)."""
    L, first, stream = ro["L"], ro["first"], ro["stream"]
    B = ro["n_slots"]
    first_at = np.full(B, -1, np.int64)
    length = np.zeros(B, np.int64)
    for i in range(len(L)):                    # episodes in completion order per stream
        b = int(stream[i])
        if first_at[b] < 0 and first[i] >= 0:
            first_at[b] = length[b] + first[i]
        length[b] += L[i]
    out = []
    for N in budgets:
        ok = length >= N
        n = int(ok.sum())
        if n < B // 2:
            break
        k = int(((first_at >= 0) & (first_at <= N) & ok).sum())
        out.append({"N": int(N), "streams": n, "p": k / n, "ci95": list(clopper_pearson(k, n))})
    return out


def discoverability(cfg, pool, record, policy: str, total_transitions: float, n_slots: int = 1024, seed: int = 0,
                    log=None, probs=None, detector=None, horizon=None) -> dict:
    ro = random_rollouts(cfg, pool, record, policy, total_transitions, n_slots, seed, log=log, probs=probs,
                         detector=detector, horizon=horizon)
    L, first, fobs = ro["L"], ro["first"], ro["first_obs"]
    per_world = {}
    for wi in np.unique(ro["world"]):
        m = ro["world"] == wi
        per_world[int(wi)] = {"episodes": int(m.sum()), "triggered": int((first[m] >= 0).sum())}
    worlds_any = sum(1 for v in per_world.values() if v["triggered"] > 0)
    stg = ro["first_stage"]
    k_stage = int((stg >= 0).sum())
    return {"policy": policy, "summary": summarise_episodes(L, first, fobs),
            "stage_event": {"episodes": k_stage, "q": k_stage / len(L) if len(L) else None,
                            "q_ci95": list(clopper_pearson(k_stage, len(L))) if len(L) else None,
                            "meaning": "the record's stage event (family A: = trigger; family C: fuel made in a cell)"},
            "trigger": discoverability_table(L, first, seed=seed),
            "trigger_observed": discoverability_table(L, fobs, seed=seed + 7),
            "direct_streams": direct_stream_estimates(ro),
            "worlds_with_any_trigger": worlds_any, "worlds": len(per_world), "wall_seconds": ro["wall_seconds"],
            "n_slots": n_slots, "horizon": ro["horizon"]}


# ------------------------------------------------------------------------------------------------ family driver
def calibrate_family(family: str, n_worlds: int = 32, split: str = "train", checks: int | None = None,
                     total_transitions: float = 2e7, n_slots: int = 1024, seed: int = 0, workers: int = 1,
                     identify: bool = True, log=None) -> dict:
    """The calibration record of one family / mechanism type (development data only)."""
    from ..gen import disc
    t0 = time.process_time()
    w0 = time.time()
    pool, records = disc.build_pool(family, n_worlds, split, workers=workers)
    if log:
        log(f"{family}: pool of {len(pool)} built in {time.time() - w0:.0f}s")
    kinds = {(r["detector"]["kind"], int(r["detector"]["reaction"])) for r in records}
    worlds = [disc.generate(family, s, split) for s in pool.seeds[: (checks if checks is not None else n_worlds)]]
    rows = []
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as px:
            rows = px.starmap(world_checks, [(w, identify) for w in worlds], chunksize=1)
    else:
        rows = [world_checks(w, identify) for w in worlds]
    n = len(rows)

    def frac(key):
        k = sum(1 for r in rows if r.get(key))
        return {"k": k, "n": n, "p": k / n if n else None, "ci95": list(clopper_pearson(k, n)) if n else None}
    ident = [r["identifiability"] for r in rows if identify and r.get("identifiability", {}).get("evaluated")]
    out = {"schema": CAL_SCHEMA, "note": LABEL_NOTE, "data": "DEVELOPMENT DATA ONLY", "family": family,
           "split": split, "n_worlds": len(pool), "seeds_sha256": hashlib.sha256(json.dumps(pool.seeds).encode()).hexdigest(),
           "records_sha256": hashlib.sha256(json.dumps([r["params_sha256"] for r in records]).encode()).hexdigest(),
           "checks": {"n_worlds_checked": n, "possible": frac("possible"), "reachable": frac("reachable"),
                      "control_clean": frac("control_clean"),
                      "observable": frac("observable"),
                      "observable_one_life": frac("observable_one_life"),
                      "observable_type_blind": frac("observable_type_blind"),
                      "observable_type_blind_any_manifestation": frac("observable_type_blind_any_manifestation"),
                      "obs_false_positive": frac("obs_false_positive"),
                      "identifiable_roles": ({"k": sum(1 for i in ident if i["roles_identified"]), "n": len(ident)}
                                             if identify else None),
                      "identifiable_all": ({"k": sum(1 for i in ident if i["all_distinguished"]), "n": len(ident)}
                                           if identify else None),
                      "threshold_max_undistinguished_delta": sorted(
                          {i["threshold_max_undistinguished_delta"] for i in ident
                           if i.get("threshold_max_undistinguished_delta") is not None}),
                      "reach_ticks_median": float(np.median([r["reach_best"]["tick"] for r in rows
                                                             if "reach_best" in r])) if any("reach_best" in r for r in rows) else None,
                      "reach_actions_median": float(np.median([r["reach_best"]["actions"] for r in rows
                                                               if "reach_best" in r])) if any("reach_best" in r for r in rows) else None,
                      "reach_energy_median": float(np.median([r["reach_best"]["energy_spent"] for r in rows
                                                              if "reach_best" in r])) if any("reach_best" in r for r in rows) else None,
                      "per_world": rows}}
    if len(kinds) == 1:
        rec0 = records[0]
        out["discoverability"] = {pol: discoverability(pool.cfg, pool, rec0, pol, total_transitions, n_slots,
                                                       seed + i, log=log)
                                  for i, pol in enumerate(("uniform", "random_survival"))}
    else:
        out["discoverability"] = {"note": "mixed detector kinds; calibrate per type"}
    out["cpu_seconds_main"] = time.process_time() - t0
    out["wall_seconds"] = time.time() - w0
    return out


# ------------------------------------------------------------------------------------------------ family C driver
def stage_observability(world, snaps, slot) -> dict:
    """Which learner-observation fields of the acting slot change across each canonical stage of the privileged chain
    (front cell channels and internal-vector fields; the window as a whole changes whenever the agent walks)."""
    from .. import ref, schema
    from ..gen.disc import controllers as CT
    cfg, p = world.cfg, world.params
    gch, vf = schema.obs_grid_channels(cfg), schema.obs_vec_fields(cfg)
    order = [st for st in CHAIN_STAGES if st in snaps]
    out = {}
    c = cfg.view // 2
    for i in range(len(order)):
        s0 = snaps[order[i]]
        if i + 1 < len(order):
            s1, name = snaps[order[i + 1]], f"{order[i]}->{order[i + 1]}"
        else:
            acts = np.full(cfg.n_agents, schema.A_WAIT, np.int32)
            acts[slot] = schema.a_react(cfg)
            s1, _ = ref.step(cfg, p, s0, acts)
            name = f"{order[i]}->credit"
        o0, o1 = CT.learner_obs(cfg, p, s0), CT.learner_obs(cfg, p, s1)
        g0, g1 = np.asarray(o0["grid"][slot]), np.asarray(o1["grid"][slot])
        v0, v1 = np.asarray(o0["vec"][slot]), np.asarray(o1["vec"][slot])
        out[name] = {"front_cell_channels_changed": sorted({gch[k] for k in range(len(gch))
                                                            if g0[c - 1, c, k] != g1[c - 1, c, k]}),
                     "vec_fields_changed": sorted({vf[k] for k in range(len(vf))
                                                   if v0[k] != v1[k] and not vf[k].startswith("last_action")}),
                     "ticks": int(s1["tick"]) - int(s0["tick"])}
    return out


def calibrate_chain(family: str, n_worlds: int = 32, split: str = "train", total_transitions: float = 2e7,
                    staged_transitions: float = 2e6, n_slots: int = 1024, seed: int = 0, workers: int = 1,
                    log=None) -> dict:
    """Family C calibration: per-world feasibility (possible / reachable / control), per-stage observability of the
    privileged chain, direct stage rates from state0 under the random policies, conditional stage rates from the
    privileged chain's staged starts, and the chained estimate of P(success per world-episode)."""
    from ..env.pool import WorldPool
    from ..gen import disc
    from ..gen.disc import controllers as CT
    t0, w0 = time.process_time(), time.time()
    pool, records = disc.build_pool(family, n_worlds, split, workers=workers)
    worlds = [disc.generate(family, s, split) for s in pool.seeds]
    cfg = pool.cfg
    rows, snaps_all = [], []
    for w in worlds:
        A = cfg.n_agents
        poss = any(CT.privileged(cfg, w.params, w.state0, w.record, j, energy=cfg.agent_energy_cap,
                                 horizon=4 * cfg.horizon)["success"] for j in range(A))
        reach = [CT.privileged(cfg, w.params, w.state0, w.record, j) for j in range(A)]
        ctrl = [CT.privileged(cfg, w.params, w.state0, w.record, j, control=True) for j in range(A)]
        snaps, slot, ok = staged_snapshots(w)
        ok_r = [r for r in reach if r["success"]]
        row = {"seed_used": w.seed_used, "possible": poss, "reachable": bool(ok_r),
               "control_clean": not any(r["success"] for r in ctrl), "staged_ok": ok,
               "stage_observability": stage_observability(w, snaps, slot)}
        if ok_r:
            b = min(ok_r, key=lambda r: r["tick"])
            row["reach_best"] = {k: b[k] for k in ("slot", "tick", "actions", "energy_spent")}
        rows.append(row)
        snaps_all.append((w, snaps, slot, ok))
    n = len(rows)

    def frac(key):
        k = sum(1 for r in rows if r.get(key))
        return {"k": k, "n": n, "p": k / n, "ci95": list(clopper_pearson(k, n))}
    if log:
        log(f"{family}: checks done ({time.time() - w0:.0f}s)")
    aux = stack_aux([chain_aux_from_record(cfg, w.params, w.state0, w.record) for w in worlds])
    direct = {}
    for i, pol in enumerate(("uniform", "random_survival")):
        ro = event_rollouts(cfg, pool, chain_events(cfg), pol, total_transitions, n_slots, seed + i, aux=aux)
        direct[pol] = summarise_events(ro)
        direct[pol]["wall_seconds"] = ro["wall_seconds"]
        direct[pol]["discoverability"] = discoverability_table(ro["L"], ro["first"]["credit"], seed=seed + i)
        if log:
            log(f"{family} {pol}: " + ", ".join(f"{k} {direct[pol][k]['q']:.2e}" for k in CHAIN_EVENTS
                                                if k in direct[pol]))
    stages_present = [st for st in CHAIN_STAGES[1:] if all(st in sn for (_, sn, _, ok) in snaps_all if ok)]
    good = [(w, sn) for (w, sn, _, ok) in snaps_all if ok]
    conditional = {}
    for st in stages_present:
        sub = WorldPool(cfg, [w.seed_requested for (w, _) in good], [w.params for (w, _) in good],
                        [sn[st] for (_, sn) in good], [{} for _ in good])
        ax = stack_aux([chain_aux_from_record(cfg, w.params, sn[st], w.record) for (w, sn) in good])
        conditional[st] = {}
        for i, pol in enumerate(("uniform", "random_survival")):
            ro = event_rollouts(cfg, sub, chain_events(cfg), pol, staged_transitions, n_slots, seed + 10 + i,
                                aux=ax)
            conditional[st][pol] = summarise_events(ro)
        if log:
            log(f"{family} from {st}: " + ", ".join(f"{k} {conditional[st]['uniform'][k]['q']:.3f}"
                                                    for k in ("kit", "loaded", "fire", "fuel", "credit")))
    rung = records[0]["mtype"]
    if rung in ("fuel-front", "fuel"):
        factors = [("credit", "start")]
    elif rung == "heat":
        factors = [("fire", "start"), ("fuel", "fire"), ("credit", "fuel")]
    else:
        factors = [("kit", "start"), ("loaded", "kit"), ("fire", "loaded"), ("fuel", "fire"), ("credit", "fuel")]
    chain = {}
    for pol in ("uniform", "random_survival"):
        ce = chain_estimate(direct, conditional, pol, [f for f in factors if f[1] == "start" or f[1] in conditional])
        Lbar = direct[pol]["mean_transitions_per_episode"]
        p = ce["p_success_per_episode"]
        ce["direct_q_success"] = direct[pol]["credit"]
        ce["expected_transitions_to_first_success"] = (Lbar / p) if p > 0 else None
        lo, hi = ce["ci95_conservative"]
        ce["expected_transitions_ci95"] = [(Lbar / hi) if hi > 0 else None, (Lbar / lo) if lo > 0 else None]
        chain[pol] = ce
    acts = [r["reach_best"]["actions"] for r in rows if "reach_best" in r]
    return {"schema": CAL_SCHEMA, "note": LABEL_NOTE, "data": "DEVELOPMENT DATA ONLY", "family": family,
            "split": split, "n_worlds": len(pool),
            "seeds_sha256": hashlib.sha256(json.dumps(pool.seeds).encode()).hexdigest(),
            "checks": {"possible": frac("possible"), "reachable": frac("reachable"),
                       "control_clean": frac("control_clean"), "staged_ok": frac("staged_ok"),
                       "reach_actions_median": float(np.median(acts)) if acts else None,
                       "reach_actions_range": [int(min(acts)), int(max(acts))] if acts else None,
                       "reach_energy_median": float(np.median([r["reach_best"]["energy_spent"] for r in rows
                                                               if "reach_best" in r])) if acts else None,
                       "per_world": rows},
            "direct": direct, "conditional": conditional, "chain": chain,
            "cpu_seconds_main": time.process_time() - t0, "wall_seconds": time.time() - w0}
