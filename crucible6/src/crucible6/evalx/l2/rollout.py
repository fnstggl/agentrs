"""EVALUATOR-SIDE roll-forward on the reference backend: the declared evaluator policies that lead to fork states, and
the learner's observation of every tick (exactly what VecEnv(backend="ref") gives a learner).

Declared evaluator policies (`sources`):
* ``random``: from the world's initial state, every alive slot takes a uniform action id in [0, n_actions) each tick
  and utters silence; T_random ticks (numpy Generator seeded by the evaluator's selection seed).
* ``lab``: the identifiability lab (gen.identify, contract 4.3): the world after identify.WARMUP_TICKS no-agent ticks,
  one experimenter in slot 0 at each lab site (hot, cold, open) facing the empty lab cell, carrying the target's
  reactant sets and catalyst (the N13 kit; every other slot removed), plus, in one trajectory per regulator, 2 units
  of a matter species that the target's condition or one of its identifiability alternatives reads (the N13
  regulator trials; none in a purely thermal family). Script: APPLY_HEAT x preheat (0, 8 or 20), RELEASE the kit into
  the lab cell, then APPLY_HEAT and WAIT alternately (ramp "alt"), WAIT only (ramp "none": the cell relaxes toward
  ambient) or, as a declared option, APPLY_HEAT every tick (ramp "fast"), T_lab ticks in all. Open loop: the script
  never reads the world.
* ``actor``: any object with ``act(t, obs, first) -> (actions int32[A], utter int32[A, Bw] or None)``; e.g. a
  learner's own policy (`LearnerActor`), which receives only its observations.

A trajectory keeps every state (forks are taken from them), the events, the actions and the observations
{"grid": [T + 1, A, V, V, C], "vec": [T + 1, A, D]} with first[0] = True (a new episode starts at the trajectory's
first state, as after a VecEnv reset).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ... import ref, schema
from ...env.observe import observe
from ...env.public import cell_solid, public_params


def learner_obs(cfg, params, state) -> dict:
    """The learner observation of every slot (as env.vecenv's reference backends compute it)."""
    if getattr(cfg, "m3", None) is not None:
        from ...env.public import sensing_v3
        return observe(np, cfg, public_params(params), state, sensing=sensing_v3(cfg, params, state))
    return observe(np, cfg, public_params(params), state, solid=cell_solid(np, cfg, params, state))


def silence(cfg):
    Bw = schema.utter_bandwidth(cfg) if getattr(cfg, "m3", None) is not None else 0
    return np.zeros((cfg.n_agents, Bw), np.int32) if Bw else None


def step(cfg, params, state, actions, utter=None, noise_key=None):
    return ref.step(cfg, params, state, np.asarray(actions, np.int32), utter=utter, noise_key=noise_key)


@dataclasses.dataclass
class Trajectory:
    source: str
    label: str                      # e.g. "random", "lab/site1/pre8"
    states: list                    # T + 1 states
    obs: dict                       # grid [T + 1, A, V, V, C], vec [T + 1, A, D]
    actions: np.ndarray             # int32 [T, A]
    events: list                    # T event dicts
    query_slots: tuple              # slots that may be queried (alive at the start)

    @property
    def T(self) -> int:
        return len(self.states) - 1


class RandomActor:
    def __init__(self, cfg, seed: int):
        self.n, self.A, self.rng, self.cfg = schema.n_actions(cfg), cfg.n_agents, np.random.default_rng(seed), cfg

    def act(self, t, obs, first):
        return self.rng.integers(0, self.n, self.A).astype(np.int32), silence(self.cfg)


class ScriptActor:
    """Open-loop: slot actions[t] for `slot`, WAIT for every other slot."""
    def __init__(self, cfg, slot: int, actions):
        self.cfg, self.slot, self.actions = cfg, int(slot), [int(a) for a in actions]

    def act(self, t, obs, first):
        a = np.full(self.cfg.n_agents, schema.A_WAIT, np.int32)
        a[self.slot] = self.actions[t] if t < len(self.actions) else schema.A_WAIT
        return a, silence(self.cfg)


class LearnerActor:
    """A learner's own policy as the fork-generating policy: PopLearner.act on the observation only (one world)."""
    def __init__(self, PL, ls, seed: int):
        import jax
        self.PL, self.ls, self.key = PL, dict(ls), jax.random.PRNGKey(int(seed))
        self._jax = jax

    def act(self, t, obs, first):
        A = self.PL.A
        if first:
            import jax.numpy as jnp
            self.ls["hidden"] = [jnp.zeros((len(s), self.PL.hps[g].hidden), jnp.float32)
                                 for g, s in enumerate(self.PL.groups)]
        self.key, k = self._jax.random.split(self.key)
        o = {"grid": np.asarray(obs["grid"])[None], "vec": np.asarray(obs["vec"])[None]}
        (a, u), self.ls = self.PL.act(self.ls, o, k, first=np.full((1, A), bool(first)))
        return np.asarray(a[0], np.int32), (np.asarray(u[0], np.int32) if u.shape[-1] else None)


def run(cfg, params, state0, actor, T: int, source: str, label: str, query_slots=None, noise_key=None) -> Trajectory:
    """Roll `actor` forward T ticks from state0 (stops early when no agent is alive)."""
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    states, grids, vecs, acts, evs = [s], [], [], [], []
    o = learner_obs(cfg, params, s)
    grids.append(o["grid"])
    vecs.append(o["vec"])
    for t in range(int(T)):
        if not np.any(np.asarray(s["agent_alive"]) > 0):
            break
        a, u = actor.act(t, o, t == 0)
        s, ev = step(cfg, params, s, a, u, noise_key)
        o = learner_obs(cfg, params, s)
        states.append(s)
        grids.append(o["grid"])
        vecs.append(o["vec"])
        acts.append(np.asarray(a, np.int32))
        evs.append(ev)
    alive0 = [i for i in range(cfg.n_agents) if int(np.asarray(state0["agent_alive"])[i]) > 0]
    slots = tuple(alive0 if query_slots is None else [i for i in query_slots if i in alive0])
    return Trajectory(source, label, states, {"grid": np.stack(grids), "vec": np.stack(vecs)},
                      np.stack(acts) if acts else np.zeros((0, cfg.n_agents), np.int32), evs, slots)


# ------------------------------------------------------------------------------------------------ declared sources
LAB_PREHEATS = (0, 8, 20)
LAB_RAMPS = ("alt", "none")
LAB_RAMPS_ALL = ("alt", "none", "fast")      # "fast": APPLY_HEAT every tick after the release (declared option)


REGULATOR_UNITS = 2


def lab_kit(cfg, params, r: int, regulator: int | None = None) -> tuple[dict, list]:
    """(kit, release actions): the N13 kit of target r (as many reactant sets as fit, up to identify.MAX_SETS, plus
    its catalyst and, if given, REGULATOR_UNITS of a regulator species) and the RELEASE actions that put it into the
    lab cell."""
    from ...gen import identify
    reac = np.asarray(params["rx_reactants"])[r]
    cat = int(np.asarray(params["rx_catalyst"])[r])
    extra = (1 if cat != -1 else 0) + (REGULATOR_UNITS if regulator is not None else 0)
    sets = max(1, min(identify.MAX_SETS, (cfg.carry_cap - extra) // max(1, int(reac.sum()))))
    kit, acts = {}, []

    def load(k, n):
        kit[k] = kit.get(k, 0) + n
        acts.extend([schema.a_release(cfg, k)] * n)
    for k in range(cfg.chemistry.n_species):
        if reac[k]:
            load(k, int(reac[k]) * sets)
    if cat != -1:
        load(cat, 1)
    if regulator is not None:
        load(int(regulator), REGULATOR_UNITS)
    return kit, acts


def lab_regulators(cfg, params, r: int) -> list[int]:
    """Matter species read by target r's condition or by one of its identifiability alternatives (as the N13
    regulator trials choose them)."""
    from ... import law
    from ...gen import identify
    K = cfg.chemistry.n_species
    k = int(cfg.m4.ident_k) if getattr(cfg, "m4", None) is not None else 0
    progs = [np.asarray(params["rx_cond"])[r]] + (identify.alternatives(cfg, params, r, k) if k else [])
    return sorted({int(sp) for prog in progs for sp, _ in law.reads(prog, K)})


def lab_trajectories(cfg, params, state0, r: int, T_lab: int = 64, preheats=LAB_PREHEATS, ramps=LAB_RAMPS,
                     regulators: bool = True, noise_key=None) -> list:
    """The ``lab`` source: one trajectory per (regulator or none, lab site, preheat, ramp)."""
    from ...gen import identify
    warm = identify.warm_state(cfg, params, state0)
    sites = identify.lab_sites(cfg, params, warm)
    heat = schema.a_heat(cfg)
    out = []
    for reg in [None] + (lab_regulators(cfg, params, r) if regulators else []):
        kit, rel = lab_kit(cfg, params, r, reg)
        if sum(kit.values()) > cfg.carry_cap:
            continue
        for si, site in enumerate(sites):
            s0 = identify.lab_state(cfg, params, warm, site, kit)
            for ph in preheats:
                for ramp in ramps:
                    acts = [heat] * int(ph) + list(rel)
                    while len(acts) < T_lab:
                        alt = (len(acts) - int(ph) - len(rel)) % 2 == 0
                        acts.append(heat if (ramp == "fast" or (ramp == "alt" and alt)) else schema.A_WAIT)
                    label = f"lab/site{si}/pre{ph}/{ramp}" + ("" if reg is None else f"/reg{reg}")
                    out.append(run(cfg, params, s0, ScriptActor(cfg, 0, acts[:T_lab]), T_lab, "lab", label,
                                   query_slots=(0,), noise_key=noise_key))
    return out


def random_trajectory(cfg, params, state0, seed: int, T_random: int = 96, noise_key=None) -> Trajectory:
    return run(cfg, params, state0, RandomActor(cfg, seed), T_random, "random", "random", noise_key=noise_key)
