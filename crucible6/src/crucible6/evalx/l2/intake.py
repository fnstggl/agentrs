"""I: agent-credited net chemical energy from the target (mechanism-gated) reactions per agent-episode (contract v4
7.2; D6-72), i.e. env.signals.intake_energy restricted, by the tick's events, to the target reactions.

Per tick, for every agent whose own REACT succeeded (intake_energy's test: alive before the tick, last action REACT,
last_ok), the reaction it applied is attributed from the events:
* rx_agent_count[r] counts the tick's agent REACT applications of r; its total must equal the number of successful
  REACTs (else the tick is INVALID and the scorer raises);
* one successful REACT: the reaction is the one counted;
* several: each agent's carry change (next - prev) is matched against products - reactants of the counted reactions;
  if the matching reactions of an agent are all target or all non-target, its credit is classified; otherwise the
  tick is counted under ``ambiguous`` (never guessed).
The credited energy is intake_energy itself (net of energy-cap spill; the declared resource signal, D6-22).

Reported per agent-episode (an agent's life within the episode; worlds here have no respawn):
* ``I`` (primary): credited energy of REACTs that applied a target reaction or the exact reverse of one (a reaction
  whose reactants are a target's products and whose products are its reactants), so that cycling a target and its
  reverse nets 0, as the intake signal does for all reactions together;
* ``I_gross``: target reactions only; ``intake_all``: every reaction (intake_energy summed);
* ``react_target`` (successful REACTs applying a target), ``react_ok`` (all successful REACTs), ``react_tried``
  (REACT actions taken while alive), ``heat_moved``
  (energy moved by successful APPLY_HEAT, the intervention cost), ``ambiguous``.

NOTE (to the lead / WS-CD): under contract v2.1 1.3 an agent's REACT ignores conditions, so in the current M4 families
the energy an agent is credited for a target reaction is not gated by the target's condition. Whether I measures use
of the mechanism therefore depends on the L2 family variant.
"""
from __future__ import annotations

import numpy as np

from ... import schema
from ...env.signals import intake_energy
from . import rollout as RO


class AttributionError(RuntimeError):
    pass


def reverse_of(params, targets) -> list[int]:
    reac = np.asarray(params["rx_reactants"])
    prod = np.asarray(params["rx_products"])
    out = []
    for r in range(reac.shape[0]):
        if any(np.array_equal(reac[r], prod[t]) and np.array_equal(prod[r], reac[t]) for t in targets):
            out.append(r)
    return sorted(set(out) - set(int(t) for t in targets))


def tick_credit(cfg, params, targets, s_prev, s_next, events) -> dict:
    """Per-agent int arrays for one tick: credited (intake_energy), target, reverse (credit classified to the target set
    / their reverses), ok (successful REACT), is_target, ambiguous (0/1)."""
    A = cfg.n_agents
    cred = np.asarray(intake_energy(np, cfg, s_prev, s_next), np.int64)
    was = np.asarray(s_prev["agent_alive"]) > 0
    ok = (was & (np.asarray(s_next["agent_last_action"]) == schema.a_react(cfg))
          & (np.asarray(s_next["agent_last_ok"]) > 0))
    cnt = np.asarray(events["rx_agent_count"], np.int64)
    if int(cnt.sum()) != int(ok.sum()):
        raise AttributionError(f"rx_agent_count total {int(cnt.sum())} != successful REACTs {int(ok.sum())}")
    tset = {int(t) for t in targets}
    rset = set(reverse_of(params, targets))
    cls = np.zeros(A, np.int64)              # 1 target, 2 reverse, 0 other
    amb = np.zeros(A, np.int64)
    idx = np.nonzero(ok)[0]
    counted = [r for r in range(cnt.shape[0]) for _ in range(int(cnt[r]))]

    def kind(r):
        return 1 if r in tset else (2 if r in rset else 0)
    if idx.size == 1:
        cls[idx[0]] = kind(counted[0])
    elif idx.size > 1:
        delta = np.asarray(params["rx_products"]).astype(np.int64) - np.asarray(params["rx_reactants"]).astype(np.int64)
        dcar = np.asarray(s_next["agent_carry"]).astype(np.int64) - np.asarray(s_prev["agent_carry"]).astype(np.int64)
        for i in idx:
            cand = {r for r in set(counted) if np.array_equal(delta[r], dcar[i])}
            kinds = {kind(r) for r in cand}
            if len(kinds) == 1:
                cls[i] = kinds.pop()
            else:
                amb[i] = 1
    return {"credited": cred, "ok": ok.astype(np.int64), "target": np.where(cls == 1, cred, 0),
            "reverse": np.where(cls == 2, cred, 0), "is_target": (cls == 1).astype(np.int64), "ambiguous": amb}


def heat_moved(cfg, s_prev, s_next) -> np.ndarray:
    """Energy each agent moved into its front cell by a successful APPLY_HEAT this tick (intervention spend)."""
    a = np.asarray(s_next["agent_last_action"])
    ok = (a == schema.a_heat(cfg)) & (np.asarray(s_next["agent_last_ok"]) > 0) & (np.asarray(s_prev["agent_alive"]) > 0)
    e_prev = np.asarray(s_prev["agent_energy"]).astype(np.int64)
    basal = np.minimum(e_prev, int(cfg.basal_cost))
    return np.where(ok, np.minimum(int(cfg.heat_units), e_prev - basal - int(cfg.heat_cost)), 0).astype(np.int64)


KEYS = ("I", "I_gross", "intake_all", "react_target", "react_ok", "react_tried", "heat_moved", "ambiguous",
        "ticks_alive")


def episode(cfg, params, state0, actor, T: int, targets=None, noise_key=None) -> dict:
    """Run one episode of `actor` (rollout actors: act(t, obs, first)) for T ticks from state0 and return per-agent
    totals {key: int64 [A]} plus "alive0" (agents alive at the start: the agent-episodes)."""
    from ...gen import identify
    targets = list(identify.targets(cfg, params)[:1]) if targets is None else [int(t) for t in targets]
    A = cfg.n_agents
    acc = {k: np.zeros(A, np.int64) for k in KEYS}
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    o = RO.learner_obs(cfg, params, s)
    for t in range(int(T)):
        if not np.any(np.asarray(s["agent_alive"]) > 0):
            break
        a, u = actor.act(t, o, t == 0)
        s2, ev = RO.step(cfg, params, s, a, u, noise_key)
        c = tick_credit(cfg, params, targets, s, s2, ev)
        acc["I"] += c["target"] + c["reverse"]
        acc["I_gross"] += c["target"]
        acc["intake_all"] += c["credited"]
        acc["react_target"] += c["is_target"]
        acc["react_ok"] += c["ok"]
        acc["react_tried"] += ((np.asarray(s["agent_alive"]) > 0)
                               & (np.asarray(s2["agent_last_action"]) == schema.a_react(cfg))).astype(np.int64)
        acc["heat_moved"] += heat_moved(cfg, s, s2)
        acc["ambiguous"] += c["ambiguous"]
        acc["ticks_alive"] += (np.asarray(s["agent_alive"]) > 0).astype(np.int64)
        s = s2
        o = RO.learner_obs(cfg, params, s)
    acc["alive0"] = (np.asarray(state0["agent_alive"]) > 0).astype(np.int64)
    return acc


class WaitActor:
    def __init__(self, cfg):
        self.cfg = cfg

    def act(self, t, obs, first):
        return np.full(self.cfg.n_agents, schema.A_WAIT, np.int32), RO.silence(self.cfg)


def summarise(per_world: list) -> dict:
    """Mean per agent-episode of every key over a list of episode() results (agents alive at the start only)."""
    rows = {k: [] for k in KEYS}
    for acc in per_world:
        m = acc["alive0"] > 0
        for k in KEYS:
            rows[k] += [int(v) for v in acc[k][m]]
    out = {"n_agent_episodes": len(rows["I"])}
    for k in KEYS:
        x = np.asarray(rows[k], np.float64)
        out[k] = float(x.mean()) if x.size else None
    return out
