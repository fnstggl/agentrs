"""I: the agent's signed credited chemistry over its own REACT events of the reactions in G u {target}, per
agent-episode (contract v4 7.2; D6-72; D6-74 ruling 3 as corrected in D6-74 / feat 2632238de).

G = gen.l2.gated_reactions(cfg, params, state0) (WS-CD, evaluator-side): the reactions an agent is credited for only
through the target (in M4-thermal-L2 the gated fuel-burning reaction is usually the target's EXACT REVERSE: the
endothermic target makes the fuel, its exothermic reverse burns it). No sign flips and no reverse-netting: a target /
reverse cycle nets <= 0 under the simulator's energy accounting (react costs and cap spill are outside the credit or
reduce it), so cycling cannot raise I.

Per tick, for every agent whose own REACT succeeded (intake_energy's test: alive before the tick, last action REACT,
last_ok), the reaction it applied is attributed from the events:
* rx_agent_count[r] counts the tick's agent REACT applications of r; its total must equal the number of successful
  REACTs (else the tick is INVALID and the scorer raises AttributionError);
* one successful REACT: the reaction is the one counted;
* several: each agent's carry change (next - prev) is matched against products - reactants of the counted reactions;
  an agent's credit is classified into a set (G u {target}, G, {target}) when all its matching reactions agree on
  membership; otherwise the tick is counted under ``ambiguous`` (never guessed).
The credited energy is intake_energy itself (net of energy-cap spill; the declared resource signal, D6-22).

Reported per agent-episode (an agent's life within the episode; worlds here have no respawn):
* ``I`` (primary): credit of REACTs applying a reaction in G u {target}, signed;
* ``I_gated``: credit from G only; ``I_target``: credit from the target only; ``intake_all``: every reaction;
* ``react_counted`` (successful REACTs in G u {target}), ``react_gated``, ``react_target``, ``react_ok`` (all
  successful REACTs), ``react_tried`` (REACT actions taken while alive), ``heat_moved`` (energy moved by successful
  APPLY_HEAT, the intervention cost), ``ambiguous``.

D6-74 ruling 1: I counts for L2 only on a family variant where agent intake requires the mechanism (WS-CD's L2
variant); on the plain M4 families agent REACT ignores conditions (contract v2.1 1.3) and G is empty.
"""
from __future__ import annotations

import numpy as np

from ... import schema
from ...env.signals import intake_energy
from . import rollout as RO


class AttributionError(RuntimeError):
    pass


def gated_set(cfg, params, state0, target: int | None = None) -> list[int]:
    """EVALUATOR-SIDE: G of an L2 world (gen.l2.gated_reactions; WS-CD). ImportError when gen.l2 is not available."""
    from ...gen.l2 import gated_reactions                        # WS-CD's L2 family package
    return sorted(int(r) for r in gated_reactions(cfg, params, state0, target))


def tick_credit(cfg, params, targets, s_prev, s_next, events, gated=()) -> dict:
    """Per-agent int arrays for one tick: credited (intake_energy), counted (credit of a reaction in G u targets),
    gated (credit from G), target (credit from the targets), ok (successful REACT), is_counted / is_gated / is_target
    (0/1), ambiguous (0/1)."""
    A = cfg.n_agents
    cred = np.asarray(intake_energy(np, cfg, s_prev, s_next), np.int64)
    was = np.asarray(s_prev["agent_alive"]) > 0
    ok = (was & (np.asarray(s_next["agent_last_action"]) == schema.a_react(cfg))
          & (np.asarray(s_next["agent_last_ok"]) > 0))
    cnt = np.asarray(events["rx_agent_count"], np.int64)
    if int(cnt.sum()) != int(ok.sum()):
        raise AttributionError(f"rx_agent_count total {int(cnt.sum())} != successful REACTs {int(ok.sum())}")
    sets = {"target": {int(t) for t in targets}, "gated": {int(g) for g in gated}}
    sets["counted"] = sets["target"] | sets["gated"]
    member = {k: np.zeros(A, bool) for k in sets}
    amb = np.zeros(A, np.int64)
    idx = np.nonzero(ok)[0]
    counted = [r for r in range(cnt.shape[0]) for _ in range(int(cnt[r]))]
    if idx.size == 1:
        for k, st in sets.items():
            member[k][idx[0]] = counted[0] in st
    elif idx.size > 1:
        delta = np.asarray(params["rx_products"]).astype(np.int64) - np.asarray(params["rx_reactants"]).astype(np.int64)
        dcar = np.asarray(s_next["agent_carry"]).astype(np.int64) - np.asarray(s_prev["agent_carry"]).astype(np.int64)
        for i in idx:
            cand = {r for r in set(counted) if np.array_equal(delta[r], dcar[i])}
            for k, st in sets.items():
                m = {r in st for r in cand}
                if len(m) == 1:
                    member[k][i] = m.pop()
                else:
                    amb[i] = 1
    out = {"credited": cred, "ok": ok.astype(np.int64), "ambiguous": amb}
    for k in sets:
        out[k] = np.where(member[k], cred, 0)
        out[f"is_{k}"] = member[k].astype(np.int64)
    return out


def heat_moved(cfg, s_prev, s_next) -> np.ndarray:
    """Energy each agent moved into its front cell by a successful APPLY_HEAT this tick (intervention spend)."""
    a = np.asarray(s_next["agent_last_action"])
    ok = (a == schema.a_heat(cfg)) & (np.asarray(s_next["agent_last_ok"]) > 0) & (np.asarray(s_prev["agent_alive"]) > 0)
    e_prev = np.asarray(s_prev["agent_energy"]).astype(np.int64)
    basal = np.minimum(e_prev, int(cfg.basal_cost))
    return np.where(ok, np.minimum(int(cfg.heat_units), e_prev - basal - int(cfg.heat_cost)), 0).astype(np.int64)


KEYS = ("I", "I_gated", "I_target", "intake_all", "react_counted", "react_gated", "react_target", "react_ok",
        "react_tried", "heat_moved", "ambiguous", "ticks_alive")


def episode(cfg, params, state0, actor, T: int, targets=None, gated=None, noise_key=None) -> dict:
    """Run one episode of `actor` (rollout actors: act(t, obs, first)) for T ticks from state0 and return per-agent
    totals {key: int64 [A]} plus "alive0" (agents alive at the start: the agent-episodes). ``targets``: default the
    world's identifiability target; ``gated``: G (default gated_set, which needs gen.l2; pass () for a world of a
    family without the L2 variant)."""
    from ...gen import identify
    targets = list(identify.targets(cfg, params)[:1]) if targets is None else [int(t) for t in targets]
    gated = gated_set(cfg, params, state0, targets[0]) if gated is None else [int(g) for g in gated]
    A = cfg.n_agents
    acc = {k: np.zeros(A, np.int64) for k in KEYS}
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    o = RO.learner_obs(cfg, params, s)
    for t in range(int(T)):
        if not np.any(np.asarray(s["agent_alive"]) > 0):
            break
        a, u = actor.act(t, o, t == 0)
        s2, ev = RO.step(cfg, params, s, a, u, noise_key)
        c = tick_credit(cfg, params, targets, s, s2, ev, gated)
        acc["I"] += c["counted"]
        acc["I_gated"] += c["gated"]
        acc["I_target"] += c["target"]
        acc["intake_all"] += c["credited"]
        acc["react_counted"] += c["is_counted"]
        acc["react_gated"] += c["is_gated"]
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
