"""Evaluator-side mechanism detectors of the discovery families (WS-FAM). They read hidden params and the hidden
mechanism record, so they run on the EVALUATOR side only; nothing they compute ever reaches a learner.

A detector answers, for one transition (state_prev --actions--> state_next, events): did the world's hidden mechanism
manifest this tick, where, attributed to which agent(s), and did an agent's observation window contain it.

Manifestation kinds (record["detector"]["kind"]):
* ``agent_react``: an agent's successful REACT applied the mechanism reaction (identified exactly from its carry
  change = products - reactants); ``credit`` = signals.intake_energy (the chemical energy credited). For the intake
  type a trigger additionally needs credit > 0.
* ``cell_firing``: the mechanism reaction fired spontaneously in a cell (events rx_cell_count > 0). Fired cells are
  located from the matter change (delta == products - reactants, exact when no agent acted on that cell the same
  tick). Attribution: the agents whose own cell or front cell (at the start of the tick) is a fired cell or a 4-
  neighbour of one; with no agent that close (a spreading burn), the firing is attributed to "world" (it is still
  agent-caused: every family world is closed without agents, checked at generation).
* A chain (family C) is detected by its terminal manifestation, with the intermediate ones reported per stage.

"Observed": some agent alive at the end of the tick has the fired cell inside its view window (Chebyshev radius
view // 2 around its position; the window is that square, rotated), or, for ``agent_react``, the reacting agent
itself (its own energy and carry are in its internal vector).
"""
from __future__ import annotations

import numpy as np

from ... import schema
from ...env.signals import intake_energy


def mech_reactions(record: dict) -> list[int]:
    return [int(l["reaction"]) for l in record["laws"]]


def _rx(params, r):
    return (np.asarray(params["rx_reactants"][r]).astype(np.int64), np.asarray(params["rx_products"][r]).astype(np.int64))


def react_applied(cfg, params, prev: dict, nxt: dict) -> np.ndarray:
    """int [A]: index of the reaction each agent's successful REACT applied this tick, -1 otherwise (exact: the
    carry change of a successful REACT is products - reactants of the applied reaction)."""
    A = cfg.n_agents
    out = np.full(A, -1, np.int64)
    R = int(np.asarray(params["rx_reactants"]).shape[0])
    rc = schema.a_react(cfg)
    for j in range(A):
        if int(prev["agent_alive"][j]) == 0:
            continue
        if int(nxt["agent_last_action"][j]) != rc or int(nxt["agent_last_ok"][j]) == 0:
            continue
        dc = np.asarray(nxt["agent_carry"][j]).astype(np.int64) - np.asarray(prev["agent_carry"][j]).astype(np.int64)
        for r in range(R):
            reac, prod = _rx(params, r)
            if np.array_equal(dc, prod - reac):
                out[j] = r
                break
    return out


def agent_matter_contrib(xp, cfg, prev, nxt, react_delta=None):
    """int [..., H, W, K]: the cell-matter change caused directly by agents this tick: a successful GRASP(k) takes 1
    unit of k from the front cell, a successful RELEASE(k) puts 1 there (grasp_units = 1), and an agent that died
    this tick drops its carry (after its action) on its cell. ``react_delta`` [..., K] (products - reactants of the
    only reaction a REACT can apply, when the world has one) completes the carry of an agent that died after a
    successful REACT; otherwise such a (rare) tick is left unexplained. Works with any leading world axes."""
    K, H, W = cfg.chemistry.n_species, cfg.height, cfg.width
    i64 = xp.int64
    alive0 = xp.asarray(prev["agent_alive"]) > 0
    alive1 = xp.asarray(nxt["agent_alive"]) > 0
    a = xp.asarray(nxt["agent_last_action"]).astype(i64)
    ok = (xp.asarray(nxt["agent_last_ok"]) > 0) & alive0
    ks = xp.arange(K, dtype=i64)
    g0, r0 = 4, 4 + K
    grasp = ok[..., None] & (a[..., None] == g0 + ks)                       # [..., A, K]
    rel = ok[..., None] & (a[..., None] == r0 + ks)
    dk = rel.astype(i64) - grasp.astype(i64)                                # cell change at the front cell
    pos = xp.asarray(prev["agent_pos"]).astype(i64)
    dirs = xp.asarray(schema.DIRS, dtype=i64)[xp.asarray(prev["agent_dir"]).astype(i64)]
    fy = pos[..., 0] + dirs[..., 0]
    fx = pos[..., 1] + dirs[..., 1]
    yy = xp.arange(H, dtype=i64)
    xx = xp.arange(W, dtype=i64)
    at_front = (fy[..., None, None] == yy[:, None]) & (fx[..., None, None] == xx[None, :])   # [..., A, H, W]
    out = xp.sum(at_front[..., None].astype(i64) * dk[..., None, None, :], axis=-4)
    died = alive0 & ~alive1
    carry = xp.asarray(prev["agent_carry"]).astype(i64) - dk                # carry after GRASP / RELEASE
    if react_delta is not None:
        reacted = ok & (a == schema.a_react(cfg))
        carry = carry + reacted[..., None].astype(i64) * xp.asarray(react_delta).astype(i64)[..., None, :]
    p1 = xp.asarray(nxt["agent_pos"]).astype(i64)
    at_own = (p1[..., 0, None, None] == yy[:, None]) & (p1[..., 1, None, None] == xx[None, :])
    drop = (died[..., None].astype(i64) * carry)                            # [..., A, K]
    out = out + xp.sum(at_own[..., None].astype(i64) * drop[..., None, None, :], axis=-4)
    return out


def cofire_sets(R: int, r: int) -> list[tuple]:
    """Every subset of reactions 0..R-1 that contains r (sorted tuples), in a fixed order: the reaction sets that can
    fire together in one cell in one tick (each reaction at most once per cell per tick)."""
    others = [q for q in range(R) if q != r]
    out = []
    for m in range(1 << len(others)):
        out.append(tuple(sorted([r] + [others[i] for i in range(len(others)) if (m >> i) & 1])))
    return out


def fired_cells(cfg, params, prev: dict, nxt: dict, events: dict, r: int) -> list[tuple]:
    """Cells where reaction r fired this tick (located from the matter change net of the agents' own GRASP / RELEASE
    / death drops; [] if rx_cell_count[r] == 0). A cell where other reactions fired in the same tick as r is located
    by the summed change of that reaction set (only sets whose every reaction fired somewhere this tick count; with
    one reaction, or when no other reaction fires in cells, this is the single-reaction rule)."""
    cnt = np.asarray(events["rx_cell_count"])
    if int(cnt[r]) == 0:
        return []
    reac, prod = _rx(params, r)
    R = int(np.asarray(params["rx_reactants"]).shape[0])
    rd = (prod - reac) if R == 1 else None
    dm = (np.asarray(nxt["cell_matter"]).astype(np.int64) - np.asarray(prev["cell_matter"]).astype(np.int64)
          - agent_matter_contrib(np, cfg, prev, nxt, rd))
    hit = np.zeros(dm.shape[:2], bool)
    for S in cofire_sets(R, r):
        if any(int(cnt[q]) == 0 for q in S):
            continue
        d = sum((_rx(params, q)[1] - _rx(params, q)[0]) for q in S)
        hit |= np.all(dm == d[None, None, :], axis=-1)
    return [(int(y), int(x)) for y, x in zip(*np.nonzero(hit))]


def window_contains(cfg, state: dict, cells: list, j: int) -> bool:
    if int(state["agent_alive"][j]) == 0:
        return False
    y0, x0 = (int(v) for v in state["agent_pos"][j])
    c = cfg.view // 2
    return any(abs(y - y0) <= c and abs(x - x0) <= c for (y, x) in cells)


def front_cell(state: dict, j: int) -> tuple:
    y, x = (int(v) for v in state["agent_pos"][j])
    dy, dx = schema.DIRS[int(state["agent_dir"][j])]
    return y + dy, x + dx


def detect(cfg, params, record: dict, prev: dict, nxt: dict, events: dict, mem: dict | None = None) -> dict:
    """One transition -> {"trigger": bool, "observed": bool, "agents": [slot...], "world": bool, "cells": [...],
    "react_agents": [...], "credit": [A], "stage": bool} for the record's mechanism (see module docstring).
    ``chain_credit`` (family C) needs ``mem`` (a dict kept across the episode; ``new_mem(cfg)``): the trigger is an
    agent's cumulative credited chemistry over REACTs of the record's credit reactions turning positive; ``stage``
    is the gated cell reaction firing (fuel made)."""
    A = cfg.n_agents
    det = record["detector"]
    kind, r = det["kind"], int(det["reaction"])
    credit = np.asarray(intake_energy(np, cfg, prev, nxt)).astype(np.int64)
    applied = react_applied(cfg, params, prev, nxt)
    react_agents = [j for j in range(A) if applied[j] == r]
    out = {"trigger": False, "observed": False, "agents": [], "world": False, "cells": [],
           "react_agents": react_agents, "credit": credit.tolist(), "stage": False}
    if kind == "agent_react":
        need_pos = bool(det.get("credit_positive", False))
        hits = [j for j in react_agents if (credit[j] > 0 or not need_pos)]
        out.update(trigger=bool(hits), observed=bool(hits), agents=hits, stage=bool(hits))
    elif kind == "cell_firing":
        cells = fired_cells(cfg, params, prev, nxt, events, r)
        n = int(np.asarray(events["rx_cell_count"])[r])
        if n > 0:
            near = []
            for j in range(A):
                if int(prev["agent_alive"][j]) == 0:
                    continue
                own = tuple(int(v) for v in prev["agent_pos"][j])
                fr = front_cell(prev, j)
                for (y, x) in cells:
                    if (y, x) in (own, fr) or abs(y - fr[0]) + abs(x - fr[1]) == 1 or abs(y - own[0]) + abs(x - own[1]) == 1:
                        near.append(j)
                        break
            obs = any(window_contains(cfg, nxt, cells, j) for j in range(A)) if cells else False
            out.update(trigger=True, observed=bool(obs), agents=near, world=not near, cells=cells, stage=True)
    elif kind == "chain_credit":
        if mem is None:
            raise ValueError("chain_credit detection needs the episode memory (detect.new_mem)")
        cr = set(int(x) for x in det["credit_reactions"])
        before = mem["cum"].copy()
        for j in range(A):
            if applied[j] in cr:
                mem["cum"][j] += credit[j]
        hits = [j for j in range(A) if before[j] <= 0 < mem["cum"][j]]
        react_agents = [j for j in range(A) if applied[j] == int(det["fuel_reaction"])]
        out["react_agents"] = react_agents
        fired = int(np.asarray(events["rx_cell_count"])[r]) > 0 if det["reaction"] != det["fuel_reaction"] else False
        out.update(trigger=bool(hits), observed=bool(hits), agents=hits, stage=bool(fired))
    else:
        raise ValueError(f"unknown detector kind {kind!r}")
    return out


def new_mem(cfg) -> dict:
    return {"cum": np.zeros(cfg.n_agents, np.int64)}


# ------------------------------------------------------------------------------------------- batched (jax) detectors
def jax_detector(cfg, record: dict):
    """A jax function det(params_b, prev_b, next_b, events_b, cum_b) -> (trigger bool[B], observed bool[B], cum_b',
    stage bool[B]) for batched worlds (cum_b: int64 [B, A] per-agent episode memory, zeros at an episode start),
    equal to ``detect``'s trigger / observed / stage (tested against it). Used by the calibration's rollouts."""
    import jax.numpy as jnp
    det = record["detector"]
    kind, r = det["kind"], int(det["reaction"])
    need_pos = bool(det.get("credit_positive", False))
    A = cfg.n_agents
    c = cfg.view // 2
    rc = schema.a_react(cfg)
    single = len(record["laws"]) == 1 and int(record.get("n_reactions", 1)) == 1
    n_rx = int(record.get("n_reactions", len(record["laws"])))

    def applied_is(p, s0, s1, rr):
        reac = p["rx_reactants"][:, rr, :].astype(jnp.int64)        # [B, K]
        prod = p["rx_products"][:, rr, :].astype(jnp.int64)
        dc = s1["agent_carry"].astype(jnp.int64) - s0["agent_carry"].astype(jnp.int64)   # [B, A, K]
        ok = (s0["agent_alive"] > 0) & (s1["agent_last_action"] == rc) & (s1["agent_last_ok"] > 0)
        return jnp.all(dc == (prod - reac)[:, None, :], axis=-1) & ok

    def f(p, s0, s1, ev, cum):
        if kind == "agent_react":
            match = applied_is(p, s0, s1, r)
            if need_pos:
                match = match & (intake_energy(jnp, cfg, s0, s1) > 0)
            hit = jnp.any(match, axis=-1)
            return hit, hit, cum, hit
        if kind == "chain_credit":
            cr = sorted({int(x) for x in det["credit_reactions"]})
            m = applied_is(p, s0, s1, cr[0])
            for rr in cr[1:]:
                m = m | applied_is(p, s0, s1, rr)
            credit = intake_energy(jnp, cfg, s0, s1).astype(jnp.int64)
            cum2 = cum + jnp.where(m, credit, 0)
            hit = jnp.any((cum <= 0) & (cum2 > 0), axis=-1)
            stage = (ev["rx_cell_count"][:, r] > 0) if r != int(det["fuel_reaction"]) else jnp.zeros_like(hit)
            return hit, hit, cum2, stage
        reac = p["rx_reactants"][:, r, :].astype(jnp.int64)
        prod = p["rx_products"][:, r, :].astype(jnp.int64)
        rd = (prod - reac) if single else None
        dm = (s1["cell_matter"].astype(jnp.int64) - s0["cell_matter"].astype(jnp.int64)
              - agent_matter_contrib(jnp, cfg, s0, s1, rd))                                  # [B, H, W, K]
        fired = jnp.all(dm == (prod - reac)[:, None, None, :], axis=-1)                       # [B, H, W]
        for S in cofire_sets(n_rx, r)[1:]:                    # co-firing sets (fired_cells' rule; none if R == 1)
            dS = sum((p["rx_products"][:, q, :] - p["rx_reactants"][:, q, :]).astype(jnp.int64) for q in S)
            live = jnp.all(jnp.stack([ev["rx_cell_count"][:, q] > 0 for q in S]), axis=0)        # [B]
            fired = fired | (jnp.all(dm == dS[:, None, None, :], axis=-1) & live[:, None, None])
        trig = ev["rx_cell_count"][:, r] > 0
        H, W = cfg.height, cfg.width
        yy = jnp.arange(H)[None, None, :, None]
        xx = jnp.arange(W)[None, None, None, :]
        py = s1["agent_pos"][:, :, 0][:, :, None, None]
        px = s1["agent_pos"][:, :, 1][:, :, None, None]
        win = (jnp.abs(yy - py) <= c) & (jnp.abs(xx - px) <= c) & (s1["agent_alive"] > 0)[:, :, None, None]
        seen = jnp.any(win & fired[:, None, :, :], axis=(1, 2, 3))
        return trig, trig & seen, cum, trig

    return f
