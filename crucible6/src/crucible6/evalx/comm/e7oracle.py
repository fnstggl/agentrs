"""E7 oracles (PROCEDURES.md E7/v2; INTERFACE_CONTRACTS_v3 3.5, 3.6, 3.10 with rulings M2, M12, M13).

Independent re-statements of the contract, written here from the contract text (they never import ``ref.step3``;
the transition functions under test are passed in):

* ``line_cells(a, b)``: the lattice cells strictly between sender a and receiver b on the integer-error Bresenham
  line drawn FROM THE SENDER (M12: err = dx - dy; e2 = 2 err; x steps when e2 > -dy, then y steps when e2 < dx).
  The line is not symmetric (32 of the 120 offsets within Chebyshev 5 give different cell sets in the two
  directions): a documented property of the world.
* ``reach``: i != j, both alive, Chebyshev distance <= comm_range (or comm_range = -1), receiver's profile has
  ``messages``, and (line of sight on) no ROCK on ``line_cells(sender, receiver)``.
* ``speaking`` / ``heard_count`` (M13): only senders with a non-silent end-of-tick frame count; heard_count[j] =
  number of speaking senders i with reach(i -> j).
* ``inbox``: receiver j perceives sender i's frame iff reach(i -> j), else zeros.
* ``check_delivery``: compares the oracle with the implementation's inbox and events["heard_count"], with coverage.
* Utterance cost (V3-10): ``cost_local`` (check a: both arms with ``environment=False``) and ``cost_full`` (check
  b: both arms with the real step, every difference explained by an enumerated cause).
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np

ROCK = 1
CONE = 2            # Chebyshev radius of one tick's causal reach of a heat difference at the speaker's cell (b)
ENERGY_FIELDS = ("cell_heat", "ledger_energy_out")       # where the c heat units travel (check b compares them
                                                         # through the exact energy identity, not cell by cell)


# ---------------------------------------------------------------------------------------------- geometry
def line_cells(a, b) -> list[tuple[int, int]]:
    """Cells strictly between a = (y0, x0) (sender) and b = (y1, x1) (receiver), integer-error Bresenham from a."""
    y, x = int(a[0]), int(a[1])
    y1, x1 = int(b[0]), int(b[1])
    dy, dx = abs(y1 - y), abs(x1 - x)
    sy = 1 if y1 > y else -1
    sx = 1 if x1 > x else -1
    err = dx - dy
    out = []
    while (y, x) != (y1, x1):
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
        if (y, x) != (y1, x1):
            out.append((y, x))
    return out


def _m3(cfg):
    m3 = getattr(cfg, "m3", None)
    if m3 is None:
        raise ValueError("not a v3 world")
    return m3


def bandwidth(cfg) -> int:
    m3 = _m3(cfg)
    return 0 if m3.channel == "emit" else int(m3.bandwidth)


def frames(cfg, state) -> np.ndarray:
    """int[A, B]: what each slot sent during the last tick (emit mode: agent_signal as one symbol)."""
    if bandwidth(cfg) == 0:
        return np.asarray(state["agent_signal"]).astype(np.int64).reshape(-1, 1)
    return np.asarray(state["agent_utter"]).astype(np.int64)


def speaking(cfg, state) -> np.ndarray:
    alive = np.asarray(state["agent_alive"]) == 1
    return alive & (frames(cfg, state) > 0).any(axis=1)


def reach(cfg, params, state) -> tuple[np.ndarray, np.ndarray]:
    """(reach[sender, receiver], blocked_by_rock[sender, receiver]) of the end-of-tick state."""
    m3 = _m3(cfg)
    A = cfg.n_agents
    alive = np.asarray(state["agent_alive"]) == 1
    pos = np.asarray(state["agent_pos"]).astype(int)
    terr = np.asarray(state["cell_terrain"])
    prof = np.asarray(params["agent_profile"]).astype(int)
    r = np.zeros((A, A), bool)
    blocked = np.zeros((A, A), bool)
    for i in range(A):
        for j in range(A):
            if i == j or not alive[i] or not alive[j] or not m3.profiles[int(prof[j])].messages:
                continue
            d = int(max(abs(pos[i, 0] - pos[j, 0]), abs(pos[i, 1] - pos[j, 1])))
            if m3.comm_range >= 0 and d > m3.comm_range:
                continue
            if m3.line_of_sight and any(terr[c] == ROCK for c in line_cells(pos[i], pos[j])):
                blocked[i, j] = True
                continue
            r[i, j] = True
    return r, blocked


def heard_count(cfg, params, state) -> np.ndarray:
    """M13: number of SPEAKING senders in reach of each receiver."""
    r, _ = reach(cfg, params, state)
    return (r & speaking(cfg, state)[:, None]).sum(axis=0)


def inbox(cfg, params, state) -> np.ndarray:
    """int[receiver, sender, B]: the sender's frame where reach(sender -> receiver), else zeros."""
    r, _ = reach(cfg, params, state)
    f = frames(cfg, state)
    A, B = f.shape
    return np.where(r.T[:, :, None], np.broadcast_to(f, (A, A, B)), 0)


def check_delivery(cfg, params, state, events, impl_inbox: np.ndarray | None = None,
                   observed_inbox: np.ndarray | None = None) -> dict:
    """Oracle vs implementation for one end-of-tick state: the implementation's inbox (e.g. ref.step3.inbox),
    events["heard_count"], and optionally the inbox decoded from the receivers' observations. Returns mismatch
    counts and coverage counts."""
    r, blocked = reach(cfg, params, state)
    sp = speaking(cfg, state)
    ib = inbox(cfg, params, state)
    out = Counter()
    if impl_inbox is not None:
        out["inbox_mismatch_pairs"] += int(np.any(np.asarray(impl_inbox) != ib, axis=2).sum())
    if observed_inbox is not None:
        out["observation_mismatch_pairs"] += int(np.any(np.asarray(observed_inbox) != ib, axis=2).sum())
    hc = heard_count(cfg, params, state)
    out["heard_count_mismatch"] += int((np.asarray(events["heard_count"]) != hc).sum())
    m3 = _m3(cfg)
    alive = np.asarray(state["agent_alive"]) == 1
    pos = np.asarray(state["agent_pos"]).astype(int)
    half = cfg.view // 2
    for i in np.flatnonzero(sp):
        for j in range(cfg.n_agents):
            if j == i or not alive[j]:
                continue
            d = int(np.abs(pos[i] - pos[j]).max())
            if r[i, j]:
                out["delivered_pairs"] += 1
                if d > half:
                    out["hear_far_deliveries"] += 1
            elif blocked[i, j]:
                out["line_of_sight_blocks"] += 1
            elif m3.comm_range >= 0 and d > m3.comm_range:
                out["range_non_deliveries"] += 1
    return dict(out)


# ---------------------------------------------------------------------------------------------- utterance cost
def _diff_fields(a: dict, b: dict) -> dict:
    return {k: np.argwhere(np.asarray(a[k]) != np.asarray(b[k])) for k in a
            if not np.array_equal(np.asarray(a[k]), np.asarray(b[k]))}


def cost_local(step_envfree: Callable, cfg, params, state, actions, utter, i: int) -> dict:
    """Check (a): arms S (utterance) and Q (speaker i silent) with ``environment=False``. Allowed differences:
    agent_energy[i] and agent_last_denergy[i] by exactly c (Q - S), cell_heat at i's post-action cell by c (S - Q),
    agent_utter[i] (the utterance itself). A speaker death in S is expected only if energy_i(Q) == c (it paid its
    last energy) and is then reported as "expected_death" with its consequences (slot i's fields, matter at its
    cell). An unaffordable utterance (S sends nothing) requires S == Q on every field. Anything else: "fail"."""
    u = np.asarray(utter)
    c = int((u[i] > 0).sum()) * int(_m3(cfg).utter_cost)
    q = u.copy()
    q[i] = 0
    S, _ = step_envfree(cfg, params, state, actions, u)
    Q, _ = step_envfree(cfg, params, state, actions, q)
    diff = _diff_fields(S, Q)
    if not np.asarray(S["agent_utter"])[i].any():
        return {"kind": "unaffordable" if not diff else "fail", "c": c, "fields": sorted(diff)}
    y, x = (int(v) for v in np.asarray(Q["agent_pos"])[i])
    bad = []
    eQ, eS = int(Q["agent_energy"][i]), int(S["agent_energy"][i])
    dQ, dS = int(Q["agent_last_denergy"][i]), int(S["agent_last_denergy"][i])
    if eQ - eS != c or dQ - dS != c:
        bad.append("speaker_energy")
    death = int(S["agent_alive"][i]) == 0 and int(Q["agent_alive"][i]) == 1
    if death and eQ != c:
        bad.append("unexpected_death")
    for k, idx in diff.items():
        if k in ("agent_energy", "agent_last_denergy", "agent_utter"):
            if any(int(r[0]) != i for r in idx):
                bad.append(k)
        elif k == "cell_heat":
            if [tuple(r) for r in idx] != [(y, x)] or int(S["cell_heat"][y, x]) - int(Q["cell_heat"][y, x]) != c:
                bad.append(k)
        elif death and k.startswith("agent_") and all(int(r[0]) == i for r in idx):
            pass                                              # the speaker's own slot after its death
        elif death and k == "cell_matter" and all((int(r[0]), int(r[1])) == (y, x) for r in idx):
            pass                                              # its carry dropped on its cell (step 4)
        else:
            bad.append(k)
    kind = "fail" if bad else ("expected_death" if death else "exact")
    return {"kind": kind, "c": c, "fields": sorted(diff), "bad": sorted(set(bad))}


def cost_full(step: Callable, cfg, params, state, actions, utter, i: int) -> dict:
    """Check (b): arms S and Q with the real transition. Required: agent_energy[i] and agent_last_denergy[i] differ by
    exactly c (Q - S); each arm satisfies the exact energy and atom identities; every difference in a field other than
    the energy-carrying fields (cell_heat, ledger_energy_out) and the utterance itself is explained by an enumerated
    cause: "speaker_death" (S kills the speaker, allowed only if energy_i(Q) == c: slot i's fields and matter within
    Chebyshev 1 of its cell), or "heat_threshold" (cell_matter / cell_excite / cell_bond / cell_mark within Chebyshev 2
    of the speaker's cell while at least one heat-threshold process count differs between the arms: per-reaction
    spontaneous firings rx_cell_count, ex_fired, bond_units_broken). Anything else is "unexplained" and fails."""
    from ...ref.invariants import invariants as inv
    u = np.asarray(utter)
    c = int((u[i] > 0).sum()) * int(_m3(cfg).utter_cost)
    q = u.copy()
    q[i] = 0
    S, evS = step(cfg, params, state, actions, u)
    Q, evQ = step(cfg, params, state, actions, q)
    res = {"c": c, "causes": Counter(), "unexplained": [], "fields": []}
    for arm, st in (("S", S), ("Q", Q)):
        rep = inv(cfg, params, state, st)
        if not (rep["energy_ok"] and rep["atoms_ok"]):
            res["unexplained"].append(f"conservation_{arm}")
    if not np.asarray(S["agent_utter"])[i].any():
        diff = _diff_fields(S, Q)
        res["kind"] = "unaffordable" if not diff else "fail"
        res["fields"] = sorted(diff)
        if diff:
            res["unexplained"] += sorted(diff)
        return res
    eQ, eS = int(Q["agent_energy"][i]), int(S["agent_energy"][i])
    if eQ - eS != c or int(Q["agent_last_denergy"][i]) - int(S["agent_last_denergy"][i]) != c:
        res["unexplained"].append("speaker_energy")
    death = int(S["agent_alive"][i]) == 0 and int(Q["agent_alive"][i]) == 1
    if death and eQ != c:
        res["unexplained"].append("unexpected_death")
    y, x = (int(v) for v in np.asarray(Q["agent_pos"])[i])
    proc = []
    if not np.array_equal(np.asarray(evS.get("rx_cell_count", 0)), np.asarray(evQ.get("rx_cell_count", 0))):
        proc.append("reaction")
    for key, name in (("ex_fired", "excitation"), ("bond_units_broken", "bond_melt")):
        if key in evS and int(np.asarray(evS[key])) != int(np.asarray(evQ[key])):
            proc.append(name)
    diff = _diff_fields(S, Q)
    res["fields"] = sorted(diff)
    for k, idx in diff.items():
        if k in ENERGY_FIELDS or k == "agent_utter" and all(int(r[0]) == i for r in idx):
            continue
        if k in ("agent_energy", "agent_last_denergy") and all(int(r[0]) == i for r in idx):
            continue
        if death and k.startswith("agent_") and all(int(r[0]) == i for r in idx):
            res["causes"]["speaker_death"] += 1
            continue
        if k in ("cell_matter", "cell_excite", "cell_bond", "cell_mark"):
            far = [r for r in idx if max(abs(int(r[0]) - y), abs(int(r[1]) - x)) > CONE]
            near1 = all(max(abs(int(r[0]) - y), abs(int(r[1]) - x)) <= 1 for r in idx)
            if not far and proc:
                for p in proc:
                    res["causes"][f"heat_threshold:{p}"] += 1
                continue
            if not far and death and k == "cell_matter" and near1:
                res["causes"]["speaker_death"] += 1
                continue
        res["unexplained"].append(k)
    if death:
        res["causes"]["speaker_death_events"] += 1
    res["kind"] = "fail" if res["unexplained"] else ("explained" if res["causes"] else "exact")
    res["causes"] = dict(res["causes"])
    return res


__all__ = ["line_cells", "reach", "speaking", "heard_count", "inbox", "frames", "bandwidth", "check_delivery",
           "cost_local", "cost_full", "CONE", "ENERGY_FIELDS"]
