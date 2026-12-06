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
  b: both arms with the real step, every difference explained by an enumerated cause; D6-27 accepted the causes).
* Observations: ``expected_message_obs`` / ``check_message_obs`` (C1(ii)): what each receiver's observation must
  encode, with ruling M14 (a heard sender whose cell is not SENSED - outside V, or inside V beyond the profile radius
  - goes to the heard_far quadrant summary when it exists; hearing does not depend on sight);
  ``compare_observations`` (C9, registered amendment D6-27): identical support in every grid channel and vec field
  and max |ref - jaxb| <= 1e-6.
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




# ---------------------------------------------------------------------------------------------- observations
# Directions (dy, dx) indexed by agent_dir: 0 N, 1 E, 2 S, 3 W (schema.DIRS), restated here.
_DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))
QUADRANTS = ("ahead", "right", "behind", "left")
C9_ATOL = 1e-6          # registered amendment (D6-27): identical support and max |ref - jaxb| <= 1e-6


def hear_far_on(cfg) -> bool:
    """The heard_far summary exists iff m3.hear_far is True, or "auto" and comm_range > view // 2 or unlimited."""
    m3 = _m3(cfg)
    if m3.hear_far in (True, False):
        return bool(m3.hear_far)
    return m3.comm_range < 0 or m3.comm_range > cfg.view // 2


def profile_radius(cfg, params, j: int) -> int:
    prof = _m3(cfg).profiles[int(np.asarray(params["agent_profile"])[j])]
    r = getattr(prof, "radius", None)
    return cfg.view // 2 if r is None else min(int(r), cfg.view // 2)


def egocentric(receiver_pos, receiver_dir: int, cell) -> tuple[int, int]:
    """(ahead, right) displacement of a world cell in the receiver's frame (forward = DIRS[dir], right =
    DIRS[(dir + 1) % 4]); window cell = (V//2 - ahead, V//2 + right)."""
    dy, dx = int(cell[0]) - int(receiver_pos[0]), int(cell[1]) - int(receiver_pos[1])
    f, r = _DIRS[int(receiver_dir) % 4], _DIRS[(int(receiver_dir) + 1) % 4]
    return dy * f[0] + dx * f[1], dy * r[0] + dx * r[1]


def quadrant(ahead: int, right: int) -> int:
    """Egocentric quadrant by the dominant axis, ties to ahead/behind (contract 4.2)."""
    if abs(ahead) >= abs(right):
        return 0 if ahead > 0 else 2
    return 1 if right > 0 else 3


def expected_message_obs(cfg, params, state) -> tuple[np.ndarray, np.ndarray | None]:
    """What every receiver's observation must encode about delivered utterances (contract 4.2 with ruling M14):
    msg[A, V, V, B, S] = 1 at the sender's window cell for heard senders whose cell is SENSED (inside the V x V
    window and within the receiver's profile radius); heard[A, 4, B, S] = min(1, count / 3) over heard senders whose
    cell is not sensed (outside V, or inside V beyond the radius), by egocentric quadrant, if the heard_far summary
    exists (else None and such senders are not perceived)."""
    A, V, S = cfg.n_agents, cfg.view, cfg.n_symbols
    f = frames(cfg, state)
    B = f.shape[1]
    ib = inbox(cfg, params, state)                                   # [receiver, sender, B]
    pos = np.asarray(state["agent_pos"]).astype(int)
    dirs = np.asarray(state["agent_dir"]).astype(int)
    msg = np.zeros((A, V, V, B, S), np.float64)
    far = hear_far_on(cfg)
    cnt = np.zeros((A, 4, B, S), np.float64)
    c = V // 2
    for j in range(A):
        rj = profile_radius(cfg, params, j)
        for i in range(A):
            if not ib[j, i].any():
                continue
            ahead, right = egocentric(pos[j], dirs[j], pos[i])
            sensed = max(abs(ahead), abs(right)) <= min(rj, c)
            for b in range(B):
                s = int(ib[j, i, b])
                if s == 0:
                    continue
                if sensed:
                    msg[j, c - ahead, c + right, b, s - 1] = 1.0
                elif far:
                    cnt[j, quadrant(ahead, right), b, s - 1] += 1.0
    return msg, (np.minimum(1.0, cnt / 3.0) if far else None)


def check_message_obs(cfg, params, state, grid, vec, grid_names, vec_names, atol: float = C9_ATOL) -> dict:
    """C1(ii): compare the receivers' observed message channels (grid ``msg_{b}_{s}``, vec ``heard_{q}_{b}_{s}``,
    located by name) with ``expected_message_obs``. grid: [A, V, V, C], vec: [A, F]. Returns mismatch counts."""
    msg, heard = expected_message_obs(cfg, params, state)
    A, V = cfg.n_agents, cfg.view
    B, S = msg.shape[3], msg.shape[4]
    gi = {n: k for k, n in enumerate(grid_names)}
    vi = {n: k for k, n in enumerate(vec_names)}
    out = Counter()
    G = np.asarray(grid, np.float64)
    for b in range(B):
        for s in range(S):
            name = f"msg_{b}_{s}"
            if name not in gi:
                out["missing_grid_channels"] += 1
                continue
            out["msg_cell_mismatches"] += int((np.abs(G[..., gi[name]] - msg[..., b, s]) > atol).sum())
    names = [f"heard_{q}_{b}_{s}" for q in QUADRANTS for b in range(B) for s in range(S)]
    present = [n in vi for n in names]
    if heard is None:
        out["unexpected_heard_fields"] += int(sum(present))
    else:
        X = np.asarray(vec, np.float64)
        for qi, q in enumerate(QUADRANTS):
            for b in range(B):
                for s in range(S):
                    n = f"heard_{q}_{b}_{s}"
                    if n not in vi:
                        out["missing_vec_fields"] += 1
                        continue
                    out["heard_mismatches"] += int((np.abs(X[:, vi[n]] - heard[:, qi, b, s]) > atol).sum())
    out["mismatches"] = sum(v for k, v in out.items() if k != "mismatches")
    return dict(out)


def compare_observations(ref_obs: dict, jax_obs: dict, atol: float = C9_ATOL, names: dict | None = None) -> dict:
    """C9 (registered amendment D6-27): for every key ("grid", "vec") the two observations must have IDENTICAL
    SUPPORT (the same set of nonzero entries) and max |ref - jaxb| <= atol in every entry. ``names`` optionally maps
    key -> channel / field names to report where the worst entries are."""
    out = {"pass": True, "keys": {}}
    for k in sorted(set(ref_obs) | set(jax_obs)):
        if k not in ref_obs or k not in jax_obs:
            out["keys"][k] = {"present_in_both": False}
            out["pass"] = False
            continue
        a = np.asarray(ref_obs[k], np.float64)
        b = np.asarray(jax_obs[k], np.float64)
        if a.shape != b.shape:
            out["keys"][k] = {"shape_ref": a.shape, "shape_jax": b.shape}
            out["pass"] = False
            continue
        supp = (a != 0) != (b != 0)
        diff = np.abs(a - b)
        rep = {"support_mismatches": int(supp.sum()), "max_abs_diff": float(diff.max()) if diff.size else 0.0}
        if names and k in names and diff.size:
            last = np.unravel_index(int(np.argmax(diff)), diff.shape)[-1]
            rep["worst_channel"] = names[k][last]
            if supp.any():
                rep["support_channels"] = sorted({names[k][int(ix[-1])] for ix in np.argwhere(supp)})[:20]
        rep["pass"] = rep["support_mismatches"] == 0 and rep["max_abs_diff"] <= atol
        out["keys"][k] = rep
        out["pass"] = out["pass"] and rep["pass"]
    return out


__all__ = ["line_cells", "reach", "speaking", "heard_count", "inbox", "frames", "bandwidth", "check_delivery",
           "cost_local", "cost_full", "CONE", "ENERGY_FIELDS", "hear_far_on", "profile_radius", "egocentric",
           "quadrant", "expected_message_obs", "check_message_obs", "compare_observations", "C9_ATOL", "QUADRANTS"]
