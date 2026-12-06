"""Counterfactual removal probe: is an artifact functional? (INTERFACE_CONTRACTS_v2 6.4, rulings L10, D6-19, D6-21)

PRIMARY VERDICT (D6-21, ``placebo_distribution_test``): an artifact is FUNCTIONAL iff its removal changes a declared
outcome TOTAL over the horizon (default: the target reaction's firings) by MORE than the largest change caused by any
of K >= 8 matched placebo removals (same shape, cell count and internal bond strengths, in the artifact's
neighbourhood, varied positions; ``matched_placebo_windows``) plus a preregistered margin. Per-tick divergence
(``run_branches`` first_divergence, ``probe_with_controls``) is reported as a DIAGNOSTIC only: in a deterministic,
thermally coupled world almost any nearby removal causes some per-tick divergence (E5/v2, D6-21).

The world is deterministic, so a fork is an exact copy and any divergence between a factual branch A and a
counterfactual branch B that differ only by a removal is caused by the removal (the noise floor is zero).

    s_b, sink = removal(backend, state_t0, F, "unbond")        # explicit probe-sink accounting
    rep = run_branches(backend, state_t0, F, "unbond", horizon, actions)          # one probe
    rep = probe_with_controls(backend, state_t0, F, actions, horizon, placebo=F_inert)   # + controls, verdict
    rep = run(store, sha, F, "unbond", horizon)                                   # kernel run store: open loop
                                                                                  # on the recorded actions

Removal modes (6.4):
* ``unbond`` (the E5 test): every bond with an endpoint in F -> 0, excitation and marks in F cleared; matter and
  heat stay. The stored bond energy (bond_energy per unit) and excitation energy (ex_energy per excited cell) go to
  an explicit probe sink in ``ledger_energy_out`` (no thermal perturbation), reported as ``probe_sink``.
* ``excise``: unbond, and the matter in F is removed (atoms to ``ledger_atoms_out``, chemical energy to
  ``ledger_energy_out``). Reported, but weaker (removing reactants trivially changes reactions).
* ``unrecord`` (v4 3.8): ONLY the records (``cell_record``) in F are cleared; matter, bonds, marks, excitation and
  heat stay (records carry no energy: the sink is 0). The record-removal test.
* ``scramble`` (v4, content control): every record in F keeps its symbol multiset but its non-blank symbols are
  rotated by one position (a deterministic derangement unless all symbols are equal) -- tests whether the record's
  CONTENT, not its presence, matters.
* All other modes also clear the records in F (records are inscriptions, like marks).
* ``relocate`` (extension, reported only; status F.json open issue F-1): unbond, then every F cell's matter is
  moved unchanged onto an isolated empty "dump" cell far from F and from the agents. Material, atoms and chemical
  energy stay in the world; only the arrangement is destroyed. Needed because under ruling L1 an UNBONDED line of
  contact conductors can still carry a pulse (when the per-cell threshold is 1), so ``unbond`` can miss function
  that the arrangement carries. Dump cells are excluded from the O3-O5 comparison.

Observables per tick: O1 agent energy, alive, position, carry; O2 ``rx_cell_count``, ``rx_agent_count``; O3 matter
on cells outside F; O4 heat outside F and O5 excitation outside F (reported only). **functional iff O1, O2 or O3
diverges within the horizon N** (N fixed per experiment in the registry before any probe runs, L10).
``first_divergence[O]`` is the tick offset k in 1..N of the first state t0 + k that differs (None = never).

Mandatory controls (6.4) in every E5 report: (i) null removal (F empty) must show no divergence in O1-O5 (a
determinism check of the backend and the branch machinery); (ii) a placebo -- the removal of a matched inert
artifact or of an equal-size region of loose matter -- must not be functional. The verdict is ``functional`` /
``not_functional`` only when both controls pass, else ``invalid_controls``.
"""
from __future__ import annotations

import json
from typing import Callable, Sequence

import numpy as np

from .backends import Backend, store_backend
from .labelling import degree

I64 = np.int64
OBSERVABLES = ("O1", "O2", "O3", "O4", "O5")
FUNCTIONAL_OBS = ("O1", "O2", "O3")
O1_FIELDS = ("agent_energy", "agent_alive", "agent_pos", "agent_carry")
MODES = ("unbond", "excise", "relocate", "unrecord", "scramble")


def _copy_state(state) -> dict:
    return {k: np.array(v, copy=True) for k, v in state.items()}


# ====================================================================== removal
def removal(backend: Backend, state, F: np.ndarray, mode: str = "unbond") -> tuple[dict, dict]:
    """The counterfactual start state ``removal(s_t0, F, mode)`` and its probe-sink record (contract 6.4).
    Pure: ``state`` is not modified. With ``F`` empty the result equals ``state`` (null removal)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    sp, params = backend.spec, backend.params
    F = np.asarray(F, bool)
    if F.shape != (sp.H, sp.W):
        raise ValueError(f"footprint shape {F.shape} != ({sp.H}, {sp.W})")
    s = _copy_state(state)
    sink = {"mode": mode, "footprint_cells": int(F.sum()), "bond_units": 0, "bond_energy": 0, "excited_cells": 0,
            "excitation_energy": 0, "matter_units": [0] * sp.K, "matter_energy": 0, "atoms": [0] * sp.NA}
    if "cell_record" in s:                            # v4 3.8: records are inscriptions (no energy)
        rec = s["cell_record"]
        sink["records"] = int((rec[F] != 0).any(-1).sum())
        sink["record_symbols"] = int((rec[F] != 0).sum())
        if mode == "scramble":
            changed = 0
            for y, x in zip(*np.nonzero(F)):
                r = rec[y, x]
                nz = np.flatnonzero(r)
                if nz.size > 1:
                    new = r.copy()
                    new[nz] = np.roll(r[nz], 1)
                    changed += int(not np.array_equal(new, r))
                    rec[y, x] = new
            sink["records_changed"] = changed
        else:
            rec[F] = 0
    if mode in ("unrecord", "scramble"):              # records only: matter, bonds, marks, excitation stay
        sink["total_energy"] = 0
        return s, sink
    if "cell_bond" in s:
        B = s["cell_bond"].astype(I64)
        Fe = F.copy()
        Fe[:, :-1] |= F[:, 1:]                       # the east bond of (y, x) touches F if (y, x) or (y, x+1) is in F
        Fs = F.copy()
        Fs[:-1, :] |= F[1:, :]
        units = int(B[:, :, 0][Fe].sum() + B[:, :, 1][Fs].sum())
        B[:, :, 0][Fe] = 0
        B[:, :, 1][Fs] = 0
        s["cell_bond"] = B.astype(state["cell_bond"].dtype)
        sink["bond_units"] = units
        sink["bond_energy"] = sp.bond_energy * units
    if "cell_excite" in s:
        exc = int(((s["cell_excite"] == 1) & F).sum())
        sink["excited_cells"] = exc
        sink["excitation_energy"] = backend.ex_energy * exc
        s["cell_excite"][F] = 0
    if "cell_mark" in s:
        s["cell_mark"][F] = 0
    if mode == "excise":
        mF = s["cell_matter"][F].astype(I64)
        tot = mF.sum(0)
        atoms = tot @ np.asarray(params["species_comp"], I64)
        sink["matter_units"] = tot.tolist()
        sink["matter_energy"] = int((mF @ np.asarray(params["species_mu"], I64)).sum())
        sink["atoms"] = atoms.tolist()
        s["ledger_atoms_out"] = (s["ledger_atoms_out"].astype(I64) + atoms).astype(state["ledger_atoms_out"].dtype)
        s["cell_matter"][F] = 0
    if mode == "relocate":
        src = [(int(y), int(x)) for y, x in zip(*np.nonzero(F & (s["cell_matter"].sum(-1) > 0)))]
        dumps = dump_cells(s, F, len(src))
        if len(dumps) < len(src):
            raise ValueError(f"relocate: only {len(dumps)} isolated dump cells for {len(src)} footprint cells")
        for c, d in zip(src, dumps):
            s["cell_matter"][d] = s["cell_matter"][c]
            s["cell_matter"][c] = 0
        sink["dump_cells"] = [list(d) for d in dumps]
    total = sink["bond_energy"] + sink["excitation_energy"] + sink["matter_energy"]
    sink["total_energy"] = total
    s["ledger_energy_out"] = np.asarray(int(s["ledger_energy_out"]) + total, dtype=np.asarray(
        state["ledger_energy_out"]).dtype)
    return s, sink


def dump_cells(state, F: np.ndarray, n: int) -> list:
    """``n`` empty, isolated cells (no matter, bond, mark or agent on the cell or its 4-neighbours; not adjacent
    to F or to each other; not ROCK), farthest from F and the alive agents first (ties by linear index)."""
    F = np.asarray(F, bool)
    H, W = F.shape
    hold = np.asarray(state["cell_matter"]).sum(-1) > 0
    busy = hold | F | (np.asarray(state["cell_terrain"]) == 1)
    if "cell_bond" in state:
        busy |= degree(state["cell_bond"]) > 0
    if "cell_mark" in state:
        busy |= np.asarray(state["cell_mark"]) > 0
    agents = [tuple(int(v) for v in state["agent_pos"][i]) for i in np.flatnonzero(np.asarray(state["agent_alive"]))]
    for c in agents:
        busy[c] = True
    near = busy.copy()
    near[1:] |= busy[:-1]
    near[:-1] |= busy[1:]
    near[:, 1:] |= busy[:, :-1]
    near[:, :-1] |= busy[:, 1:]
    ys, xs = np.nonzero(~near)
    if ys.size == 0 or n == 0:
        return []
    refs = np.asarray([(int(y), int(x)) for y, x in zip(*np.nonzero(F))] + agents)
    pts = np.stack([ys, xs], 1)
    dist = np.max(np.abs(pts[:, None, :] - refs[None, :, :]), axis=2).min(1) if len(refs) else np.zeros(ys.size)
    out: list = []
    for j in np.lexsort((ys * W + xs, -dist)):
        c = (int(ys[j]), int(xs[j]))
        if all(abs(c[0] - d[0]) + abs(c[1] - d[1]) > 2 for d in out):
            out.append(c)
            if len(out) == n:
                break
    return out


# ====================================================================== branches
def _diverged(a, b, ea, eb, outside):
    o1 = any(not np.array_equal(a[f], b[f]) for f in O1_FIELDS)
    o2 = any(not np.array_equal(np.asarray(ea[k]), np.asarray(eb[k])) for k in ("rx_cell_count", "rx_agent_count")
             if k in ea or k in eb)
    o3 = not np.array_equal(a["cell_matter"][outside], b["cell_matter"][outside])
    o4 = not np.array_equal(a["cell_heat"][outside], b["cell_heat"][outside])
    o5 = ("cell_excite" in a) and not np.array_equal(a["cell_excite"][outside], b["cell_excite"][outside])
    out = {"O1": o1, "O2": o2, "O3": o3, "O4": o4, "O5": bool(o5)}
    if "agent_read" in a:                             # v4 (reported only): what agents read, records outside F
        out["O6"] = bool(not np.array_equal(a["agent_read"], b["agent_read"]) or
                         not np.array_equal(a["cell_record"][outside], b["cell_record"][outside]))
    return out


def run_branches(backend: Backend, state0, F: np.ndarray, mode: str, horizon: int,
                 actions: np.ndarray | Callable | None = None, *, policy_factory: Callable | None = None,
                 check_invariants: bool = True, keep_series: bool = False) -> dict:
    """One removal probe from ``state0``: factual branch A (no removal) and counterfactual branch B
    (``removal(state0, F, mode)``) each run ``horizon`` ticks.

    ``actions``: int[N, A] (open loop: the same action sequence in both branches; the E5 default) or None (every
    agent WAITs). ``policy_factory``: closed loop instead -- called once per branch, returns ``policy(state) ->
    actions`` (fresh copies of the same learner checkpoint and RNG keys); reported as ``closed_loop``."""
    N = int(horizon)
    sp = backend.spec
    F = np.asarray(F, bool)
    if policy_factory is None:
        seq = np.zeros((N, sp.A), np.int32) if actions is None else np.asarray(actions, np.int32)
        if seq.shape != (N, sp.A):
            raise ValueError(f"open-loop actions must be int[{N}, {sp.A}], got {seq.shape}")
        pol_a = pol_b = None
    else:
        seq = None
        pol_a, pol_b = policy_factory(), policy_factory()
    a0 = _copy_state(state0)
    b0, sink = removal(backend, state0, F, mode)
    a, b = a0, b0
    outside = ~F
    for d in sink.get("dump_cells", ()):
        outside[tuple(d)] = False
    first = {o: None for o in OBSERVABLES + (("O6",) if "agent_read" in state0 else ())}
    rx_a = rx_b = None
    reads = [0, 0]
    inv = {"factual": True, "counterfactual": True, "first_failure": None}
    series = {"rx_factual": [], "rx_counterfactual": [], "matter_l1_outside": [], "agent_energy_diff": []}
    for k in range(N):
        acts_a = seq[k] if seq is not None else pol_a(a)              # a policy may return (actions, utter)
        acts_b = seq[k] if seq is not None else pol_b(b)
        a, ea = backend.step(a, acts_a)
        b, eb = backend.step(b, acts_b)
        if check_invariants:
            for name, s0, s1 in (("factual", a0, a), ("counterfactual", b0, b)):
                r = backend.invariants(s0, s1)
                if not r.get("ok", False):
                    inv[name] = False
                    if inv["first_failure"] is None:
                        inv["first_failure"] = {"branch": name, "tick_offset": k + 1,
                                                "report": {kk: (bool(v) if isinstance(v, (bool, np.bool_)) else str(v))
                                                           for kk, v in r.items()}}
        ra = np.asarray(ea.get("rx_cell_count", 0), I64) + np.asarray(ea.get("rx_agent_count", 0), I64)
        rb = np.asarray(eb.get("rx_cell_count", 0), I64) + np.asarray(eb.get("rx_agent_count", 0), I64)
        rx_a = ra if rx_a is None else rx_a + ra
        rx_b = rb if rx_b is None else rx_b + rb
        if "read_ok" in ea:
            reads[0] += int(np.asarray(ea["read_ok"]).sum())
            reads[1] += int(np.asarray(eb["read_ok"]).sum())
        for o, flag in _diverged(a, b, ea, eb, outside).items():
            if flag and first[o] is None:
                first[o] = k + 1
        if keep_series:
            series["rx_factual"].append(int(ra.sum()))
            series["rx_counterfactual"].append(int(rb.sum()))
            series["matter_l1_outside"].append(int(np.abs(a["cell_matter"][outside].astype(I64)
                                                          - b["cell_matter"][outside]).sum()))
            series["agent_energy_diff"].append((a["agent_energy"].astype(I64) - b["agent_energy"]).tolist())
    functional = any(first[o] is not None for o in FUNCTIONAL_OBS)
    rx_a = np.zeros(1, I64) if rx_a is None else rx_a
    rx_b = np.zeros(1, I64) if rx_b is None else rx_b
    t0 = int(np.asarray(state0["tick"]))
    rep = {
        "mode": mode, "horizon": N, "t0": t0, "actions": "closed_loop" if policy_factory else "open_loop",
        "footprint_cells": int(F.sum()), "probe_sink": sink,
        "first_divergence": first,
        "first_divergence_tick": {o: (None if v is None else t0 + v) for o, v in first.items()},
        "functional": bool(functional),
        "effects": {
            "reactions_factual": int(rx_a.sum()), "reactions_counterfactual": int(rx_b.sum()),
            "delta_reactions": int(rx_a.sum() - rx_b.sum()),
            "reactions_factual_per_rx": rx_a.tolist(), "reactions_counterfactual_per_rx": rx_b.tolist(),
            "agent_energy_factual": a["agent_energy"].astype(I64).tolist(),
            "agent_energy_counterfactual": b["agent_energy"].astype(I64).tolist(),
            "delta_agent_energy": (a["agent_energy"].astype(I64) - b["agent_energy"]).tolist(),
            "agent_carry_factual": a["agent_carry"].astype(I64).tolist(),
            "agent_carry_counterfactual": b["agent_carry"].astype(I64).tolist(),
            "matter_l1_outside_final": int(np.abs(a["cell_matter"][outside].astype(I64)
                                                  - b["cell_matter"][outside]).sum()),
            "heat_l1_outside_final": int(np.abs(a["cell_heat"][outside].astype(I64)
                                                - b["cell_heat"][outside]).sum()),
        },
        "invariants": inv if check_invariants else {"checked": False},
        "backend": backend.describe(),
    }
    if "read_ok" in state0 or "agent_read" in state0:
        rep["effects"]["reads_factual"], rep["effects"]["reads_counterfactual"] = reads
    if keep_series:
        rep["series"] = series
    return rep


# ====================================================================== controls and verdict
def loose_matter_placebo(state, F: np.ndarray, n: int | None = None, avoid_agents: bool = True) -> np.ndarray:
    """An equal-size set of loose-matter cells (holding matter, no bond, no mark, outside F), the farthest from F
    and from alive agents first (Chebyshev distance; ties by linear index). FEWER cells if not enough exist (the
    E5/v1 deviation found by review R: 6 vs 9 cells); E5/v2 uses ``inert_loose_placebo`` / a matched strip and
    asserts the size."""
    F = np.asarray(F, bool)
    H, W = F.shape
    n = int(F.sum()) if n is None else int(n)
    hold = np.asarray(state["cell_matter"]).sum(-1) > 0
    loose = hold & ~F
    if "cell_bond" in state:
        loose &= degree(state["cell_bond"]) == 0
    if "cell_mark" in state:
        loose &= np.asarray(state["cell_mark"]) == 0
    ys, xs = np.nonzero(loose)
    if ys.size == 0 or n == 0:
        return np.zeros((H, W), bool)
    refs = [(int(y), int(x)) for y, x in zip(*np.nonzero(F))]
    if avoid_agents:
        for i in np.flatnonzero(np.asarray(state["agent_alive"]) == 1):
            refs.append(tuple(int(v) for v in state["agent_pos"][i]))
    if refs:
        R = np.asarray(refs)
        dist = np.max(np.abs(np.stack([ys, xs], 1)[:, None, :] - R[None, :, :]), axis=2).min(1)
    else:
        dist = np.zeros(ys.size, I64)
    order = np.lexsort((ys * W + xs, -dist))
    out = np.zeros((H, W), bool)
    sel = order[:n]
    out[ys[sel], xs[sel]] = True
    return out


class PlaceboUnavailable(ValueError):
    """No placebo of the required size exists (E5/v2: the run must fail, never use a smaller placebo)."""


def inert_loose_placebo(backend: Backend, state, F: np.ndarray, n: int) -> np.ndarray:
    """E5/v2 fallback matched placebo: exactly ``n`` loose cells (matter, no bond, no mark, not in F, no agent) whose
    content cannot take part in any reaction (for every reaction, some reactant or the catalyst is missing) and holds
    no mobile species, NEAREST to F first (inside the activity; ties by linear index). Raises PlaceboUnavailable if
    fewer than ``n`` exist (unlike ``loose_matter_placebo``, never returns fewer cells)."""
    F = np.asarray(F, bool)
    P = backend.params
    H, W = F.shape
    m = np.asarray(state["cell_matter"]).astype(I64)
    ok = (m.sum(-1) > 0) & ~F
    if "cell_bond" in state:
        ok &= degree(state["cell_bond"]) == 0
    if "cell_mark" in state:
        ok &= np.asarray(state["cell_mark"]) == 0
    for i in np.flatnonzero(np.asarray(state["agent_alive"])):
        ok[tuple(int(v) for v in state["agent_pos"][i])] = False
    reac = np.asarray(P["rx_reactants"], I64)
    cat = np.asarray(P["rx_catalyst"], I64)
    for r in range(reac.shape[0]):
        can = np.all(m >= reac[r][None, None, :], axis=-1)
        if cat[r] >= 0:
            can &= m[:, :, cat[r]] >= 1
        ok &= ~can
    mob = np.asarray(P["species_mobility"], I64) > 0
    ok &= ~(m[:, :, mob] > 0).any(-1) if mob.any() else True
    ys, xs = np.nonzero(ok)
    if ys.size < n:
        raise PlaceboUnavailable(f"only {ys.size} inert loose cells for a placebo of {n} cells")
    fy, fx = np.nonzero(F)
    R = np.stack([fy, fx], 1)
    dist = np.max(np.abs(np.stack([ys, xs], 1)[:, None, :] - R[None, :, :]), axis=2).min(1) if len(R) else 0 * ys
    sel = np.lexsort((ys * W + xs, dist))[:n]
    out = np.zeros((H, W), bool)
    out[ys[sel], xs[sel]] = True
    return out


# ====================================================================== D6-21 primary verdict
OUTCOMES = ("target_reactions", "agent_energy", "agent_carry", "reads")


def outcome_totals(rep: dict, outcome: str, reaction: int | None = None, species: int | None = None) -> tuple:
    """(factual, counterfactual) TOTAL of a declared outcome over the horizon from a ``run_branches`` report:
    target_reactions = cell + agent firings of ``reaction``; agent_energy = summed final agent energy; agent_carry =
    summed final carry (of ``species``, or all species)."""
    e = rep["effects"]
    if outcome == "target_reactions":
        return int(e["reactions_factual_per_rx"][reaction]), int(e["reactions_counterfactual_per_rx"][reaction])
    if outcome == "agent_energy":
        return int(sum(e["agent_energy_factual"])), int(sum(e["agent_energy_counterfactual"]))
    if outcome == "reads":                            # v4: successful READs over the horizon (all agents)
        return int(e.get("reads_factual", 0)), int(e.get("reads_counterfactual", 0))
    if outcome == "agent_carry":
        fa, cf = np.asarray(e["agent_carry_factual"]), np.asarray(e["agent_carry_counterfactual"])
        if species is not None:
            return int(fa[:, species].sum()), int(cf[:, species].sum())
        return int(fa.sum()), int(cf.sum())
    raise ValueError(f"outcome must be one of {OUTCOMES}")


def _internal_bonds(state, F: np.ndarray) -> list:
    """sorted strengths of the bonds with BOTH endpoints in F."""
    B = np.asarray(state["cell_bond"]) if "cell_bond" in state else None
    if B is None:
        return []
    out = []
    for y, x in zip(*np.nonzero(F)):
        if x + 1 < F.shape[1] and F[y, x + 1] and B[y, x, 0] > 0:
            out.append(int(B[y, x, 0]))
        if y + 1 < F.shape[0] and F[y + 1, x] and B[y, x, 1] > 0:
            out.append(int(B[y, x, 1]))
    return sorted(out)


def matched_placebo_windows(state, F: np.ndarray, region: np.ndarray, K: int, d_max: int = 2) -> list:
    """Up to K matched placebo footprints for test footprint F (D6-21): translates of F's exact cell pattern that lie
    entirely in ``region`` (cells of inert structures), are disjoint from F, have every cell within Chebyshev
    distance ``d_max`` of F, and have the same internal bond strengths as F (same multiset, every internal edge of
    the translated pattern bonded). Ordered by (max cell distance to F, dy, dx); the nearest K are returned."""
    F = np.asarray(F, bool)
    region = np.asarray(region, bool)
    H, W = F.shape
    cells = np.argwhere(F)
    if cells.size == 0:
        return []
    want = _internal_bonds(state, F)
    cand = []
    span = d_max + int(np.ptp(cells[:, 0])) + int(np.ptp(cells[:, 1])) + 1
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            if dy == 0 and dx == 0:
                continue
            t = cells + np.array([dy, dx])
            if (t[:, 0] < 0).any() or (t[:, 0] >= H).any() or (t[:, 1] < 0).any() or (t[:, 1] >= W).any():
                continue
            M = np.zeros_like(F)
            M[t[:, 0], t[:, 1]] = True
            if (M & F).any() or not region[M].all():
                continue
            dist = np.max(np.abs(t[:, None, :] - cells[None, :, :]), axis=2).min(1).max()
            if dist > d_max or _internal_bonds(state, M) != want:
                continue
            cand.append((int(dist), dy, dx, M))
    cand.sort(key=lambda c: c[:3])
    return [c[3] for c in cand[:K]]


def placebo_distribution_test(backend: Backend, state0, F: np.ndarray, placebos: list, actions, horizon: int,
                              mode: str = "excise", outcome: str = "target_reactions", reaction: int | None = None,
                              species: int | None = None, margin: int = 2, positive_controls: list | None = None,
                              secondary: tuple = ("agent_energy", "agent_carry"),
                              policy_factory=None) -> dict:
    """D6-21 primary verdict. Runs the test removal, every placebo removal and every positive control with the same
    open-loop actions; |factual - counterfactual| of the declared outcome total is the effect. functional iff
    effect(test) > max(effect(placebos)) + margin; each positive control must also exceed that bound. Per-tick
    first-divergence ticks are kept per branch as diagnostics."""
    kw = dict(reaction=reaction, species=species)

    def one(Fm):
        rep = run_branches(backend, state0, Fm, mode, horizon, actions, policy_factory=policy_factory)
        a, b = outcome_totals(rep, outcome, **kw)
        sec = {}
        for o in secondary:
            sa, sb = outcome_totals(rep, o, species=species)
            sec[o] = {"factual": sa, "counterfactual": sb, "delta": abs(sa - sb)}
        return {"cells": int(np.sum(Fm)), "totals": [a, b], "delta": abs(a - b), "secondary": sec,
                "first_divergence": rep["first_divergence"], "probe_sink_energy": rep["probe_sink"]["total_energy"],
                "internal_bonds": _internal_bonds(state0, Fm),
                "invariants": {k: rep["invariants"].get(k) for k in ("factual", "counterfactual")}}
    test = one(F)
    plc = [one(P) for P in placebos]
    pmax = max((p["delta"] for p in plc), default=None)
    bound = None if pmax is None else pmax + int(margin)
    pcs = []
    for Pc in positive_controls or []:
        r = one(Pc)
        r["exceeds_placebo_bound"] = bound is not None and r["delta"] > bound
        pcs.append(r)
    return {"definition": "D6-21", "mode": mode, "outcome": outcome, "reaction": reaction, "margin": int(margin),
            "actions": "closed_loop" if policy_factory is not None else "open_loop",
            "horizon": int(horizon), "K": len(plc), "test": test, "placebos": plc, "placebo_max": pmax,
            "bound": bound, "functional": bound is not None and test["delta"] > bound,
            "positive_controls": pcs}


def matched_record_placebos(state, F: np.ndarray, K: int, d_max: int = 2) -> list:
    """Up to K matched placebo footprints for a RECORD removal (v4 3.8 with D6-21): translates of F's exact cell
    pattern, disjoint from F, every cell within Chebyshev ``d_max`` of F, such that each translated cell holds matter
    and a non-blank record with the SAME number of non-blank symbols as the corresponding F cell. Nearest first
    (max distance, dy, dx). Fewer than K means the placebo set cannot be built (the caller's test is then invalid)."""
    F = np.asarray(F, bool)
    if "cell_record" not in state:
        return []
    rec = np.asarray(state["cell_record"])
    cnt = (rec != 0).sum(-1)
    hold = np.asarray(state["cell_matter"]).sum(-1) > 0
    H, W = F.shape
    cells = np.argwhere(F)
    if cells.size == 0:
        return []
    want = cnt[F]
    cand = []
    span = d_max + int(np.ptp(cells[:, 0])) + int(np.ptp(cells[:, 1])) + 1
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            if dy == 0 and dx == 0:
                continue
            t = cells + np.array([dy, dx])
            if (t[:, 0] < 0).any() or (t[:, 0] >= H).any() or (t[:, 1] < 0).any() or (t[:, 1] >= W).any():
                continue
            M = np.zeros_like(F)
            M[t[:, 0], t[:, 1]] = True
            if (M & F).any():
                continue
            if not (hold[t[:, 0], t[:, 1]].all() and np.array_equal(cnt[t[:, 0], t[:, 1]], want)) or (want == 0).any():
                continue
            dist = np.max(np.abs(t[:, None, :] - cells[None, :, :]), axis=2).min(1).max()
            if dist > d_max:
                continue
            cand.append((int(dist), dy, dx, M))
    cand.sort(key=lambda c: c[:3])
    return [c[3] for c in cand[:K]]


def probe_with_controls(backend: Backend, state0, F: np.ndarray, actions, horizon: int, mode: str = "unbond", *,
          placebo: np.ndarray | None = None, placebo_kind: str | None = None, policy_factory=None,
          keep_series: bool = False) -> dict:
    """The removal probe of F with both mandatory controls and a structured verdict (contract 6.4, E5).

    ``placebo``: footprint of a matched inert artifact (``placebo_kind = "inert_artifact"``); default: an
    equal-size region of loose matter (``loose_matter_placebo``, kind ``"loose_matter"``)."""
    kw = dict(policy_factory=policy_factory, keep_series=keep_series)
    test = run_branches(backend, state0, F, mode, horizon, actions, **kw)
    null = run_branches(backend, state0, np.zeros_like(np.asarray(F, bool)), mode, horizon, actions, **kw)
    if placebo is None:
        placebo = loose_matter_placebo(state0, F)
        placebo_kind = placebo_kind or "loose_matter"
    else:
        placebo_kind = placebo_kind or "inert_artifact"
    plc = run_branches(backend, state0, placebo, mode, horizon, actions, **kw)
    null_ok = all(v is None for v in null["first_divergence"].values())
    placebo_ok = not plc["functional"]
    inv_ok = all(r["invariants"].get(b, True) for r in (test, null, plc) for b in ("factual", "counterfactual"))
    if not (null_ok and placebo_ok):
        verdict = "invalid_controls"
    else:
        verdict = "functional" if test["functional"] else "not_functional"
    return {
        "verdict": verdict, "functional": test["functional"] and null_ok and placebo_ok,
        "mode": mode, "horizon": int(horizon), "test": test,
        "controls": {"null": {"ok": null_ok, "report": null},
                     "placebo": {"ok": placebo_ok, "kind": placebo_kind, "footprint_cells": int(np.sum(placebo)),
                                 "report": plc}},
        "invariants_ok": bool(inv_ok),
    }


def compact(report: dict) -> dict:
    """A short view of a ``probe_with_controls`` / ``run_branches`` report (verdict, divergence ticks, effect sizes)."""
    def one(r):
        e = r["effects"]
        return {"functional": r["functional"], "footprint_cells": r["footprint_cells"],
                "first_divergence": r["first_divergence"], "reactions": [e["reactions_factual"],
                                                                         e["reactions_counterfactual"]],
                "reactions_per_rx": [e["reactions_factual_per_rx"], e["reactions_counterfactual_per_rx"]],
                "delta_agent_energy": e["delta_agent_energy"], "matter_l1_outside_final": e["matter_l1_outside_final"],
                "probe_sink_energy": r["probe_sink"]["total_energy"],
                "invariants": {k: v for k, v in r["invariants"].items() if k in ("factual", "counterfactual")}}
    if "test" not in report:
        return one(report)
    return {"verdict": report["verdict"], "mode": report["mode"], "horizon": report["horizon"],
            "test": one(report["test"]), "null": one(report["controls"]["null"]["report"]),
            "placebo": {"kind": report["controls"]["placebo"]["kind"],
                        **one(report["controls"]["placebo"]["report"])}}


# ====================================================================== kernel run store
def run(store, sha: str, F: np.ndarray, mode: str = "unbond", horizon: int = 64,
        actions: str | np.ndarray | None = "open_loop", *, backend: str = "ref", policy_factory=None,
        placebo: np.ndarray | None = None, controls: bool = True, record: bool = False,
        tag: str | None = None) -> dict:
    """Removal probe at checkpoint ``sha`` of a kernel run (contract 6.6 ``evalx.probe.run``).

    ``actions="open_loop"`` uses the run's recorded actions for ticks [t0, t0 + horizon) (the log must reach that
    far); an int[N, A] array or a ``policy_factory`` (closed loop) may be given instead. ``record=True`` also
    writes both branches into the store: A as a fork of the run at ``sha``, B as a new run
    ``<run_id>.probe-<tag>-B`` whose manifest meta records the parent, footprint and ``probe_sink``."""
    be = store_backend(store, backend)
    state0 = store.load(sha)
    t0 = int(state0["tick"])
    if isinstance(actions, str):
        if actions != "open_loop":
            raise ValueError("actions must be 'open_loop', an int[N, A] array, or None with a policy_factory")
        seq = store.actions(t0, t0 + int(horizon))
    else:
        seq = actions
    if controls:
        rep = probe_with_controls(be, state0, F, seq, horizon, mode, placebo=placebo,
                                  policy_factory=policy_factory)
    else:
        rep = run_branches(be, state0, F, mode, horizon, seq, policy_factory=policy_factory)
    rep["store"] = {"run_id": store.run_id, "sha": sha, "t0": t0}
    if record:
        if policy_factory is not None:
            raise ValueError("record=True supports open-loop probes only")
        rep["store"]["branches"] = _record_branches(store, sha, be, state0, F, mode, np.asarray(seq, np.int32),
                                                    tag or f"t{t0}")
    return rep


def _record_branches(store, sha, be: Backend, state0, F, mode, seq, tag) -> dict:
    from ..kernel.store import RunStore
    a_id = store.fork(sha, f"probe-{tag}-A")
    b_state, sink = removal(be, state0, F, mode)
    b_id = f"{store.run_id}.probe-{tag}-B"
    out = {}
    with RunStore(store.root, a_id, durable=store.durable) as sa:
        out["factual"] = _append_branch(sa, be, state0, seq)
    man = store.manifest
    meta = {"probe": {"parent": {"run_id": store.run_id, "sha": sha, "tick": int(state0["tick"])},
                      "mode": mode, "footprint": np.argwhere(np.asarray(F, bool)).tolist(),
                      "probe_sink": sink, "branch": "counterfactual"}}
    with RunStore(store.root, b_id, durable=store.durable) as sb:
        sb.init(store.cfg, int(man["seed"]), store.params, meta, trace_level=int(man["trace_level"]))
        sb.checkpoint(b_state)
        out["counterfactual"] = _append_branch(sb, be, b_state, seq)
    out["run_ids"] = {"factual": a_id, "counterfactual": b_id}
    return out


def _append_branch(st, be: Backend, state, seq) -> dict:
    t0 = int(state["tick"])
    evs = []
    s = state
    for k in range(seq.shape[0]):
        s, ev = be.step(s, seq[k])
        evs.append(ev)
    st.append(t0, seq, evs)
    sha = st.checkpoint(s)
    return {"final_sha": sha, "ticks": int(seq.shape[0])}


def to_json(report: dict) -> str:
    return json.dumps(report, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def footprint_from_cells(cells: Sequence, H: int, W: int) -> np.ndarray:
    F = np.zeros((H, W), bool)
    for y, x in cells:
        F[int(y), int(x)] = True
    return F
