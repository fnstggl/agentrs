"""Evaluator-side functional verification of artifacts in the discovery families D-F (WS-FAM). EVALUATOR SIDE ONLY.

An artifact here is a persistent, agent-made arrangement: matter placed by agents (families D/F, v1 profile) or a
bonded component (v2 profile). Whether it is FUNCTIONAL is decided causally, never from its shape or persistence
(RECOVERY_DIRECTIVE 9; INTERFACE_CONTRACTS_v2 6.4 with rulings L10, D6-19 F-1 and D6-21):

* The world is forked at a checkpoint t0 into a factual branch and counterfactual branches. Every branch runs the
  same OPEN-LOOP action sequence for a fixed horizon N on the reference simulator, with the exact invariant check of
  every tick (``crucible6.artifacts.probe.run_branches``, reused unchanged).
* TEST removal: the artifact is taken away while everything else stays:
  - ``unbond`` (contract 6.4: bonds with an endpoint in the footprint -> 0, bond energy to the probe sink), for
    bonded artifacts (BOND-FUNCTIONAL, D6-19);
  - ``placed`` (this module): only the units an agent PLACED in the footprint cells are removed (species-selective
    excise, the atoms to ``ledger_atoms_out`` and their chemical energy to ``ledger_energy_out``, exactly as the
    contract's excise mode books them). It removes the constructed part of an arrangement and keeps the material
    that was there before (e.g. the reactant the arrangement acts on), so the test is not the trivial "remove the
    reactant";
  - ``excise`` (contract 6.4) is reported as the weaker whole-footprint variant.
* MATCHED PLACEBO modifications (D6-21): K >= 8 removals of the same number of cells of loose matter in the
  artifact's neighbourhood (nearest first; whole-cell excise, so each placebo perturbs at least as much matter and
  heat conduction as the test does), run with the same actions.
* Verdict (D6-21): FUNCTIONAL iff |factual - counterfactual| of the declared outcome total (default: firings of the
  target reaction over the horizon) exceeds the largest placebo effect by more than the registered margin; the null
  removal must show no divergence (determinism check) and every branch must keep the invariants exactly. Otherwise
  ``not_functional``; ``invalid`` when a control fails; ``unavailable`` when fewer than K placebos exist (never a
  failure of the artifact, never a pass).

Learners never see any of this. A passing verdict on a privileged controller's artifact shows the WORLD SUPPORTS a
functional artifact (feasibility reference), never that anything was invented by a learner.
"""
from __future__ import annotations

import numpy as np

from ...artifacts import probe as PR
from ...artifacts.backends import ref_backend

I64 = np.int64
K_PLACEBOS = 8
MARGIN = 2
HORIZON = 48
D621 = "D6-21 (placebo-distribution test; contract v2 6.4, L10)"


def placed_excise(params: dict, state: dict, placed: dict, bond_energy: int = 0) -> tuple[dict, dict]:
    """Counterfactual start state with exactly the agent-placed units removed. ``placed`` = {(y, x): {k: units}}.
    Accounting as the contract's excise mode: atoms to ledger_atoms_out, chemical energy (mu) to ledger_energy_out.
    Units are capped at what the cell holds. Pure (``state`` is not modified)."""
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    comp = np.asarray(params["species_comp"], I64)
    mu = np.asarray(params["species_mu"], I64)
    K = comp.shape[0]
    tot = np.zeros(K, I64)
    for (y, x), byk in placed.items():
        for k, u in byk.items():
            n = min(int(u), int(s["cell_matter"][int(y), int(x), int(k)]))
            s["cell_matter"][int(y), int(x), int(k)] -= n
            tot[int(k)] += n
    atoms = tot @ comp
    energy = int(tot @ mu)
    s["ledger_atoms_out"] = (s["ledger_atoms_out"].astype(I64) + atoms).astype(np.asarray(state["ledger_atoms_out"]).dtype)
    # a cell emptied of matter cannot keep bonds, marks or excitation (contract 3.8 tick-boundary invariants): clear
    # them, with the stored bond and excitation energy booked to the probe sink as the unbond mode does
    sink_bond, sink_ex = 0, 0
    if "cell_bond" in s:
        empty = np.asarray(s["cell_matter"]).sum(-1) == 0
        B = s["cell_bond"].astype(I64)
        Fe = empty.copy()
        Fe[:, :-1] |= empty[:, 1:]
        Fs = empty.copy()
        Fs[:-1, :] |= empty[1:, :]
        units = int(B[:, :, 0][Fe].sum() + B[:, :, 1][Fs].sum())
        B[:, :, 0][Fe] = 0
        B[:, :, 1][Fs] = 0
        s["cell_bond"] = B.astype(np.asarray(state["cell_bond"]).dtype)
        if "cell_mark" in s:
            s["cell_mark"][empty] = 0
        if "cell_excite" in s:
            exc = (np.asarray(s["cell_excite"]) == 1) & empty
            sink_ex = int(exc.sum()) * int(np.asarray(params.get("ex_energy", 0)))
            s["cell_excite"][empty] = 0
        sink_bond = units
    total = energy + int(bond_energy) * sink_bond + sink_ex
    s["ledger_energy_out"] = np.asarray(int(s["ledger_energy_out"]) + total,
                                        dtype=np.asarray(state["ledger_energy_out"]).dtype)
    sink = {"mode": "placed", "cells": len(placed), "matter_units": tot.tolist(), "atoms": atoms.tolist(),
            "matter_energy": energy, "bond_units": sink_bond, "excitation_energy": sink_ex, "total_energy": total}
    return s, sink


def loose_cells(state: dict, F: np.ndarray, exclude=()) -> list:
    """Cells holding loose matter (no bond, no mark, no agent), outside F and ``exclude``, nearest to F first
    (Chebyshev distance to F's cells; ties by linear index)."""
    F = np.asarray(F, bool)
    H, W = F.shape
    m = np.asarray(state["cell_matter"]).astype(I64)
    ok = (m.sum(-1) > 0) & ~F
    if "cell_bond" in state:
        from ...artifacts.labelling import degree
        ok &= degree(state["cell_bond"]) == 0
    if "cell_mark" in state:
        ok &= np.asarray(state["cell_mark"]) == 0
    for i in np.flatnonzero(np.asarray(state["agent_alive"])):
        ok[tuple(int(v) for v in state["agent_pos"][i])] = False
    for c in exclude:
        ok[tuple(int(v) for v in c)] = False
    ys, xs = np.nonzero(ok)
    fy, fx = np.nonzero(F)
    if ys.size == 0:
        return []
    if fy.size:
        R = np.stack([fy, fx], 1)
        dist = np.max(np.abs(np.stack([ys, xs], 1)[:, None, :] - R[None, :, :]), axis=2).min(1)
    else:
        dist = np.zeros(ys.size, I64)
    order = np.lexsort((ys * W + xs, dist))
    return [(int(ys[i]), int(xs[i])) for i in order]


def matched_loose_placebos(state: dict, F: np.ndarray, K: int = K_PLACEBOS, exclude=()) -> list:
    """Up to K distinct placebo footprints of exactly |F| loose-matter cells each, nearest groups first: the
    combinations of the nearest cells ordered by (max distance rank, lexicographic). Fewer than K -> the caller
    reports the verdict UNAVAILABLE."""
    from itertools import combinations
    F = np.asarray(F, bool)
    n = int(F.sum())
    cells = loose_cells(state, F, exclude)
    if n == 0 or len(cells) < n:
        return []
    out = []
    for combo in combinations(range(min(len(cells), n + K + 2)), n):
        M = np.zeros_like(F)
        for i in combo:
            M[cells[i]] = True
        out.append((max(combo), combo, M))
    out.sort(key=lambda c: (c[0], c[1]))
    return [c[2] for c in out[:K]]


def _totals(rep: dict, reaction: int) -> tuple:
    return PR.outcome_totals(rep, "target_reactions", reaction=reaction)


def _summary(rep: dict, reaction: int, which: str = "counterfactual") -> dict:
    f, c = _totals(rep, reaction)
    e = rep["effects"]
    return {"factual": f, "counterfactual": c, "delta": abs(f - c), "first_divergence": rep["first_divergence"],
            "probe_sink_energy": rep["probe_sink"]["total_energy"], "footprint_cells": rep["footprint_cells"],
            "delta_agent_energy": e["delta_agent_energy"], "matter_l1_outside_final": e["matter_l1_outside_final"],
            "invariants": {k: rep["invariants"].get(k) for k in ("factual", "counterfactual")}}


def verify(cfg, params, state0, actions, footprint, reaction: int, mode: str = "placed", placed: dict | None = None,
           horizon: int = HORIZON, K: int = K_PLACEBOS, margin: int = MARGIN, exclude=(),
           report_excise: bool = True) -> dict:
    """D6-21 verdict for the artifact with ``footprint`` (bool [H, W]) at checkpoint ``state0`` under open-loop
    ``actions`` (int [horizon, A]). ``mode``: "placed" (remove ``placed`` = {(y, x): {k: units}}) or "unbond".
    Outcome: firings (cell + agent) of ``reaction`` over the horizon."""
    be = ref_backend(cfg, params)
    F = np.asarray(footprint, bool)
    acts = np.asarray(actions, np.int32)
    N = int(horizon)
    null = PR.run_branches(be, state0, np.zeros_like(F), "excise", N, acts)
    null_ok = all(v is None for v in null["first_divergence"].values())
    fact = _totals(null, reaction)[0]
    if mode == "unbond":
        trep = PR.run_branches(be, state0, F, "unbond", N, acts)
        test = _summary(trep, reaction)
        test["mode"] = "unbond"
    elif mode == "placed":
        bond_e = int(cfg.m2.bond_energy) if getattr(cfg, "m2", None) is not None else 0
        cf, sink = placed_excise(params, state0, placed or {}, bond_e)
        crep = PR.run_branches(be, cf, np.zeros_like(F), "excise", N, acts)
        c = _totals(crep, reaction)[0]
        test = {"mode": "placed", "factual": fact, "counterfactual": c, "delta": abs(fact - c), "probe_sink": sink,
                "footprint_cells": int(F.sum()),
                "invariants": {"factual": null["invariants"].get("factual"),
                               "counterfactual": crep["invariants"].get("factual")}}
    else:
        raise ValueError(f"mode must be 'placed' or 'unbond', got {mode!r}")
    placebos = matched_loose_placebos(state0, F, K, exclude)
    pl = [_summary(PR.run_branches(be, state0, P, "excise", N, acts), reaction) for P in placebos]
    for P, r in zip(placebos, pl):
        r["cells"] = [list(map(int, c)) for c in np.argwhere(P)]
    out = {"definition": D621, "outcome": "target_reactions", "reaction": int(reaction), "mode": mode,
           "horizon": N, "margin": int(margin), "K_required": int(K), "K": len(pl), "actions": "open_loop",
           "null": {"ok": null_ok, "first_divergence": null["first_divergence"]}, "factual_target": fact,
           "test": test, "placebos": pl}
    if report_excise:
        out["excise_reported"] = _summary(PR.run_branches(be, state0, F, "excise", N, acts), reaction)
    inv = [test["invariants"]] + [p["invariants"] for p in pl] + [null["invariants"]]
    inv_ok = all(v is True for d in inv for k, v in d.items() if k in ("factual", "counterfactual"))
    out["invariants_ok"] = bool(inv_ok)
    if len(pl) < int(K):
        out.update(verdict="unavailable", functional=None, placebo_max=None, bound=None,
                   reason=f"only {len(pl)} matched loose-matter placebos (K = {K} required)")
        return out
    pmax = max(p["delta"] for p in pl)
    bound = pmax + int(margin)
    if not (null_ok and inv_ok):
        verdict, func = "invalid", None
    else:
        func = test["delta"] > bound
        verdict = "functional" if func else "not_functional"
    out.update(verdict=verdict, functional=func, placebo_max=pmax, bound=bound)
    return out


def compact(v: dict) -> dict:
    """A short view of a ``verify`` record."""
    keys = ("verdict", "functional", "mode", "horizon", "K", "margin", "factual_target", "placebo_max", "bound",
            "invariants_ok")
    out = {k: v.get(k) for k in keys}
    out["test_delta"] = v["test"]["delta"]
    out["null_ok"] = v["null"]["ok"]
    if "excise_reported" in v:
        out["excise_delta"] = v["excise_reported"]["delta"]
    return out
