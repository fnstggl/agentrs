"""Invariants of INTERFACE_CONTRACTS section 3.4 (acceptance E2) and, for v2 worlds, INTERFACE_CONTRACTS_v2 3.9
(bond and excitation energy stores, bond/excitation/mark consistency), computed exactly with Python integers."""
from __future__ import annotations

import numpy as np

from ..config import WorldConfig
from ..schema import TERRAIN_ROCK

NONNEGATIVE_FIELDS = ("cell_matter", "cell_heat", "agent_energy", "agent_carry", "agent_signal", "agent_age",
                      "ledger_energy_in", "ledger_energy_out", "ledger_atoms_in", "ledger_atoms_out")


def total_energy(params: dict, state: dict, cfg: WorldConfig | None = None) -> int:
    """E(state) = sum(heat) + sum(agent energy, alive or dead) + sum_cells matter . mu + sum_agents carry . mu;
    v2 worlds (cfg.m2 set) add bond_energy * sum(cell_bond) + ex_energy * count(cell_excite == 1)."""
    mu = params["species_mu"].astype(np.int64)
    e = (int(state["cell_heat"].astype(np.int64).sum()) + int(state["agent_energy"].astype(np.int64).sum()) +
         int((state["cell_matter"].astype(np.int64) @ mu).sum()) +
         int((state["agent_carry"].astype(np.int64) @ mu).sum()))
    m2 = getattr(cfg, "m2", None) if cfg is not None else None
    if m2 is not None:
        e += m2.bond_energy * int(state["cell_bond"].astype(np.int64).sum())
        e += int(params["ex_energy"]) * int((state["cell_excite"] == 1).sum())
    return e


def total_atoms(params: dict, state: dict) -> np.ndarray:
    """atoms(state) = sum_cells matter . comp + sum_agents carry . comp, int64[NA]."""
    comp = params["species_comp"].astype(np.int64)
    m = state["cell_matter"].astype(np.int64).reshape(-1, comp.shape[0]).sum(axis=0)
    c = state["agent_carry"].astype(np.int64).sum(axis=0)
    return (m + c) @ comp


def invariants(cfg: WorldConfig, params: dict, state0: dict, state: dict) -> dict:
    """Energy and atom balances against state0 (using ledger differences, so state0 may itself be mid-run), plus
    non-negativity, at most one alive agent per cell, and alive agents in bounds on non-ROCK cells."""
    e0, e1 = total_energy(params, state0, cfg), total_energy(params, state, cfg)
    d_in = int(state["ledger_energy_in"]) - int(state0["ledger_energy_in"])
    d_out = int(state["ledger_energy_out"]) - int(state0["ledger_energy_out"])
    a0, a1 = total_atoms(params, state0), total_atoms(params, state)
    da_in = state["ledger_atoms_in"].astype(np.int64) - state0["ledger_atoms_in"].astype(np.int64)
    da_out = state["ledger_atoms_out"].astype(np.int64) - state0["ledger_atoms_out"].astype(np.int64)
    energy_ok = e1 == e0 + d_in - d_out
    atoms_ok = bool(np.array_equal(a1, a0 + da_in - da_out))

    negatives = {f: int(np.asarray(state[f]).min()) for f in NONNEGATIVE_FIELDS
                 if np.asarray(state[f]).size and int(np.asarray(state[f]).min()) < 0}
    alive = state["agent_alive"] == 1
    pos = state["agent_pos"][alive]
    cells = [(int(y), int(x)) for y, x in pos]
    one_per_cell = len(cells) == len(set(cells))
    in_bounds = all(0 <= y < cfg.height and 0 <= x < cfg.width for y, x in cells)
    not_on_rock = in_bounds and all(state["cell_terrain"][y, x] != TERRAIN_ROCK for y, x in cells)
    rock_empty = bool((state["cell_matter"][state["cell_terrain"] == TERRAIN_ROCK] == 0).all())
    report = {
        "energy": e1, "energy_expected": e0 + d_in - d_out, "energy_ok": bool(energy_ok),
        "atoms": a1.tolist(), "atoms_expected": (a0 + da_in - da_out).tolist(), "atoms_ok": atoms_ok,
        "nonnegative_ok": not negatives, "negatives": negatives,
        "one_agent_per_cell_ok": one_per_cell,
        "agents_in_bounds_ok": in_bounds,
        "agents_not_on_rock_ok": not_on_rock,
        "rock_holds_no_matter_ok": rock_empty,
    }
    if cfg.m2 is not None:
        report.update(v2_structure(cfg, params, state))
    if getattr(cfg, "m3", None) is not None:                      # v3 3.10
        u = np.asarray(state["agent_utter"])
        report["utter_range_ok"] = bool(u.size == 0 or ((u >= 0).all() and (u <= cfg.n_symbols).all()))
        report["v3_nonnegative_ok"] = bool(all((np.asarray(state[f]) >= 0).all() for f in
                                               ("agent_recv_energy", "agent_recv_units", "agent_respawn")))
    if getattr(cfg, "m4", None) is not None:                      # v4 3.9
        report.update(v4_structure(cfg, state))
    report["ok"] = all(v for k, v in report.items() if k.endswith("_ok"))
    return report


def v4_structure(cfg, state: dict) -> dict:
    """INTERFACE_CONTRACTS_v4 3.9 tick-boundary conditions: records non-blank only on non-ROCK cells holding matter,
    every record / speech / read symbol in [0, S], readings (q + 1) in [0, Q + 1]."""
    S = cfg.n_symbols
    rec = np.asarray(state["cell_record"])
    hold = np.asarray(state["cell_matter"]).sum(axis=-1) > 0
    rock = np.asarray(state["cell_terrain"]) == TERRAIN_ROCK
    nonblank = rec.any(axis=-1)
    in_range = lambda a: bool(a.size == 0 or ((a >= 0).all() and (a <= S).all()))   # noqa: E731
    q = np.asarray(state["agent_reading"])[:, 0]
    Q = cfg.chemistry.n_species + 4
    return {"records_on_matter_ok": bool((~nonblank | (hold & ~rock)).all()),
            "records_range_ok": in_range(rec),
            "speech_range_ok": in_range(np.asarray(state["agent_speech"])),
            "read_range_ok": in_range(np.asarray(state["agent_read"])),
            "reading_q_ok": bool(((q >= 0) & (q <= Q + 1)).all())}


def v2_structure(cfg: WorldConfig, params: dict, state: dict) -> dict:
    """INTERFACE_CONTRACTS_v2 3.9 tick-boundary conditions."""
    m2 = cfg.m2
    B = state["cell_bond"].astype(np.int64)
    m = state["cell_matter"].astype(np.int64)
    hold = m.sum(axis=-1) > 0
    aff = np.minimum(m, 3) @ params["species_bond_aff"].astype(np.int64)
    rock = state["cell_terrain"] == TERRAIN_ROCK
    range_ok = bool((B >= 0).all() and (B <= m2.bond_max).all())
    border_ok = bool((B[:, -1, 0] == 0).all() and (B[-1, :, 1] == 0).all())
    thr = int(params["bond_threshold"])
    valid = True
    east, south = B[:, :-1, 0] > 0, B[:-1, :, 1] > 0
    if east.any():
        valid &= bool((hold[:, :-1] & hold[:, 1:] & (aff[:, :-1] + aff[:, 1:] >= thr))[east].all())
    if south.any():
        valid &= bool((hold[:-1, :] & hold[1:, :] & (aff[:-1, :] + aff[1:, :] >= thr))[south].all())
    e = state["cell_excite"]
    excite_ok = bool((e >= -int(params["ex_refractory"])).all() and (e <= 1).all() and
                     (e[~hold | rock] == 0).all())
    marks_ok = bool(((state["cell_mark"] == 0) | hold).all() and (state["cell_mark"] >= 0).all() and
                    (state["cell_mark"] <= m2.n_marks).all())
    return {"bond_range_ok": range_ok, "bond_border_ok": border_ok, "bonds_valid_ok": valid,
            "excite_ok": excite_ok, "marks_ok": marks_ok}
