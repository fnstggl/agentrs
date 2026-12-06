"""Invariants of INTERFACE_CONTRACTS section 3.4 (acceptance E2), computed exactly with Python integers."""
from __future__ import annotations

import numpy as np

from ..config import WorldConfig
from ..schema import TERRAIN_ROCK

NONNEGATIVE_FIELDS = ("cell_matter", "cell_heat", "agent_energy", "agent_carry", "agent_signal", "agent_age",
                      "ledger_energy_in", "ledger_energy_out", "ledger_atoms_in", "ledger_atoms_out")


def total_energy(params: dict, state: dict) -> int:
    """E(state) = sum(heat) + sum(agent energy, alive or dead) + sum_cells matter . mu + sum_agents carry . mu."""
    mu = params["species_mu"].astype(np.int64)
    return (int(state["cell_heat"].astype(np.int64).sum()) + int(state["agent_energy"].astype(np.int64).sum()) +
            int((state["cell_matter"].astype(np.int64) @ mu).sum()) +
            int((state["agent_carry"].astype(np.int64) @ mu).sum()))


def total_atoms(params: dict, state: dict) -> np.ndarray:
    """atoms(state) = sum_cells matter . comp + sum_agents carry . comp, int64[NA]."""
    comp = params["species_comp"].astype(np.int64)
    m = state["cell_matter"].astype(np.int64).reshape(-1, comp.shape[0]).sum(axis=0)
    c = state["agent_carry"].astype(np.int64).sum(axis=0)
    return (m + c) @ comp


def invariants(cfg: WorldConfig, params: dict, state0: dict, state: dict) -> dict:
    """Energy and atom balances against state0 (using ledger differences, so state0 may itself be mid-run), plus
    non-negativity, at most one alive agent per cell, and alive agents in bounds on non-ROCK cells."""
    e0, e1 = total_energy(params, state0), total_energy(params, state)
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
    report["ok"] = all(v for k, v in report.items() if k.endswith("_ok"))
    return report
