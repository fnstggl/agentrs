"""Passive chance pathways (WS-FAM; requested by the lead after WS-DX's finding on c6/dx-2 4807578cc). EVALUATOR SIDE.

Every action's energy cost and the basal upkeep are released as heat in the agent's OWN cell (contract v1.1 3.1),
so an agent that does nothing but stand next to (or on) a deposit slowly heats it. Admission check D1 ("closed
without agents") removes the agents and cannot see this. This module measures it with the agents present:

* ``wait_only``: every agent WAITs from state0 for the horizon;
* ``sitter``: one agent walks (privileged planning on the true map) to a cell holding a reactant or catalyst of a
  hidden law and then WAITs there until the horizon -- standing ON that cell ("on", when it is passable) or facing it
  from a neighbour ("next") -- while the other agents WAIT; every (slot, target cell, mode) is tried, up to
  ``max_targets`` target cells.

For each law of the world it reports whether it fired in a cell (and the record's primary manifestation), plus the
highest heat the target cell reached. These are FEASIBILITY / CHANCE-PATHWAY references, not learner results. Nothing
here changes a generator or a pool.
"""
from __future__ import annotations

import numpy as np

from ... import ref
from ...schema import A_WAIT, DIRS

MAX_TARGETS = 6


def _law_species(rec) -> list:
    out = set()
    for law in rec["laws"]:
        out |= {int(k) for k in law["reactants"]}
        if int(law.get("catalyst", -1)) >= 0:
            out.add(int(law["catalyst"]))
    return sorted(out)


def targets(world, max_targets: int = MAX_TARGETS) -> list:
    """Cells of state0 holding a reactant / catalyst species of some hidden law, nearest to the agents first."""
    s0 = world.state0
    m = np.asarray(s0["cell_matter"])
    sp = _law_species(world.record)
    cells = [(int(y), int(x)) for y, x in zip(*np.nonzero(m[:, :, sp].sum(-1) > 0))] if sp else []
    pos = [tuple(int(v) for v in s0["agent_pos"][j]) for j in range(world.cfg.n_agents)]
    cells.sort(key=lambda c: (min(abs(c[0] - p[0]) + abs(c[1] - p[1]) for p in pos), c))
    return cells[: int(max_targets)]


def _episode(world, slot=None, cell=None, mode=None, horizon=None) -> dict:
    from .controllers import Run, _go_pose, passable
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    R = int(np.asarray(p["rx_reactants"]).shape[0])
    run = Run(cfg, p, s0, rec, 0 if slot is None else slot, horizon=horizon)
    fired = np.zeros(R, bool)
    orig = run.step
    peak = 0

    def step(a):
        nonlocal peak
        d = orig(a)
        fired[:] |= np.asarray(run.last[2]["rx_cell_count"]) > 0
        if cell is not None:
            peak = max(peak, int(run.s["cell_heat"][cell]))
        return d
    run.step = step
    reached = True
    if slot is not None:
        reached = False
        if mode == "on":
            ok = passable(cfg, p, run.s, run.others())
            if ok[cell]:
                for d in range(4):
                    if _go_pose(run, (cell[0], cell[1], d)):
                        reached = True
                        break
        else:
            reached = run.go_face(cell)
    while not run.done():
        run.step(A_WAIT)
    return {"fired": fired.tolist(), "primary": run.any_trigger is not None, "reached": bool(reached),
            "peak_heat": int(peak), "ticks": run.t}


def idle_checks(world, max_targets: int = MAX_TARGETS, horizon=None) -> dict:
    """{"wait_only": {...}, "sitter": {"cases", "reached", "law_fired_any" [R], "primary_any", "peak_heat_max",
    "per_case": [...]}} for one world (see the module docstring)."""
    cfg = world.cfg
    w = _episode(world, horizon=horizon)
    cases = []
    for cell in targets(world, max_targets):
        for slot in range(cfg.n_agents):
            for mode in ("on", "next"):
                r = _episode(world, slot, cell, mode, horizon)
                r.update(slot=slot, cell=list(cell), mode=mode)
                cases.append(r)
    R = len(w["fired"])
    reached = [c for c in cases if c["reached"]]
    return {"wait_only": w,
            "sitter": {"cases": len(cases), "reached": len(reached),
                       "law_fired_any": [any(c["fired"][r] for c in reached) for r in range(R)],
                       "primary_any": any(c["primary"] for c in reached),
                       "peak_heat_max": max((c["peak_heat"] for c in reached), default=0),
                       "per_case": cases}}


class _W:
    """A world-like view (cfg, params, state0, record) for the checks below."""
    def __init__(self, cfg, params, state0, record):
        self.cfg, self.params, self.state0, self.record = cfg, params, state0, record


def passive_check(cfg, params, state0, record, max_targets: int = MAX_TARGETS) -> dict:
    """Admission predicate D4 of families D-F (lead ruling, R1 round 2): the record's PRIMARY manifestation must not
    occur under WAIT-only or under any sitter (``idle_checks``). Returns {"ok", "wait_only_primary", "sitter_primary",
    "sitter_cases", "sitter_reached", "max_targets"}."""
    r = idle_checks(_W(cfg, params, state0, record), max_targets)
    return {"ok": not (r["wait_only"]["primary"] or r["sitter"]["primary_any"]),
            "wait_only_primary": bool(r["wait_only"]["primary"]), "sitter_primary": bool(r["sitter"]["primary_any"]),
            "sitter_cases": r["sitter"]["cases"], "sitter_reached": r["sitter"]["reached"],
            "max_targets": int(max_targets)}


def heat_peaks(world, cells, inert=True, energy=None) -> dict:
    """Family A threshold-window probe (lead ruling (b), measurement only). With every law made inert (``inert``):
    ``sitter`` = the highest heat any of ``cells`` reaches while one agent sits on it or faces it and WAITs to the
    horizon (every slot, cell and mode); ``active_one`` = the highest heat one agent reaches by facing the cell and
    applying heat every tick until its (initial) energy runs out or the horizon ends (the other agent WAITs);
    ``active_two`` = both agents heating it together (family D's two-agent probe)."""
    from ... import schema
    from .controllers import Run, _go_pose, passable
    from .family_d import two_agent_direct_peak
    cfg = world.cfg
    p = {k: np.array(v, copy=True) for k, v in world.params.items()}
    if inert:
        from . import common as C
        p["rx_activation"][:] = C.INERT_ACTIVATION
    w = _W(cfg, p, world.state0, dict(world.record, detector={"kind": "cell_firing", "reaction": 0}))
    sit, one = 0, 0
    heat = schema.a_heat(cfg)
    for cell in cells:
        cell = tuple(int(v) for v in cell)
        for slot in range(cfg.n_agents):
            for mode in ("on", "next"):
                sit = max(sit, _episode(w, slot, cell, mode)["peak_heat"])
            run = Run(cfg, p, world.state0, w.record, slot, energy=energy)
            if run.go_face(cell):
                best = int(run.s["cell_heat"][cell])
                while not run.done() and int(run.s["agent_energy"][slot]) > cfg.heat_units:
                    run.step(heat)
                    best = max(best, int(run.s["cell_heat"][cell]))
                one = max(one, best)
    two = max([v for v in (two_agent_direct_peak(cfg, p, world.state0, tuple(c)) for c in cells) if v is not None],
              default=None)
    return {"sitter": int(sit), "active_one": int(one), "active_two": two}


def summarise(rows: list, n_laws: int) -> dict:
    """Per-law fractions of worlds in which the law fired under WAIT-only / some sitter, and the primary's."""
    from ...discovery.calibration import clopper_pearson
    n = len(rows)

    def frac(k):
        return {"k": int(k), "n": n, "p": k / n if n else None, "ci95": list(clopper_pearson(int(k), n)) if n else None}
    return {"n_worlds": n,
            "wait_only_primary": frac(sum(r["wait_only"]["primary"] for r in rows)),
            "wait_only_law": [frac(sum(r["wait_only"]["fired"][j] for r in rows)) for j in range(n_laws)],
            "sitter_primary": frac(sum(r["sitter"]["primary_any"] for r in rows)),
            "sitter_law": [frac(sum(r["sitter"]["law_fired_any"][j] for r in rows)) for j in range(n_laws)],
            "sitter_cases_reached": [sum(r["sitter"]["reached"] for r in rows), sum(r["sitter"]["cases"] for r in rows)],
            "sitter_peak_heat_max_median": float(np.median([r["sitter"]["peak_heat_max"] for r in rows])) if rows else None}
