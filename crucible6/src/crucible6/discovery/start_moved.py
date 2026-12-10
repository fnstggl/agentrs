"""The START-MOVED evaluation set of Phase 3 (PHASE3_PREREG_DRAFT sections 1.6 item 2 and 3.3; D6-101 ruling 3).
EVALUATOR-SIDE.

    sm, sm_records, moves = start_moved_set(familiar_ws, familiar_records)

The same worlds as the familiar set (training-pool worlds), with every agent moved to ANOTHER start cell: params,
terrain, deposits, species and every other state field unchanged (species are not relabelled), the mechanism records
unchanged. A familiar-layout gain that is a memorised start-pose route (WS-DIAG H2) does not survive the move.

Per world and agent, the new cell is drawn uniformly (rng keyed by the set's content and `rep`) from the cells that
are
* reachable from THAT agent's original cell (4-connected through non-ROCK cells; gen.disc.common.reachable_mask),
* free as in disc_variants.agent_redraw_reachable: not ROCK, not solid, no matter deposit,
* not any agent's original cell and not another agent's new cell;
and its heading is redrawn uniformly (as agent_redraw_reachable). A world with no such cell for some agent raises
StartMoveError (never silently left in place). `moves` lists, per world, the original and new cells (evaluator-only).

`movable(cfg, p, s)` says in advance whether a world can always be moved, whatever the draws (D6-114): 8 of the 1,024
Phase 3 training-pool worlds have one agent sealed in a pocket with no other free reachable cell, so the familiar set
takes only movable worlds (phase3_driver.familiar_indices) and the familiar and start-moved sets stay the same worlds.
The test is sufficient, not exact: it also rejects 2 more pool worlds (410, 418) whose lone-component agent has 1 cell,
none of them inside the familiar windows.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .. import schema
from . import worlds as WD

TRANSFORM = ("every agent moved to another free cell reachable from its own original cell (not any original agent "
             "cell; distinct), heading redrawn; species, params, deposits and records unchanged")


class StartMoveError(ValueError):
    pass


def _rng(ws, rep: int) -> np.random.Generator:
    sid = ws.provenance.get("set_id") or ws.content_sha256()[:16]
    h = hashlib.sha256(f"crucible6/phase3/start-moved/{sid}/{int(rep)}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def free_cells(cfg, p: dict, s: dict) -> np.ndarray:
    """[H, W] bool: not ROCK, not solid, no matter (agent_redraw_reachable's free-cell rule)."""
    from ..env.public import cell_solid
    solid = np.asarray(cell_solid(np, cfg, p, s))
    empty = np.asarray(s["cell_matter"]).sum(-1) == 0
    return ~solid & empty & (np.asarray(s["cell_terrain"]) != schema.TERRAIN_ROCK)


def candidate_counts(cfg, p: dict, s: dict) -> list:
    """Per agent: free cells reachable from its own original cell that are no agent's original cell (before draws)."""
    from ..gen.disc.common import reachable_mask
    pos0 = np.asarray(s["agent_pos"])
    free = free_cells(cfg, p, s)
    orig = {tuple(int(v) for v in pos0[j]) for j in range(cfg.n_agents)}
    out = []
    for j in range(cfg.n_agents):
        ok = reachable_mask(np.asarray(s["cell_terrain"]), tuple(int(v) for v in pos0[j])) & free
        out.append(sum(1 for c in np.argwhere(ok) if tuple(int(v) for v in c) not in orig))
    return out


def movable(cfg, p: dict, s: dict) -> bool:
    """True when move_agents cannot fail on this world whatever its draws: every agent has at least n_agents candidate
    cells (the agents before it take at most n_agents - 1 of them)."""
    return min(candidate_counts(cfg, p, s)) >= cfg.n_agents


def move_agents(cfg, p: dict, s: dict, rng: np.random.Generator) -> tuple[dict, list]:
    from ..gen.disc.common import reachable_mask
    s2 = {k: np.array(v, copy=True) for k, v in s.items()}
    pos0 = np.asarray(s["agent_pos"])
    free = free_cells(cfg, p, s)
    taken = {tuple(int(v) for v in pos0[j]) for j in range(cfg.n_agents)}
    new = []
    for j in range(cfg.n_agents):
        start = tuple(int(v) for v in pos0[j])
        ok = reachable_mask(np.asarray(s["cell_terrain"]), start) & free
        cand = [tuple(int(v) for v in c) for c in np.argwhere(ok)]
        cand = [c for c in cand if c not in taken]
        if not cand:
            raise StartMoveError(f"agent {j}: no other free cell reachable from {start}")
        c = cand[int(rng.integers(len(cand)))]
        taken.add(c)
        new.append(c)
    s2["agent_pos"] = np.asarray(new, dtype=pos0.dtype)
    s2["agent_dir"] = rng.integers(0, 4, cfg.n_agents).astype(np.asarray(s["agent_dir"]).dtype)
    moves = [{"agent": j, "from": [int(v) for v in pos0[j]], "to": list(new[j])} for j in range(cfg.n_agents)]
    return s2, moves


def start_moved_set(ws, records: list, rep: int = 0):
    """(WorldSet, records, moves): the start-moved variant of `ws` (deterministic in the set's content and rep)."""
    rng = _rng(ws, rep)
    S, moves = [], []
    for i, (p, s) in enumerate(zip(ws.params, ws.states)):
        s2, mv = move_agents(ws.cfg, p, s, rng)
        S.append(s2)
        moves.append({"world": i, "alias": ws.aliases[i], "agents": mv})
    out = WD.WorldSet(ws.cfg, [dict(p) for p in ws.params], S, [f"{a}~start_moved" for a in ws.aliases],
                      None if ws.seeds is None else list(ws.seeds),
                      {"kind": "variant/start_moved", "parent_set_id": ws.provenance.get("set_id"),
                       "transform": TRANSFORM, "rep": int(rep)})
    out.provenance["set_id"] = out.content_sha256()[:16]
    return out, list(records), moves
