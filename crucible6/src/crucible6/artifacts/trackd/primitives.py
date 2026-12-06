"""Track D motor primitives: generators of ELEMENTARY action ids (contract v1.1 3.1 / v2 3.3) for one agent.

Each primitive reads the true world state (privileged, Track D) to plan, then yields one action id per tick and
checks the agent's ``ok`` flag after effectful actions (a failed RELEASE/GRASP/ATTACH raises ``ScriptError``
instead of silently building something else). Nothing here edits the world state.

    w.run({0: place_cells(w, 0, [((5, 3), {E: 1}), ...]), 1: wait(10)})
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..labelling import degree
from ..spec import DIRS
from .driver import ScriptError

A_WAIT, A_MOVE, A_TURN_L, A_TURN_R = 0, 1, 2, 3
ROCK = 1


def wait(n: int):
    for _ in range(int(n)):
        yield A_WAIT


def _mass(w, cell) -> int:
    return int(np.asarray(w.state["cell_matter"][cell], np.int64) @ np.asarray(w.be.params["species_mass"], np.int64))


def passable(w, y: int, x: int, i: int) -> bool:
    if not w.spec.in_bounds(y, x) or int(w.state["cell_terrain"][y, x]) == ROCK:
        return False
    if _mass(w, (y, x)) >= int(w.be.cfg.solid_mass):
        return False
    st = w.state
    for j in range(w.spec.A):
        if j != i and int(st["agent_alive"][j]) == 1 and tuple(int(v) for v in st["agent_pos"][j]) == (y, x):
            return False
    return True


def bfs(w, i: int, goals: set, avoid=()):
    start = w.pos(i)
    if start in goals:
        return [start]
    prev = {start: None}
    q = deque([start])
    avoid = set(avoid)
    while q:
        c = q.popleft()
        for dy, dx in DIRS:
            n = (c[0] + dy, c[1] + dx)
            if n in prev or n in avoid or not passable(w, n[0], n[1], i):
                continue
            prev[n] = c
            if n in goals:
                path = [n]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            q.append(n)
    return None


def face(w, i: int, d: int):
    while int(w.state["agent_dir"][i]) != d:
        cur = int(w.state["agent_dir"][i])
        yield A_TURN_R if (d - cur) % 4 == 1 else A_TURN_L


def goto(w, i: int, target, walk_avoid=()):
    """Walk to ``target`` (re-planning when blocked)."""
    target = tuple(target)
    for _ in range(400):
        if w.pos(i) == target:
            return
        path = bfs(w, i, {target}, walk_avoid)
        if path is None:
            yield A_WAIT                                      # blocked (by another agent): wait and re-plan
            continue
        for a, b in zip(path, path[1:]):
            d = DIRS.index((b[0] - a[0], b[1] - a[1]))
            yield from face(w, i, d)
            yield A_MOVE
            if w.pos(i) != b:
                break
    raise ScriptError(f"agent {i}: cannot reach {target}")


def goto_face(w, i: int, t, avoid=(), walk_avoid=()):
    """Stand on a free cell adjacent to ``t`` (not in ``avoid``) and face ``t``."""
    t = tuple(t)
    for _ in range(400):
        goals = {}
        for d, (dy, dx) in enumerate(DIRS):
            p = (t[0] - dy, t[1] - dx)                # standing at p facing d, the front cell is t
            if p not in avoid and passable(w, p[0], p[1], i):
                goals[p] = d
        if w.pos(i) in goals:
            yield from face(w, i, goals[w.pos(i)])
            return
        path = bfs(w, i, set(goals), walk_avoid) if goals else None
        if path is None:
            yield A_WAIT
            continue
        for a, b in zip(path, path[1:]):
            d = DIRS.index((b[0] - a[0], b[1] - a[1]))
            yield from face(w, i, d)
            yield A_MOVE
            if w.pos(i) != b:
                break
    raise ScriptError(f"agent {i}: no way to face {t}")


def stand_face(w, i: int, stand, d: int, walk_avoid=()):
    """Stand exactly on ``stand`` and face direction ``d``."""
    yield from goto(w, i, stand, walk_avoid)
    yield from face(w, i, d)


def _sources(w, k: int, protected) -> list:
    """Loose cells (no bond, no mark, not protected) holding species k, nearest first (then linear index)."""
    st = w.state
    m = st["cell_matter"][:, :, k] > 0
    if "cell_bond" in st:
        m &= degree(st["cell_bond"]) == 0
    if "cell_mark" in st:
        m &= st["cell_mark"] == 0
    for c in protected:
        m[tuple(c)] = False
    ys, xs = np.nonzero(m)
    return [(int(y), int(x)) for y, x in zip(ys, xs)]


def gather(w, i: int, k: int, n: int, protected=(), prefer=(), zone=()):
    """GRASP species k until the agent carries at least ``n`` units (or the carry is full)."""
    cap = int(w.be.cfg.carry_cap)
    for _ in range(200):
        carry = w.state["agent_carry"][i]
        have, free = int(carry[k]), cap - int(carry.sum())
        if have >= n or free <= 0:
            if have < n:
                raise ScriptError(f"agent {i}: carry full ({carry.tolist()}) before holding {n} of species {k}")
            return
        src = [c for c in prefer if int(w.state["cell_matter"][tuple(c)][k]) > 0] or _sources(w, k, protected)
        if not src:
            raise ScriptError(f"agent {i}: no loose source of species {k}")
        p = w.pos(i)
        src.sort(key=lambda c: (abs(c[0] - p[0]) + abs(c[1] - p[1]), c))
        cell = src[0]
        yield from goto_face(w, i, cell, avoid=zone, walk_avoid=zone)
        while int(w.state["agent_carry"][i][k]) < n and int(w.state["cell_matter"][cell][k]) > 0 \
                and int(w.state["agent_carry"][i].sum()) < cap:
            yield w.spec.a_grasp(k)
            if not w.last_ok(i):
                break
    raise ScriptError(f"agent {i}: gather of species {k} did not converge")


def place_cells(w, i: int, cells_units, protected=(), prefer=(), zone=()):
    """Fill each target cell with the given units ({species: units}) by gathering loose matter and RELEASEing it.
    Consecutive cells needing the same single species are supplied in one trip (up to the carry capacity)."""
    cells_units = [(tuple(c), {int(k): int(u) for k, u in units.items() if int(u) > 0}) for c, units in cells_units]
    protected = set(tuple(c) for c in protected) | {c for c, _ in cells_units}
    cap = int(w.be.cfg.carry_cap)
    for idx, (cell, units) in enumerate(cells_units):
        for k, u in units.items():
            need = u - int(w.state["cell_matter"][cell][k])
            if need <= 0:
                continue
            if int(w.state["agent_carry"][i][k]) < need:
                batch = need
                if len(units) == 1:                       # batch the following single-species cells
                    for c2, u2 in cells_units[idx + 1:]:
                        if list(u2) != [k]:
                            break
                        batch += u2[k]
                other = sum(int(v) for kk, v in units.items() if kk != k)
                batch = min(batch, cap - other)
                yield from gather(w, i, k, max(need, min(batch, cap)), protected, prefer, zone)
            yield from goto_face(w, i, cell, avoid=zone, walk_avoid=zone)
            for _ in range(need):                         # count releases: matter may react away meanwhile
                yield w.spec.a_release(k)
                if not w.last_ok(i):
                    raise ScriptError(f"agent {i}: RELEASE of species {k} at {cell} failed")


def bond_cells(w, i: int, a, b, strength: int, zone=()):
    """ATTACH the edge (a, b) until its bond has ``strength`` units (standing next to a, not on b; never standing on
    or walking through ``zone``)."""
    a, b = tuple(a), tuple(b)
    yield from goto_face(w, i, a, avoid=(b,) + tuple(zone), walk_avoid=zone)
    d = int(w.state["agent_dir"][i])
    rel = [r for r in range(3) if w.spec.edge_target(a, d, r) == b]
    if not rel:
        raise ScriptError(f"agent {i}: {b} is not left/ahead/right of {a} (facing {d})")
    oy, ox, ch = bond_slot(a, b)
    while int(w.state["cell_bond"][oy, ox, ch]) < strength:
        yield w.spec.a_attach(rel[0])
        if not w.last_ok(i):
            raise ScriptError(f"agent {i}: ATTACH {a}-{b} failed (bond {int(w.state['cell_bond'][oy, ox, ch])})")


def bond_slot(a, b) -> tuple[int, int, int]:
    (ay, ax), (by, bx) = a, b
    if by == ay and bx == ax + 1:
        return ay, ax, 0
    if by == ay and bx == ax - 1:
        return by, bx, 0
    if bx == ax and by == ay + 1:
        return ay, ax, 1
    if bx == ax and by == ay - 1:
        return by, bx, 1
    raise ValueError((a, b))


def build(w, i: int, cells_units, bonds, protected=(), prefer=(), zone=()):
    """Place every cell's matter, then make every bond (a, b, strength). ``zone``: cells the agent never stands on
    or walks through (E5/v4: keeps the agent's dissipated action heat off the machine)."""
    yield from place_cells(w, i, cells_units, protected, prefer, zone)
    for a, b, s in bonds:
        yield from bond_cells(w, i, a, b, s, zone)


def chain(cells, s: int):
    return [(a, b, s) for a, b in zip(cells, cells[1:])]


def push_from(w, i: int, stand, d: int, walk_avoid=()):
    yield from stand_face(w, i, stand, d, walk_avoid)
    yield w.spec.a_push


def activate_schedule(spec, n_ticks: int, period: int, n_act: int, offset: int = 0):
    """Open-loop ACTIVATE every ``period`` ticks (n_act times from ``offset``), WAIT otherwise."""
    for k in range(int(n_ticks)):
        yield spec.a_activate if (k >= offset and (k - offset) % period == 0
                                  and (k - offset) // period < n_act) else A_WAIT
