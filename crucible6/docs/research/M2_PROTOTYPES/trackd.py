"""Track D (scripted, privileged diagnostics) controllers for the M2 prototypes: build arrangements using ONLY the
elementary actions of contract v2 (MOVE, TURN, RELEASE, ATTACH, ACTIVATE, PUSH, ...). Scripts read the true state
(Track D is allowed to); they are never evidence of learning. Throwaway prototype code."""
from __future__ import annotations

import copy
from collections import deque

import numpy as np

import m2world as mw
from m2world import DIRS, REL_OFF


class World:
    def __init__(self, cfg, P, st, track=True):
        self.cfg, self.P, self.st = cfg, P, st
        self.s0 = copy.deepcopy(st)
        self.tracker = mw.Tracker(cfg) if track else None
        self.log = []                  # per tick: actions, ok
        self.inv_fail = []
        self.n_actions_taken = 0

    def fork(self):
        w = copy.copy(self)
        w.st = copy.deepcopy(self.st)
        w.tracker = copy.deepcopy(self.tracker)
        w.log = []
        w.inv_fail = []
        return w

    def tick(self, actions):
        s1, ev = mw.step(self.cfg, self.P, self.st, actions)
        inv = mw.check_invariants(self.cfg, self.P, self.s0, s1)
        if not all(inv.values()):
            self.inv_fail.append((int(s1["tick"]), inv))
        self.st = s1
        if self.tracker is not None:
            self.tracker.step(s1, ev, self.P)
        self.log.append((list(map(int, actions)), ev["ok"].tolist()))
        self.n_actions_taken += sum(1 for a in actions if a != 0)
        return ev

    def run(self, scripts, max_ticks=20000, on_tick=None):
        """scripts: {agent: generator yielding actions}; finished scripts WAIT. Stops when all scripts finish."""
        gens = dict(scripts)
        for _ in range(max_ticks):
            if not gens:
                return
            acts = [0] * self.cfg.A
            done = []
            for i, g in gens.items():
                try:
                    acts[i] = next(g)
                except StopIteration:
                    done.append(i)
            for i in done:
                del gens[i]
            if not gens and all(a == 0 for a in acts):
                return
            ev = self.tick(acts)
            if on_tick:
                on_tick(self, ev)
        raise RuntimeError("scripts did not finish")


# ------------------------------------------------------------------------------------------------- primitives
def passable(w, y, x, i):
    cfg, st = w.cfg, w.st
    if not (0 <= y < cfg.H and 0 <= x < cfg.W) or st["cell_terrain"][y, x] == mw.ROCK:
        return False
    if int(st["cell_matter"][y, x] @ w.P["species_mass"]) >= cfg.solid_mass:
        return False
    for j in range(cfg.A):
        if j != i and st["agent_alive"][j] and tuple(st["agent_pos"][j]) == (y, x):
            return False
    return True


def bfs(w, i, goals):
    start = tuple(int(v) for v in w.st["agent_pos"][i])
    if start in goals:
        return [start]
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        for dy, dx in DIRS:
            n = (c[0] + dy, c[1] + dx)
            if n in prev or not passable(w, n[0], n[1], i):
                continue
            prev[n] = c
            if n in goals:
                path = [n]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            q.append(n)
    return None


def face(w, i, d):
    while int(w.st["agent_dir"][i]) != d:
        cur = int(w.st["agent_dir"][i])
        yield 3 if (d - cur) % 4 == 1 else 2       # TURN_R if one step clockwise, else TURN_L


def goto_face(w, i, t, avoid=()):
    """Stand on a free cell adjacent to t (not in avoid), facing t."""
    for _ in range(200):
        goals = {}
        for d, (dy, dx) in enumerate(DIRS):
            p = (t[0] - dy, t[1] - dx)                # standing at p, facing d, the front cell is t
            if p not in avoid and passable(w, p[0], p[1], i):
                goals[p] = d
        path = bfs(w, i, set(goals))
        if path is None:
            raise RuntimeError(f"agent {i}: no path to face {t}")
        for a, b in zip(path, path[1:]):
            d = DIRS.index((b[0] - a[0], b[1] - a[1]))
            yield from face(w, i, d)
            yield 1                                   # MOVE
            if tuple(int(v) for v in w.st["agent_pos"][i]) != b:
                break                                 # blocked: re-plan
        else:
            p = tuple(int(v) for v in w.st["agent_pos"][i])
            if p in goals:
                yield from face(w, i, goals[p])
                return
    raise RuntimeError("goto_face: too many re-plans")


def place(w, i, cell, units):
    yield from goto_face(w, i, cell)
    for k, n in units.items():
        for _ in range(n):
            yield w.cfg.a_release(k)
            assert w.log[-1][1][i] == 1, f"RELEASE failed at {cell}"


def bond(w, i, a, b, strength):
    yield from goto_face(w, i, a, avoid=(b,))
    d = int(w.st["agent_dir"][i])
    rel = [r for r in range(3) if (a[0] + DIRS[(d + REL_OFF[r]) % 4][0], a[1] + DIRS[(d + REL_OFF[r]) % 4][1]) == b]
    assert rel, (a, b, d)
    oy, ox, ch = mw.bond_slot(a, b)
    while int(w.st["cell_bond"][oy, ox, ch]) < strength:
        yield w.cfg.a_attach(rel[0])
        assert w.log[-1][1][i] == 1, f"ATTACH failed {a}-{b}"


def build(w, i, cells, bonds):
    """cells: [(cell, {species: units})]; bonds: [(a, b, strength)] (all cells placed first)."""
    for c, u in cells:
        yield from place(w, i, c, u)
    for a, b, s in bonds:
        yield from bond(w, i, a, b, s)


def wait(n):
    for _ in range(n):
        yield 0
