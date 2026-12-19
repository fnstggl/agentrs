"""Compositional grid worlds (CGW): grid-transformation task families with CONTROLLED shared structure.

A family is a composition f = p2 . p1 of two parameterised primitives with family-specific parameters. Primitives are
split into two disjoint sets S1 (geometric / structural) and S2 (colour / object-level). Two learning streams draw
their families from S1-only and S2-only compositions respectively; every test family is built from ONE set, so it
shares primitives with one stream and nothing with the other (crossover design: the two experienced arms hold the same
amount of memory and differ only in its relevance).

Test family kinds (relative to the stream of its own set):
  * "param":  a composition the stream met, with NEW parameters (same mechanism; implementation-level transfer fails);
  * "comp":   a NEW pair of the stream's primitives (compositional transfer);
  For the other stream every test family is "none" (no shared primitive).

The learner only ever sees grids (example pairs and test inputs) through the same interface as Continual-ARC; this file
is the experimenter's generator and is never shown to it.
"""
from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable

Grid = list[list[int]]
DIRS = ("down", "up", "left", "right")


# ---------------------------------------------------------------------------------------------- object helpers
def objects(g: Grid, by_colour: bool = True) -> list[list[tuple[int, int]]]:
    h, w = len(g), len(g[0])
    seen, out = set(), []
    for r in range(h):
        for c in range(w):
            if g[r][c] and (r, c) not in seen:
                col, stack, comp = g[r][c], [(r, c)], []
                seen.add((r, c))
                while stack:
                    y, x = stack.pop()
                    comp.append((y, x))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and (ny, nx) not in seen and g[ny][nx] and \
                                (not by_colour or g[ny][nx] == col):
                            seen.add((ny, nx))
                            stack.append((ny, nx))
                out.append(sorted(comp))
    return out


def copy(g: Grid) -> Grid:
    return [row[:] for row in g]


# ---------------------------------------------------------------------------------------------- S1: geometric
def gravity(g: Grid, d: str) -> Grid:
    h, w = len(g), len(g[0])
    out = [[0] * w for _ in range(h)]
    if d in ("down", "up"):
        for c in range(w):
            col = [g[r][c] for r in range(h) if g[r][c]]
            rows = range(h - len(col), h) if d == "down" else range(len(col))
            for v, r in zip(col, rows):
                out[r][c] = v
    else:
        for r in range(h):
            row = [v for v in g[r] if v]
            cols = range(w - len(row), w) if d == "right" else range(len(row))
            for v, c in zip(row, cols):
                out[r][c] = v
    return out


def mirror_concat(g: Grid, axis: str) -> Grid:
    return [row[:] for row in g] + [row[:] for row in g[::-1]] if axis == "h" else [row + row[::-1] for row in g]


def upscale(g: Grid, k: int) -> Grid:
    return [[v for v in row for _ in range(k)] for row in g for _ in range(k)]


def rotate(g: Grid, k: int) -> Grid:
    for _ in range(k % 4):
        g = [list(r) for r in zip(*g[::-1])]
    return copy(g)


def crop_largest(g: Grid) -> Grid:
    objs = objects(g, by_colour=False)
    if not objs:
        return copy(g)
    big = max(objs, key=lambda o: (len(o), [-y for y, _ in o]))
    r0, r1 = min(y for y, _ in big), max(y for y, _ in big)
    c0, c1 = min(x for _, x in big), max(x for _, x in big)
    return [g[r][c0:c1 + 1] for r in range(r0, r1 + 1)]


def extend_rays(g: Grid, d: str) -> Grid:
    h, w = len(g), len(g[0])
    out = copy(g)
    singles = [o[0] for o in objects(g) if len(o) == 1]
    dy, dx = {"down": (1, 0), "up": (-1, 0), "left": (0, -1), "right": (0, 1)}[d]
    for y, x in singles:
        v = g[y][x]
        ny, nx = y + dy, x + dx
        while 0 <= ny < h and 0 <= nx < w and g[ny][nx] == 0:
            out[ny][nx] = v
            ny, nx = ny + dy, nx + dx
    return out


# ---------------------------------------------------------------------------------------------- S2: colour / object
def recolor_by_size(g: Grid, a: int, b: int) -> Grid:
    objs = objects(g)
    out = copy(g)
    if not objs:
        return out
    big = max(len(o) for o in objs)
    for o in objs:
        for y, x in o:
            out[y][x] = a if len(o) == big else b
    return out


def hollow(g: Grid, c: int) -> Grid:
    h, w = len(g), len(g[0])
    out = copy(g)
    for y in range(h):
        for x in range(w):
            v = g[y][x]
            if v and all(0 <= y + dy < h and 0 <= x + dx < w and g[y + dy][x + dx] == v
                         for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                out[y][x] = c
    return out


def fill_enclosed(g: Grid, c: int) -> Grid:
    h, w = len(g), len(g[0])
    reach = set()
    stack = [(y, x) for y in range(h) for x in range(w) if (y in (0, h - 1) or x in (0, w - 1)) and g[y][x] == 0]
    reach.update(stack)
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and g[ny][nx] == 0 and (ny, nx) not in reach:
                reach.add((ny, nx))
                stack.append((ny, nx))
    return [[c if g[y][x] == 0 and (y, x) not in reach else g[y][x] for x in range(w)] for y in range(h)]


def swap_colors(g: Grid, a: int, b: int) -> Grid:
    return [[b if v == a else a if v == b else v for v in row] for row in g]


def remove_color(g: Grid, c: int) -> Grid:
    return [[0 if v == c else v for v in row] for row in g]


def keep_largest(g: Grid) -> Grid:
    objs = objects(g)
    out = [[0] * len(g[0]) for _ in g]
    if not objs:
        return out
    big = max(len(o) for o in objs)
    for o in objs:
        if len(o) == big:
            for y, x in o:
                out[y][x] = g[y][x]
    return out


# ---------------------------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Prim:
    name: str
    fn: Callable
    params: Callable[[random.Random], dict]
    needs: str = ""             # input requirement: "hollow", "singles", "colours:<param>"


COLS = list(range(1, 10))


def _two(rng):
    a, b = rng.sample(COLS, 2)
    return {"a": a, "b": b}


S1 = {
    "gravity": Prim("gravity", lambda g, d: gravity(g, d), lambda r: {"d": r.choice(DIRS)}),
    "mirror": Prim("mirror", lambda g, axis: mirror_concat(g, axis), lambda r: {"axis": r.choice(["h", "v"])}),
    "upscale": Prim("upscale", lambda g, k: upscale(g, k), lambda r: {"k": r.choice([2, 3])}),
    "rotate": Prim("rotate", lambda g, k: rotate(g, k), lambda r: {"k": r.choice([1, 2, 3])}),
    "crop_largest": Prim("crop_largest", lambda g: crop_largest(g), lambda r: {}),
    "extend_rays": Prim("extend_rays", lambda g, d: extend_rays(g, d), lambda r: {"d": r.choice(DIRS)}, "singles"),
}
S2 = {
    "recolor_by_size": Prim("recolor_by_size", lambda g, a, b: recolor_by_size(g, a, b), _two),
    "hollow": Prim("hollow", lambda g, c: hollow(g, c), lambda r: {"c": r.choice(COLS)}, "solid"),
    "fill_enclosed": Prim("fill_enclosed", lambda g, c: fill_enclosed(g, c), lambda r: {"c": r.choice(COLS)}, "hollow"),
    "swap_colors": Prim("swap_colors", lambda g, a, b: swap_colors(g, a, b), _two, "colours:a,b"),
    "remove_color": Prim("remove_color", lambda g, c: remove_color(g, c), lambda r: {"c": r.choice(COLS)}, "colours:c"),
    "keep_largest": Prim("keep_largest", lambda g: keep_largest(g), lambda r: {}),
}
SETS = {"S1": S1, "S2": S2}


@dataclass
class Family:
    fid: str
    set: str
    steps: list                              # [(primitive name, params), ...] applied in order
    kind: str = "train"                      # train | param | comp
    meta: dict = field(default_factory=dict)

    def prims(self):
        S = SETS[self.set]
        return [S[n] for n, _ in self.steps]

    @property
    def names(self) -> tuple:
        return tuple(n for n, _ in self.steps)

    @property
    def params(self) -> list:
        return [k for _, k in self.steps]

    def apply(self, g: Grid) -> Grid:
        for p, (_, k) in zip(self.prims(), self.steps):
            g = p.fn(g, **k)
        return g

    def colours_needed(self) -> list[int]:
        out = []
        for p, (_, k) in zip(self.prims(), self.steps):
            if p.needs.startswith("colours:"):
                out += [k[n] for n in p.needs.split(":")[1].split(",")]
        return out

    def to_json(self) -> dict:
        return {"fid": self.fid, "set": self.set, "steps": self.steps, "kind": self.kind}


# ---------------------------------------------------------------------------------------------- inputs
def make_input(fam: Family, rng: random.Random) -> Grid:
    h, w = rng.randint(6, 10), rng.randint(6, 10)
    g = [[0] * w for _ in range(h)]
    needs = {p.needs for p in fam.prims()}
    must = fam.colours_needed()
    palette = [c for c in COLS if c not in {k.get("c") for k in fam.params}] or COLS
    n_rect = rng.randint(2, 4)
    placed = 0
    for i in range(40):
        if placed >= n_rect:
            break
        rh, rw = rng.randint(2, 4), rng.randint(2, 4)
        if "hollow" in needs and placed == 0:
            rh, rw = rng.randint(3, 4), rng.randint(3, 4)
        y, x = rng.randint(0, h - rh), rng.randint(0, w - rw)
        if any(g[yy][xx] for yy in range(max(0, y - 1), min(h, y + rh + 1)) for xx in range(max(0, x - 1), min(w, x + rw + 1))):
            continue
        col = must[placed] if placed < len(must) else rng.choice(palette)
        hollow_rect = ("hollow" in needs and placed == 0) or ("hollow" in needs and rng.random() < 0.3)
        for yy in range(y, y + rh):
            for xx in range(x, x + rw):
                if not hollow_rect or yy in (y, y + rh - 1) or xx in (x, x + rw - 1):
                    g[yy][xx] = col
        placed += 1
    n_single = rng.randint(2, 3) if "singles" in needs else rng.randint(0, 2)
    for _ in range(n_single * 6):
        if n_single <= 0:
            break
        y, x = rng.randrange(h), rng.randrange(w)
        if all(g[yy][xx] == 0 for yy in range(max(0, y - 1), min(h, y + 2)) for xx in range(max(0, x - 1), min(w, x + 2))):
            g[y][x] = rng.choice(palette)
            n_single -= 1
    return g


def instance(fam: Family, seed: int) -> tuple[Grid, Grid]:
    rng = random.Random(f"{fam.fid}:{seed}")
    for _ in range(60):
        x = make_input(fam, rng)
        try:
            y = fam.apply(x)
        except Exception:  # noqa: BLE001
            continue
        if y != x and 1 <= len(y) <= 30 and 1 <= len(y[0]) <= 30 and any(v for row in y for v in row):
            return x, y
    raise RuntimeError(f"no valid instance for {fam.fid}")


def well_posed(fam: Family, n: int = 12) -> bool:
    """Valid instances exist, outputs differ from inputs, and the family is not the identity on its inputs."""
    try:
        pairs = [instance(fam, s) for s in range(n)]
    except RuntimeError:
        return False
    return len({json.dumps(p[1]) for p in pairs}) >= n // 2


# ---------------------------------------------------------------------------------------------- the design
def design(seed: int = 0, n_train: int = 10, n_comp: int = 8, n_param: int = 4, depth: int = 3) -> dict[str, list[Family]]:
    """Per set: n_train training compositions of ``depth`` distinct primitives; n_comp NEW compositions of the same
    set; n_param training compositions with new parameters. Deterministic in ``seed``."""
    rng = random.Random(f"cgw-design-{seed}-d{depth}")
    out: dict[str, list[Family]] = {}
    for sname, S in SETS.items():
        combos = list(itertools.permutations(S, depth))
        rng.shuffle(combos)
        fams, used = [], set()

        def mk(names, kind, meta=None):
            return Family(f"{sname}-{kind[0]}{len(fams)}", sname, [(n, S[n].params(rng)) for n in names], kind,
                          meta or {})
        for names in combos:
            if sum(1 for f in fams if f.kind == "train") >= n_train:
                break
            f = mk(names, "train")
            if well_posed(f):
                fams.append(f)
                used.add(names)
        for names in combos:
            if sum(1 for f in fams if f.kind == "comp") >= n_comp:
                break
            if names in used:
                continue
            f = mk(names, "comp")
            if well_posed(f):
                fams.append(f)
        for t in [f for f in fams if f.kind == "train"]:
            if sum(1 for f in fams if f.kind == "param") >= n_param:
                break
            for _ in range(30):
                f = mk(t.names, "param", {"of": t.fid})
                if f.params != t.params and any(f.params) and well_posed(f):
                    fams.append(f)
                    break
        out[sname] = fams
    return out


__all__ = ["Family", "design", "instance", "SETS", "well_posed"]
