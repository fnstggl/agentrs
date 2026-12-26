"""Grids, objects and segmentation.

A grid is a 2-D numpy int8 array with values 0..9. Grids are treated as immutable: every primitive returns a new
array. Objects are sets of cells (row, col, colour) found by a segmenter; segmentations are cached per process by
(grid bytes, shape, mode) because the enumerator segments the same grids many times.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

MAXS = 30          # maximum grid side accepted anywhere in the DSL
DT = np.int8

SEG_MODES = ("cc4", "cc8", "mc4", "mc8", "col", "px")


class EvalError(Exception):
    """Raised by a primitive when it is undefined on its arguments (the program is invalid on that input)."""


def as_grid(a) -> np.ndarray:
    g = np.asarray(a, dtype=DT)
    if g.ndim != 2 or g.shape[0] < 1 or g.shape[1] < 1:
        raise EvalError("not a grid")
    return g


def check(g: np.ndarray) -> np.ndarray:
    if g.ndim != 2 or not (1 <= g.shape[0] <= MAXS and 1 <= g.shape[1] <= MAXS):
        raise EvalError("grid size out of range")
    return g


def bg_of(g: np.ndarray) -> int:
    """Background = most common colour (ties -> smallest colour)."""
    return int(np.bincount(g.ravel().astype(np.int64), minlength=10).argmax())


def gkey(g: np.ndarray) -> bytes:
    return g.shape[0].to_bytes(1, "little") + g.shape[1].to_bytes(1, "little") + g.tobytes()


class Obj:
    """A set of cells. rows/cols/colors are int arrays of equal length (row-major order of discovery)."""

    __slots__ = ("rows", "cols", "colors", "size", "r0", "c0", "r1", "c1", "color", "idx", "_c")

    def __init__(self, rows, cols, colors, idx: int = -1):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.cols = np.asarray(cols, dtype=np.int64)
        self.colors = np.asarray(colors, dtype=DT)
        self.size = len(self.rows)
        self.r0, self.r1 = int(self.rows.min()), int(self.rows.max())
        self.c0, self.c1 = int(self.cols.min()), int(self.cols.max())
        bc = np.bincount(self.colors.astype(np.int64), minlength=10)
        self.color = int(bc.argmax())
        self.idx = idx
        self._c = {}

    @property
    def h(self) -> int:
        return self.r1 - self.r0 + 1

    @property
    def w(self) -> int:
        return self.c1 - self.c0 + 1

    def mask(self) -> np.ndarray:
        m = self._c.get("mask")
        if m is None:
            m = np.zeros((self.h, self.w), dtype=bool)
            m[self.rows - self.r0, self.cols - self.c0] = True
            self._c["mask"] = m
        return m

    def patch(self, fill: int = -1) -> np.ndarray:
        """Local colour patch (bbox-sized), cells outside the object = fill."""
        p = np.full((self.h, self.w), fill, dtype=DT)
        p[self.rows - self.r0, self.cols - self.c0] = self.colors
        return p

    def shape_key(self) -> bytes:
        k = self._c.get("shape")
        if k is None:
            m = self.mask()
            k = bytes([m.shape[0], m.shape[1]]) + np.packbits(m).tobytes()
            self._c["shape"] = k
        return k

    def ncolors(self) -> int:
        return len(set(self.colors.tolist()))

    def holes(self) -> np.ndarray:
        """Local bool mask of non-object cells inside the bbox not 4-reachable from the bbox boundary."""
        hm = self._c.get("holes")
        if hm is None:
            m = self.mask()
            h, w = m.shape
            reach = np.zeros_like(m)
            stack = [(r, c) for r in range(h) for c in (0, w - 1) if not m[r, c]]
            stack += [(r, c) for c in range(w) for r in (0, h - 1) if not m[r, c]]
            for r, c in stack:
                reach[r, c] = True
            while stack:
                r, c = stack.pop()
                for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    if 0 <= rr < h and 0 <= cc < w and not m[rr, cc] and not reach[rr, cc]:
                        reach[rr, cc] = True
                        stack.append((rr, cc))
            hm = ~m & ~reach
            self._c["holes"] = hm
        return hm

    def cells(self) -> list[tuple[int, int, int]]:
        return list(zip(self.rows.tolist(), self.cols.tolist(), self.colors.tolist()))


class Ctx:
    """A segmentation of one grid: the grid, its background, its objects and lazily computed aggregates."""

    __slots__ = ("grid", "bg", "objs", "mode", "H", "W", "memo")

    def __init__(self, grid: np.ndarray, bg: int, objs: list[Obj], mode: str):
        self.grid, self.bg, self.objs, self.mode = grid, bg, objs, mode
        self.H, self.W = grid.shape
        self.memo: dict = {}

    def get(self, key, fn):
        v = self.memo.get(key)
        if v is None:
            v = fn()
            self.memo[key] = v
        return v

    @property
    def maxsize(self) -> int:
        return self.get("maxsize", lambda: max((o.size for o in self.objs), default=0))

    @property
    def minsize(self) -> int:
        return self.get("minsize", lambda: min((o.size for o in self.objs), default=0))

    @property
    def color_counts(self) -> Counter:
        return self.get("ccount", lambda: Counter(o.color for o in self.objs))

    @property
    def shape_counts(self) -> Counter:
        return self.get("scount", lambda: Counter(o.shape_key() for o in self.objs))

    @property
    def labels(self) -> np.ndarray:
        def mk():
            lab = np.full((self.H, self.W), -1, dtype=np.int64)
            for o in self.objs:
                lab[o.rows, o.cols] = o.idx
            return lab
        return self.get("labels", mk)

    def neighbours(self, o: Obj) -> set:
        """Indices of objects 8-adjacent to o (excluding o)."""
        nb = self.get("nbrs", dict)
        s = nb.get(o.idx)
        if s is None:
            lab = self.labels
            s = set()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = o.rows + dr, o.cols + dc
                    ok = (rr >= 0) & (rr < self.H) & (cc >= 0) & (cc < self.W)
                    s.update(lab[rr[ok], cc[ok]].tolist())
            s.discard(-1)
            s.discard(o.idx)
            nb[o.idx] = s
        return s


def _components(g: np.ndarray, bg: int, conn8: bool, multicolor: bool) -> list[Obj]:
    H, W = g.shape
    flat = g.ravel().tolist()
    seen = [False] * (H * W)
    objs: list[Obj] = []
    if conn8:
        offs = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    else:
        offs = ((-1, 0), (0, -1), (0, 1), (1, 0))
    for start in range(H * W):
        if seen[start] or flat[start] == bg:
            continue
        col = flat[start]
        seen[start] = True
        stack = [start]
        cells = []
        while stack:
            p = stack.pop()
            cells.append(p)
            r, c = divmod(p, W)
            for dr, dc in offs:
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    q = rr * W + cc
                    if not seen[q]:
                        v = flat[q]
                        if v != bg and (multicolor or v == col):
                            seen[q] = True
                            stack.append(q)
        cells.sort()
        rows = [p // W for p in cells]
        cols = [p % W for p in cells]
        objs.append(Obj(rows, cols, [flat[p] for p in cells], idx=len(objs)))
    return objs


_SEG_CACHE: dict = {}
_SEG_CACHE_MAX = 20000


def clear_cache() -> None:
    _SEG_CACHE.clear()


def segment(g: np.ndarray, mode: str) -> Ctx:
    """Segment a grid into objects (non-background cells only).

    cc4/cc8   same-colour 4/8-connected components
    mc4/mc8   multicolour 4/8-connected components
    col       one object per colour
    px        one object per cell
    """
    key = (gkey(g), mode)
    ctx = _SEG_CACHE.get(key)
    if ctx is not None:
        return ctx
    bg = bg_of(g)
    if mode == "cc4":
        objs = _components(g, bg, False, False)
    elif mode == "cc8":
        objs = _components(g, bg, True, False)
    elif mode == "mc4":
        objs = _components(g, bg, False, True)
    elif mode == "mc8":
        objs = _components(g, bg, True, True)
    elif mode == "col":
        objs = []
        for c in range(10):
            if c == bg:
                continue
            rr, cc = np.nonzero(g == c)
            if len(rr):
                objs.append(Obj(rr, cc, np.full(len(rr), c), idx=len(objs)))
    elif mode == "px":
        rr, cc = np.nonzero(g != bg)
        objs = [Obj([r], [c], [g[r, c]], idx=i) for i, (r, c) in enumerate(zip(rr.tolist(), cc.tolist()))]
    else:
        raise ValueError(mode)
    ctx = Ctx(g, bg, objs, mode)
    if len(_SEG_CACHE) >= _SEG_CACHE_MAX:
        _SEG_CACHE.clear()
    _SEG_CACHE[key] = ctx
    return ctx


def to_list(g: np.ndarray) -> list[list[int]]:
    return [[int(v) for v in row] for row in g.tolist()]
