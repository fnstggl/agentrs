"""Controlled continual streams (cycle 5). Generator knowledge stays here: a learner only ever receives Task objects.

A world is one mixed stream of tasks without boundary labels. Three latent families run interleaved with one-off
distractors. The latent object of a family is an ordered two-step operation f = b(a(.)) over the base DSL.

  rebind    f itself; some constants are re-drawn per task, the others are fixed for the whole family
  compose   f inside a larger program: g(f(x)) or f(g(x)) with a DIFFERENT step g every time (unseen compositions)
  change    f, then for a while the reversed order a(b(.)), then f again (rule change and recovery)
  negative  every task is an independent program of the same length (nothing recurs)

Phases: `learn` positions show the family mostly on its own; `test` positions require the family's transfer form
(new constants or new compositions). Exact repeats of an earlier program are marked and excluded from the primary score.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ws.data import Task
from ..ws.grid import gkey
from ..ws.program import Registry, names, run_safe, to_str

REG = Registry()
GEOM = ("rot90", "rot180", "rot270", "flip_lr", "flip_ud", "transpose")
SEL = ("p_largest", "p_smallest", "p_top", "p_bottom", "p_left", "p_right", "p_border", "p_color_unique", "p_rect")
# steps: (name, slots); "C": colour present in the input, "N": any new colour, "D": orthogonal direction
STEPS = [(g, ()) for g in GEOM] + [
    ("gravity", ("D",)), ("map_fg", ("N",)), ("keep_color", ("C",)), ("remove_color", ("C",)), ("recolor", ("C", "N")),
    ("crop_content", ()), ("sym_lr", ()), ("sym_ud", ()), ("del", ("P",)), ("keep", ("P",)), ("move", ("P", "D")),
    ("paint", ("P", "N")), ("outline", ("P", "N")), ("ray", ("P", "D"))]
KINDS = ("rebind", "compose", "change", "negative")
DIRS = ("d_up", "d_down", "d_left", "d_right")


@dataclass
class WTask:
    task: Task
    test_out: list
    program: str                       # analysis only
    family: int                        # -1: distractor (analysis only)
    phase: str                         # learn | test
    repeat: bool = False               # exact program already occurred in this world
    regime: int = 0


@dataclass
class World:
    wid: str
    kind: str
    tasks: list
    info: dict = field(default_factory=dict)


def step(kind: str, args: tuple, inner):
    if kind == "del":
        return ("apply", inner, ("s_cc8",), (args[0],), ("a_delete",))
    if kind == "keep":
        return ("keep", inner, ("s_cc8",), (args[0],))
    if kind == "move":
        return ("apply", inner, ("s_cc8",), (args[0],), ("a_move_border", (args[1],)))
    if kind == "paint":
        return ("apply", inner, ("s_cc8",), (args[0],), ("a_recolor", (args[1],)))
    if kind == "outline":
        return ("apply", inner, ("s_cc8",), (args[0],), ("a_outline", (args[1],)))
    if kind == "ray":
        return ("apply", inner, ("s_cc8",), (args[0],), ("a_ray", (args[1],)))
    return (kind, inner) + tuple((a,) for a in args)


def draw(rng, slots, palette, fixed: dict | None = None):
    out = []
    for i, s in enumerate(slots):
        if fixed and i in fixed:
            out.append(fixed[i])
        elif s == "D":
            out.append(DIRS[int(rng.integers(4))])
        elif s == "P":
            out.append(SEL[int(rng.integers(len(SEL)))])
        elif s == "C":
            out.append(f"c{palette[int(rng.integers(len(palette)))]}")
        else:
            out.append(f"c{int(rng.integers(1, 10))}")
    return tuple(out)


def realise(e, grids, uid):
    """Task from a program and 12 input grids, or None if degenerate."""
    ys = [run_safe(e, x, REG) for x in grids]
    if any(y is None or y.size < 4 or len(np.unique(y)) < 2 for y in ys):
        return None
    if sum(y.shape == x.shape and bool((y == x).all()) for x, y in zip(grids, ys)) > 1:
        return None
    if len({gkey(y) for y in ys[:3]}) < 3 or len({gkey(y) for y in ys[9:]}) < 2:
        return None
    cols = set().union(*(set(np.unique(g).tolist()) for g in grids[:3] + ys[:3]))
    if any(n[0] == "c" and n[1:].isdigit() and int(n[1:]) not in cols for n in names(e)):
        return None
    # every step matters: removing any one grid step changes some demonstration output
    def drop(e):
        for i, c in enumerate(e[1:], 1):
            if c == ("x",) or len(c) > 1:
                yield c
                for d in drop(c):
                    yield e[:i] + (d,) + e[i + 1:]
                break
    for d in drop(e):
        if d == ("x",) or REG.prims.get(d[0]) is not None and REG.prims[d[0]].ret == "G":
            zs = [run_safe(d, x, REG) for x in grids[:3]]
            if all(z is not None and z.shape == y.shape and bool((z == y).all()) for z, y in zip(zs, ys)):
                return None
    t = Task(uid, grids[:3], ys[:3], grids[9:12], [list(zip(grids[3:6], ys[3:6])), list(zip(grids[6:9], ys[6:9]))])
    return t, ys[9:12]


def input_pool(store, max_side: int = 13) -> list:
    """12 input grids per EXPERIENCE task (inputs only), small grids for speed."""
    out = []
    for tid in store.split["EXPERIENCE"]:
        t = store.task(tid, with_alt=True)
        g = list(t.demo_in) + [x for s in t.alt_demos for x, _ in s] + list(t.test_in)
        g = [x for x in g if max(x.shape) <= max_side and len(np.unique(x)) >= 2]
        if len(g) >= 12:
            out.append(g[:12])
    return out


def make_world(kind: str, idx: int, seed: int, pool: list, n_learn: int = 24, n_test: int = 16, n_fam: int = 3,
               p_distract: float = 0.3, forbid=frozenset()) -> World:
    """Deterministic given (kind, idx, seed). `forbid`: unordered operator pairs that may not be a latent family."""
    rng = np.random.default_rng([seed, idx, {"rebind": 0, "compose": 1, "change": 2, "negative": 3}[kind]])

    def new_family():
        while True:
            a, b = (STEPS[int(i)] for i in rng.choice(len(STEPS), 2, replace=False))
            if a[0] in GEOM and b[0] in GEOM or frozenset((a[0], b[0])) in forbid:
                continue
            nslots = len(a[1]) + len(b[1])
            if nslots == 0 and kind == "rebind":
                continue
            sl = [i for i in range(nslots)]
            vary = {i for i in sl if rng.random() < 0.6} or ({int(rng.integers(nslots))} if nslots else set())
            return {"a": a, "b": b, "vary": vary, "fixed": None}

    def program(f, reverse=False, palette=(1, 2, 3)):
        a, b = f["a"], f["b"]
        if f["fixed"] is None:
            v = draw(rng, a[1] + b[1], palette)
            f["fixed"] = {i: x for i, x in enumerate(v) if i not in f["vary"]}
        args = draw(rng, a[1] + b[1], palette, f["fixed"])
        aa, bb = args[:len(a[1])], args[len(a[1]):]
        inner = ("x",)
        g = None
        if f.get("g") is not None:
            g, where = f["g"]
            ga = draw(rng, g[1], palette)
            if where == "in":
                inner = step(g[0], ga, inner)
        s1, s2 = ((b, bb), (a, aa)) if reverse else ((a, aa), (b, bb))
        e = step(s2[0][0], s2[1], step(s1[0][0], s1[1], inner))
        if g is not None and f["g"][1] == "out":
            e = step(g[0], ga, e)
        return e
    fams = [new_family() for _ in range(n_fam)]
    n = n_learn + n_test
    tasks, seen, used = [], set(), {i: [] for i in range(n_fam)}
    for i in range(n):
        phase = "learn" if i < n_learn else "test"
        fi = -1 if (kind == "negative" or rng.random() < p_distract) else int(rng.integers(n_fam))
        for _try in range(400):
            grids = pool[int(rng.integers(len(pool)))]
            pal = sorted(set().union(*(set(np.unique(g).tolist()) for g in grids[:3])) - {0}) or [1]
            regime = 0
            if fi < 0:
                f = new_family()
                f["vary"] = set()
                if kind == "compose" and phase == "test":
                    f["g"] = (STEPS[int(rng.integers(len(STEPS)))], "in" if rng.random() < 0.5 else "out")
                e = program(f, palette=pal)
            else:
                f = fams[fi]
                f["g"] = None
                if kind == "compose" and (phase == "test" or rng.random() < 0.25):
                    names_ab = {f["a"][0], f["b"][0]}
                    opts = [s for s in STEPS if s[0] not in names_ab and s[0] not in used[fi]]
                    if not opts:
                        continue
                    f["g"] = (opts[int(rng.integers(len(opts)))], "in" if rng.random() < 0.5 else "out")
                regime = int(kind == "change" and n_learn // 3 <= i < 2 * n_learn // 3)
                e = program(f, reverse=bool(regime), palette=pal)
            r = realise(e, grids, f"w{'rcxn'[KINDS.index(kind)]}{seed}-{idx}-{i}")
            if r is None:
                continue
            if fi >= 0 and f["g"] is not None:
                used[fi].append(f["g"][0][0])
            txt = to_str(e)
            tasks.append(WTask(r[0], r[1], txt, fi, phase, txt in seen, regime))
            seen.add(txt)
            break
        else:
            return make_world(kind, idx + 10000, seed, pool, n_learn, n_test, n_fam, p_distract, forbid)
    return World(f"{kind}-{seed}-{idx}", kind, tasks,
                 {"families": [(f["a"][0], f["b"][0]) for f in fams], "n_learn": n_learn})
