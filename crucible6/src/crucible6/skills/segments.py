"""EVALUATOR-SIDE segments (docs/SKILLS.md sections 1 and 3): explicit skill segments from the labels a policy
reports, implicit motif occurrences mined from executed actions, and matched placebo windows.

A segment set is a dict of equal-length int arrays: b (slot), a (agent), t0, t1 (inclusive ticks), and for explicit
segments `switch_end` (the segment ended because the agent began another execution while alive, not because its
episode ended).
"""
from __future__ import annotations

import numpy as np

from .effects import last_valid_tick


def _empty():
    z = np.zeros(0, np.int64)
    return {"b": z, "a": z, "t0": z, "t1": z, "switch_end": np.zeros(0, bool)}


def explicit_segments(skills: np.ndarray, started: np.ndarray | None, valid: np.ndarray, level: int) -> dict:
    """label -> segment set. skills / started [T, B, A, L]; a segment is a maximal run of valid ticks with one label at
    `level`, split where the policy reports a new execution (started) of the same label."""
    lab = skills[..., level]
    T = lab.shape[0]
    st = started[..., level] if started is not None else np.zeros(lab.shape, bool)
    v = valid.astype(bool)
    prev_lab = np.concatenate([np.full((1,) + lab.shape[1:], -10**9), lab[:-1]], axis=0)
    prev_v = np.concatenate([np.zeros((1,) + v.shape[1:], bool), v[:-1]], axis=0)
    begin = v & (~prev_v | (lab != prev_lab) | st)
    nxt_begin = np.concatenate([begin[1:], np.zeros((1,) + v.shape[1:], bool)], axis=0)
    nxt_v = np.concatenate([v[1:], np.zeros((1,) + v.shape[1:], bool)], axis=0)
    end = v & (~nxt_v | nxt_begin)
    tb, bb, ab = np.nonzero(begin)
    te, be, ae = np.nonzero(end)
    # pair begins and ends per (b, a) in time order
    ob = np.lexsort((tb, ab, bb))
    oe = np.lexsort((te, ae, be))
    tb, bb, ab = tb[ob], bb[ob], ab[ob]
    te, be, ae = te[oe], be[oe], ae[oe]
    assert np.array_equal(bb, be) and np.array_equal(ab, ae)
    labels = lab[tb, bb, ab]
    sw = (te + 1 < T) & np.where(te + 1 < T, v[np.minimum(te + 1, T - 1), be, ae], False)
    out = {}
    for k in np.unique(labels):
        m = labels == k
        out[int(k)] = {"b": bb[m].astype(np.int64), "a": ab[m].astype(np.int64), "t0": tb[m].astype(np.int64),
                       "t1": te[m].astype(np.int64), "switch_end": sw[m]}
    return out


def occupancy(segs: dict, shape) -> np.ndarray:
    """[T, B, A] bool: ticks covered by the segments."""
    d = np.zeros((shape[0] + 1,) + tuple(shape[1:]), np.int32)
    if segs["b"].size:
        np.add.at(d, (segs["t0"], segs["b"], segs["a"]), 1)
        np.add.at(d, (segs["t1"] + 1, segs["b"], segs["a"]), -1)
    return np.cumsum(d, axis=0)[:-1] > 0


# ------------------------------------------------------------------------------------------------ implicit motifs
def _codes(executed: np.ndarray, valid: np.ndarray, n: int, base: int) -> np.ndarray:
    """[T - n + 1, B, A] int64 code of the n-gram starting at each tick (-1 where any tick is invalid)."""
    T = executed.shape[0]
    if T < n:
        return np.zeros((0,) + executed.shape[1:], np.int64)
    c = np.zeros((T - n + 1,) + executed.shape[1:], np.int64)
    ok = np.ones_like(c, bool)
    for i in range(n):
        c = c * base + executed[i:T - n + 1 + i].astype(np.int64)
        ok &= valid[i:T - n + 1 + i].astype(bool)
    return np.where(ok, c, -1)


def decode(code: int, n: int, base: int) -> tuple:
    out = []
    for _ in range(n):
        out.append(int(code % base))
        code //= base
    return tuple(out[::-1])


def mine_motifs(executed: np.ndarray, valid: np.ndarray, lengths=(2, 3, 4, 5, 6), base: int = 64,
                min_count: int = 20, top: int = 200) -> list:
    """Frequent contiguous action n-grams: [(motif tuple, count)] (counts of overlapping windows), most frequent
    first, at most `top` per length, n-grams made of one repeated action included."""
    out = []
    for n in lengths:
        c = _codes(executed, valid, n, base).ravel()
        c = c[c >= 0]
        if c.size == 0:
            continue
        u, cnt = np.unique(c, return_counts=True)
        keep = np.argsort(-cnt)[:top]
        out += [(decode(int(u[i]), n, base), int(cnt[i])) for i in keep if cnt[i] >= min_count]
    return sorted(out, key=lambda x: -x[1])


def motif_occurrences(executed: np.ndarray, valid: np.ndarray, motif) -> dict:
    """Non-overlapping occurrences (greedy, left to right) of `motif` in each agent's executed valid actions."""
    n = len(motif)
    base = 64
    code = 0
    for x in motif:
        code = code * base + int(x)
    c = _codes(executed, valid, n, base)
    hit = c == code
    if not hit.any():
        return _empty()
    bs, as_, ts = [], [], []
    for b, a in zip(*np.nonzero(hit.any(0))):
        ticks = np.nonzero(hit[:, b, a])[0]
        nxt = -1
        for t in ticks:
            if t > nxt:
                bs.append(b)
                as_.append(a)
                ts.append(t)
                nxt = t + n - 1
    t0 = np.asarray(ts, np.int64)
    return {"b": np.asarray(bs, np.int64), "a": np.asarray(as_, np.int64), "t0": t0, "t1": t0 + n - 1,
            "switch_end": np.ones(len(ts), bool)}


# ------------------------------------------------------------------------------------------------ placebo windows
def placebo_windows(segs: dict, valid: np.ndarray, exclude: np.ndarray, rng: np.random.Generator,
                    tries: int = 32) -> dict:
    """One window per segment, of the segment's extent, in the same agent-episode, at a uniformly random start whose
    window contains no excluded tick (the skill's own ticks). Segments without a feasible start among `tries` draws
    get none (the count is reported by the caller)."""
    n = segs["b"].size
    if n == 0:
        return dict(_empty(), source=np.zeros(0, np.int64))
    last = last_valid_tick(valid)
    b, a = segs["b"], segs["a"]
    ext = (segs["t1"] - segs["t0"] + 1).astype(np.int64)
    hi = last[b, a].astype(np.int64) - ext + 1
    cs = np.concatenate([np.zeros((1,) + exclude.shape[1:], np.int64), np.cumsum(exclude, axis=0, dtype=np.int64)])
    u = rng.random((n, tries))
    starts = np.floor(u * np.maximum(hi + 1, 1)[:, None]).astype(np.int64)
    end = np.minimum(starts + ext[:, None], cs.shape[0] - 1)
    okk = ((cs[end, b[:, None], a[:, None]] - cs[starts, b[:, None], a[:, None]]) == 0) & (hi >= 0)[:, None]
    has = okk.any(1)
    first = np.argmax(okk, axis=1)
    s0 = starts[np.arange(n), first][has]
    return {"b": b[has], "a": a[has], "t0": s0, "t1": s0 + ext[has] - 1, "switch_end": np.ones(int(has.sum()), bool),
            "source": np.nonzero(has)[0].astype(np.int64)}


def placebo_schedule(segs: dict, valid: np.ndarray, exclude: np.ndarray, A: int, rng: np.random.Generator,
                     single_step: bool = False) -> dict:
    """Matched placebo suppression schedule for criterion (iv): per actor n = b * A + a, one window per segment of the
    skill in the unintervened rollout, of the same extent (1 for an implicit motif's completion), placed at random
    outside the skill's ticks. -> {actor: [(start, extent)]}."""
    if single_step:
        segs = dict(segs, t0=segs["t1"].copy())
    pw = placebo_windows(segs, valid, exclude, rng)
    out = {}
    for b, a, t0, t1 in zip(pw["b"], pw["a"], pw["t0"], pw["t1"]):
        out.setdefault(int(b) * A + int(a), []).append((int(t0), int(t1 - t0 + 1)))
    return out


def subset(segs: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in segs.items()}
