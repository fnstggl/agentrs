"""Transmission tests (INTERFACE_CONTRACTS_v3 8.4): T1 newcomer, T2 adoption, T3 replacement chains; plus the
cross-play matrix for stability across populations. Statistics only: the training orchestration (``PL.reinit``,
generations) belongs to the learner workstream; these functions turn its logs into registered numbers.

* T1 (newcomer): learning curves of a re-initialised slot in a C0 population vs (i) a newcomer in a C5
  (no-channel) population and (ii) a fresh population at equal steps: the area under the curve over the registered
  budget, compared per learner seed (paired by seed when the designs pair them).
* T2 (adoption): the newcomer's code (I(M; Z) with its permutation null, and the overlap of its meaning->message
  mapping with the incumbents') and the incumbents' outcome when the newcomer speaks (cross-play).
* T3 (chains): over generations g = 0..G, I(M; Z) and the overlap of generation g's mapping with generation 0's and
  with generation g-1's (does the protocol persist?).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .. import stats
from .metrics import mi_test


def _t(x):
    return tuple(np.asarray(x).reshape(-1).tolist())


def code_mapping(meanings, messages) -> dict:
    """meaning -> modal message (ties broken by the smallest message), with the share of that message."""
    by = defaultdict(Counter)
    for z, m in zip(meanings, messages):
        by[_t(z)][_t(m)] += 1
    out = {}
    for z, c in by.items():
        top = max(c.values())
        m = min(k for k, v in c.items() if v == top)
        out[z] = {"message": m, "share": top / sum(c.values()), "n": sum(c.values())}
    return out


def mapping_overlap(map_a: dict, map_b: dict) -> dict:
    """Fraction of meanings present in both mappings whose modal messages are equal (weighted by map_a counts)."""
    common = [z for z in map_a if z in map_b]
    if not common:
        return {"meanings_common": 0, "overlap": None, "overlap_weighted": None}
    eq = [map_a[z]["message"] == map_b[z]["message"] for z in common]
    w = np.asarray([map_a[z]["n"] for z in common], np.float64)
    return {"meanings_common": len(common), "overlap": float(np.mean(eq)),
            "overlap_weighted": float((w * np.asarray(eq, np.float64)).sum() / w.sum())}


def protocol_persistence(generations, n_perm: int = 1000, seed: int = 0) -> list[dict]:
    """T3: generations = [(meanings, messages), ...] or [(meanings, messages, groups), ...] in order (groups = the
    world / episode of each message: cluster-level null, C6-COMM-1(b)). Per generation: I(M; Z) test, overlap with
    generation 0 and with the previous generation."""
    gens = [tuple(x) + (None,) * (3 - len(x)) for x in generations]
    maps = [code_mapping(z, m) for z, m, _ in gens]
    out = []
    for g, (z, m, grp) in enumerate(gens):
        row = {"generation": g, "mi": mi_test(m, z, n_perm, seed + g, grp)}
        if g > 0:
            row["overlap_gen0"] = mapping_overlap(maps[g], maps[0])
            row["overlap_prev"] = mapping_overlap(maps[g], maps[g - 1])
        out.append(row)
    return out


def adoption(newcomer_meanings, newcomer_messages, incumbent_meanings, incumbent_messages, n_perm: int = 1000,
             seed: int = 0, newcomer_groups=None) -> dict:
    """T2: does the newcomer speak the incumbents' code? Its I(M; Z) (null-tested; cluster-level with
    ``newcomer_groups``) and its mapping overlap with the incumbents' mapping."""
    return {"newcomer_mi": mi_test(newcomer_messages, newcomer_meanings, n_perm, seed, newcomer_groups),
            "overlap_with_incumbents": mapping_overlap(code_mapping(newcomer_meanings, newcomer_messages),
                                                       code_mapping(incumbent_meanings, incumbent_messages))}


def curve_auc(x, y, x_max: float | None = None) -> float:
    """Normalised area under a learning curve (mean height over [x0, x_max]; trapezoid; last value held)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    o = np.argsort(x)
    x, y = x[o], y[o]
    if x_max is None:
        x_max = float(x[-1])
    if x[-1] < x_max:
        x, y = np.append(x, x_max), np.append(y, y[-1])
    keep = x <= x_max
    if not keep.all():
        y_cut = float(np.interp(x_max, x, y))
        x, y = np.append(x[keep], x_max), np.append(y[keep], y_cut)
    if len(x) < 2 or x[-1] == x[0]:
        return float(y[0])
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0) / (x[-1] - x[0]))


def newcomer_gain(curves_c0, curves_ref, budget: float, paired: bool = True, n_boot: int = 10_000,
                  seed: int = 0) -> dict:
    """T1: AUC over the budget of newcomer curves in C0 populations minus the reference arm (a C5-population
    newcomer, or a fresh population). curves_*: lists of (x, y) per learner seed (same seed order when paired)."""
    a = np.asarray([curve_auc(x, y, budget) for x, y in curves_c0])
    b = np.asarray([curve_auc(x, y, budget) for x, y in curves_ref])
    if paired:
        if len(a) != len(b):
            raise ValueError("paired comparison needs one reference curve per C0 curve")
        r = stats.paired_bootstrap(a - b, n_boot, seed)
    else:
        r = stats.unpaired_bootstrap(a, b, n_boot, seed)
    return {"auc_c0": a.tolist(), "auc_ref": b.tolist(), "test": r, "paired": paired, "budget": budget}


def cross_play(Y, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Cross-play matrix Y[a, b] (speakers of population a x listeners of population b): self-play (diagonal) minus
    cross-play (off-diagonal) means, with a bootstrap over populations (rows resampled with their columns)."""
    Y = np.asarray(Y, np.float64)
    P = Y.shape[0]
    if Y.shape != (P, P) or P < 2:
        raise ValueError("cross-play needs a square matrix over >= 2 populations")
    off = ~np.eye(P, dtype=bool)
    obs = float(np.diag(Y).mean() - Y[off].mean())
    g = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        idx = g.integers(0, P, P)
        S = Y[np.ix_(idx, idx)]
        same = idx[:, None] == idx[None, :]
        if (~same).any():
            vals.append(S[same].mean() - S[~same].mean())
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (None, None))
    return {"self_play": float(np.diag(Y).mean()), "cross_play": float(Y[off].mean()), "gap": obs,
            "gap_ci95": [float(lo), float(hi)] if vals else None, "populations": P}


__all__ = ["code_mapping", "mapping_overlap", "protocol_persistence", "adoption", "curve_auc", "newcomer_gain",
           "cross_play"]
