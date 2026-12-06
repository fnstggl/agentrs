"""Artifact support and canonical component labelling (INTERFACE_CONTRACTS_v2 6.1, 6.2), numpy.

* support ``S = {c : deg(c) > 0 or cell_mark(c) > 0 or cell_record(c) non-blank}`` (v4 3.8; a marked or inscribed
  unbonded cell is a singleton artifact: a record; loose matter is not an artifact);
* canonical label ``lambda(c)`` = the minimum linear index ``y * W + x`` of c's component in the bond graph over S.

Algorithm (contract 6.2, identical to the architect's prototype ``ccl.label_np``): ``L_0(c) = idx(c)`` on S, BIG
elsewhere; each iteration ``L <- min(L, L of bonded neighbours)`` then pointer jumping ``L <- L[L]``; stop at a
fixed point or after ``cap = H * W`` iterations (which guarantees convergence). Any exact algorithm gives the same
labels; ``components_bfs`` is an independent breadth-first implementation used by the tests.
"""
from __future__ import annotations

from collections import deque

import numpy as np

I64 = np.int64


def degree(bond: np.ndarray) -> np.ndarray:
    """deg(c) = sum of the strengths of c's (up to 4) bonds; ``bond`` is ``cell_bond`` [H, W, 2] (east, south)."""
    B = np.asarray(bond).astype(I64)
    d = B[:, :, 0] + B[:, :, 1]
    d[:, 1:] += B[:, :-1, 0]
    d[1:, :] += B[:-1, :, 1]
    return d


def support(state) -> np.ndarray:
    """bool [H, W]: cells that belong to some artifact (contract 6.1). States without v2 fields have none."""
    if "cell_bond" not in state:
        H, W = np.asarray(state["cell_heat"]).shape
        return np.zeros((H, W), bool)
    s = degree(state["cell_bond"]) > 0
    if "cell_mark" in state:
        s |= np.asarray(state["cell_mark"]) > 0
    if "cell_record" in state:                        # contract v4 3.8: a non-blank record is an artifact
        s |= (np.asarray(state["cell_record"]) != 0).any(axis=-1)
    return s


def _nb_min(L: np.ndarray, be: np.ndarray, bs: np.ndarray, big) -> np.ndarray:
    m = np.full_like(L, big)
    m[:, :-1] = np.where(be[:, :-1], np.minimum(m[:, :-1], L[:, 1:]), m[:, :-1])   # east neighbour
    m[:, 1:] = np.where(be[:, :-1], np.minimum(m[:, 1:], L[:, :-1]), m[:, 1:])     # west neighbour
    m[:-1, :] = np.where(bs[:-1, :], np.minimum(m[:-1, :], L[1:, :]), m[:-1, :])   # south neighbour
    m[1:, :] = np.where(bs[:-1, :], np.minimum(m[1:, :], L[:-1, :]), m[1:, :])     # north neighbour
    return m


def label(bond: np.ndarray, sup: np.ndarray, cap: int | None = None) -> tuple[np.ndarray, int, bool]:
    """Canonical labels (int64 [H, W], -1 off the support), iterations used, converged flag (contract 6.2)."""
    sup = np.asarray(sup, bool)
    H, W = sup.shape
    B = np.asarray(bond)
    be = (B[:, :, 0] > 0) & sup
    bs = (B[:, :, 1] > 0) & sup
    be[:, :-1] &= sup[:, 1:]
    bs[:-1, :] &= sup[1:, :]
    big = I64(H * W)
    cap = H * W if cap is None else int(cap)
    idx = np.arange(H * W, dtype=I64).reshape(H, W)
    L = np.where(sup, idx, big)
    it = 0
    converged = not sup.any()
    while it < cap and not converged:
        L1 = np.where(sup, np.minimum(L, _nb_min(L, be, bs, big)), big)
        flat = L1.reshape(-1)
        L2 = np.where(sup, flat[np.clip(L1, 0, H * W - 1)].reshape(H, W), big)
        it += 1
        converged = bool(np.array_equal(L2, L))
        L = L2
    return np.where(sup, L, -1), it, converged


def labels_of(state, cap: int | None = None) -> np.ndarray:
    """Canonical labels of a state's artifact components (-1 off the support). Raises if not converged."""
    sup = support(state)
    if not sup.any():
        return np.full(sup.shape, -1, I64)
    L, it, ok = label(state["cell_bond"], sup, cap)
    if not ok:                                            # impossible with cap = H * W (contract 6.2)
        raise RuntimeError(f"labelling did not converge in {it} iterations")
    return L


def components_bfs(bond: np.ndarray, sup: np.ndarray) -> np.ndarray:
    """Independent reference: breadth-first components over the support, labelled by minimum linear index."""
    sup = np.asarray(sup, bool)
    B = np.asarray(bond)
    H, W = sup.shape
    out = np.full((H, W), -1, I64)
    for y0 in range(H):
        for x0 in range(W):
            if not sup[y0, x0] or out[y0, x0] >= 0:
                continue
            comp = [(y0, x0)]
            seen = {(y0, x0)}
            q = deque(comp)
            while q:
                y, x = q.popleft()
                nbrs = []
                if x + 1 < W and B[y, x, 0] > 0:
                    nbrs.append((y, x + 1))
                if x - 1 >= 0 and B[y, x - 1, 0] > 0:
                    nbrs.append((y, x - 1))
                if y + 1 < H and B[y, x, 1] > 0:
                    nbrs.append((y + 1, x))
                if y - 1 >= 0 and B[y - 1, x, 1] > 0:
                    nbrs.append((y - 1, x))
                for n in nbrs:
                    if n not in seen and sup[n]:
                        seen.add(n)
                        comp.append(n)
                        q.append(n)
            lab = min(y * W + x for y, x in comp)
            for c in comp:
                out[c] = lab
    return out
