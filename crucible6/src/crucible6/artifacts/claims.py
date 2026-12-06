"""The E9 claim-strip helper as WS-N's E9 runner calls it (INTERFACE_CONTRACTS_v4 6.1-6.2; ruling N17 / Q-E9-1;
interface agreed in docs/status/N.json M5.strip_helper_interface_for_WS_F). Workstream F's own implementation,
independent of WS-N's pilot stand-in ``evalx.science.inscribe.reference_strip_symbols``.

    strip_symbols(cfg, state, head, along) -> list[int]
        The records of head, head + DIRS[along], head + 2 DIRS[along], ... while the cell is in bounds and holds
        matter and (after the head) is bonded (bond >= 1) to the previous cell, concatenated in that order, cut at the
        first 0 (blank) symbol. Never raises: unusable input gives [].

    decode_claim(cfg, state, head, along, K=None, book=None) -> claimstrip.ClaimStrip
        strip_symbols, then evalx.science's c6claim/1 parser: status "OK" with the Claim and its words, or
        "MALFORMED" with a reason (never raises). ``book`` (the tracker's record book) adds authors / tick / record ids.

    find_strips(cfg, state) -> list[(head, along)]
        Every claim strip present (6.2): cells whose record starts with the c6claim/1 MAGIC word, with the direction
        along which the strip continues (bonded neighbour holding matter); a lone head gets every direction that is in
        bounds (the decoder then reports what it finds). Ordered by head.

Layout consequence of "cut at the first 0": every record before the claim's last one must be full (no blank inside),
so a world must have L_rec a multiple of the speech bandwidth B_s (the E9 world: L_rec 64, B_s 2). In worlds where a
dictated record carries fewer than L_rec symbols, use ``claimstrip.decode_strip(..., layout="per_record")``.
"""
from __future__ import annotations

import numpy as np

from ..schema import DIRS
from . import claimstrip as cs


def _bonded(bond, a, b) -> int:
    (ay, ax), (by, bx) = a, b
    if by == ay and bx == ax + 1:
        return int(bond[ay, ax, 0])
    if by == ay and bx == ax - 1:
        return int(bond[by, bx, 0])
    if bx == ax and by == ay + 1:
        return int(bond[ay, ax, 1])
    if bx == ax and by == ay - 1:
        return int(bond[by, bx, 1])
    return 0


def _delta(along):
    if isinstance(along, (tuple, list, np.ndarray)) and len(along) == 2:
        return int(along[0]), int(along[1])
    return DIRS[int(along) % 4]


def strip_cells(cfg, state, head, along) -> list:
    """The strip's cells: head, head + d, ... while in bounds, holding matter, and bonded to the previous cell."""
    try:
        rec = np.asarray(state["cell_record"])
        matter = np.asarray(state["cell_matter"])
        bond = np.asarray(state["cell_bond"])
        H, W = rec.shape[:2]
        dy, dx = _delta(along)
        y, x = int(head[0]), int(head[1])
    except Exception:                                 # noqa: BLE001 - never raise: unusable input -> no cells
        return []
    cells, prev = [], None
    while 0 <= y < H and 0 <= x < W and matter[y, x].any():
        if prev is not None and _bonded(bond, prev, (y, x)) < 1:
            break
        cells.append((y, x))
        prev = (y, x)
        y, x = y + dy, x + dx
        if len(cells) > H * W:                        # a straight line cannot revisit; defensive bound
            break
    return cells


def strip_symbols(cfg, state, head, along) -> list:
    """See the module docstring. Returns plain ints; [] for unusable input."""
    try:
        cells = strip_cells(cfg, state, head, along)
        rec = np.asarray(state["cell_record"])
        out = []
        for c in cells:
            for v in rec[c]:
                v = int(v)
                if v == 0:
                    return out
                out.append(v)
        return out
    except Exception:                                 # noqa: BLE001
        return []


def decode_claim(cfg, state, head, along, K: int | None = None, book=None) -> cs.ClaimStrip:
    """strip_symbols + the c6claim/1 parser; MALFORMED (never raises) on any failure."""
    try:
        K = int(cfg.chemistry.n_species) if K is None else int(K)
        cells = strip_cells(cfg, state, head, along)
        sym = strip_symbols(cfg, state, head, along)
        authors, tick, rids = cs._provenance(cells, book)
        meta = dict(head=(int(head[0]), int(head[1])), direction=along if isinstance(along, int) else None,
                    cells=cells, records=[[int(v) for v in np.asarray(state["cell_record"])[c]] for c in cells],
                    authors=authors, tick=tick, record_ids=rids)
        if not cells:
            return cs._malformed("no strip at the head (out of bounds, no matter, or no records)", **meta)
        return cs.decode_claim_symbols(sym, K, **meta)
    except Exception as e:                            # noqa: BLE001
        return cs._malformed(f"decoder error: {type(e).__name__}: {e}")


def find_strips(cfg, state) -> list:
    """(head, along) for every record starting with the MAGIC word (see the module docstring). Never raises."""
    out = []
    try:
        rec = np.asarray(state["cell_record"])
        matter = np.asarray(state["cell_matter"])
        bond = np.asarray(state["cell_bond"])
        H, W = rec.shape[:2]
        for y, x in zip(*np.nonzero(rec.any(-1))):
            if not cs._starts_with_magic(rec[y, x]):
                continue
            nxt = []
            for d, (dy, dx) in enumerate(DIRS):
                ny, nx = int(y) + dy, int(x) + dx
                if 0 <= ny < H and 0 <= nx < W and matter[ny, nx].any() and _bonded(bond, (int(y), int(x)), (ny, nx)):
                    nxt.append(d)
            if not nxt:
                nxt = [d for d, (dy, dx) in enumerate(DIRS) if 0 <= int(y) + dy < H and 0 <= int(x) + dx < W]
            out.extend(((int(y), int(x)), d) for d in nxt)
    except Exception:                                 # noqa: BLE001
        return out
    return sorted(out)


__all__ = ["strip_symbols", "strip_cells", "decode_claim", "find_strips"]
