"""Declared-schema parsing for the SCHEMA-CONDITIONAL VCEN arms only (SYN-VCEN DESIGN §1.1, §6.2 item 1).

The main VCEN arms are schema-free (ADV-FAIR on VCEN O1: the declared arm encodes generator structure; R5 PLAN: "no
declared-schema privilege in the main arm"). A schema is used only by the separately named ``*_schema`` factories,
and only what the family's ``public_info["x_layout"]`` string literally says is used: block names and widths. In
particular E-B9's ``ctx`` block is NOT split per variable (ADV-FAIR O1(c): the 3-d per-variable split is not in the
layout) — the whole ``ctx`` block is the cue of every slot.

Block typology (DESIGN §1.1): ``x`` mechanism input, ``e`` descriptor, ``cue`` (per slot), ``s``/``a`` state/action
(mechanism input), ``ctx`` context codes (cue), ``hist`` history (not parsed here: no bench family that this team
serves declares a usable one; see README).
"""
from __future__ import annotations

import dataclasses
import re
from typing import Optional

LAYOUT_RE_SIMPLE = re.compile(r"([A-Za-z_]+)\((\d+)\)")
LAYOUT_RE_SLOTS = re.compile(r"([A-Za-z]+)_1\.\.[A-Za-z]+_(\d+)\s*\((\d+) each\)")


@dataclasses.dataclass
class Schema:
    """Column blocks of the public input. All ranges are [start, stop) column indices."""

    in_dim: int
    declared: bool
    mech: list            # list of (start, stop) blocks forming the shared mechanism input (x / s+a); [] = none
    e: Optional[tuple]    # descriptor block (tensor family), or None
    slot_x: list          # per-slot mechanism-input blocks (E-B4 x_j), [] = none
    slot_cue: list        # per-slot cue blocks (E-B4 cue_j), [] = none
    cue: Optional[tuple]  # shared cue block (E-B9 ctx), or None
    raw: str = ""

    def to_json(self) -> dict:
        return {"in_dim": self.in_dim, "declared": self.declared, "mech": [list(b) for b in self.mech],
                "e": None if self.e is None else list(self.e), "slot_x": [list(b) for b in self.slot_x],
                "slot_cue": [list(b) for b in self.slot_cue], "cue": None if self.cue is None else list(self.cue),
                "raw": self.raw}


def schema_free(in_dim: int) -> Schema:
    """Main arm: every column is mechanism input AND cue (DESIGN §1.2: 'schema-free: all of x')."""
    return Schema(int(in_dim), False, [(0, int(in_dim))], None, [], [], None, "schema-free")


def parse_layout(layout, in_dim: int) -> Schema:
    """Parse a bench ``x_layout`` string (E-B3/E-B8 ``[x(d), e(m)]``, E-B4 ``[x_1..x_p (d each), cue_1..cue_p (c
    each)]``, E-B9 ``[s(n), a(m), ctx(c)]``) or a dict {"mech": [[a, b], ...], "e": [a, b], "slot_x": ...,
    "slot_cue": ..., "cue": [a, b]}. Block widths must sum to in_dim (checked)."""
    in_dim = int(in_dim)
    if layout is None:
        return schema_free(in_dim)
    if isinstance(layout, dict):
        sc = Schema(in_dim, True, [tuple(b) for b in layout.get("mech", [])],
                    tuple(layout["e"]) if layout.get("e") else None,
                    [tuple(b) for b in layout.get("slot_x", [])], [tuple(b) for b in layout.get("slot_cue", [])],
                    tuple(layout["cue"]) if layout.get("cue") else None, "dict")
        _check(sc)
        return sc
    s = str(layout).strip()
    m = LAYOUT_RE_SLOTS.findall(s)
    if m:                                                   # E-B4 per-slot layout
        col, blocks = 0, {}
        for name, p, w in m:
            p, w = int(p), int(w)
            blocks[name] = [(col + i * w, col + (i + 1) * w) for i in range(p)]
            col += p * w
        slot_x = blocks.get("x", [])
        slot_cue = [b for b in blocks.get("cue", []) if b[1] > b[0]]
        sc = Schema(in_dim, True, [], None, slot_x, slot_cue, None, s)
        _check(sc, col)
        return sc
    parts = LAYOUT_RE_SIMPLE.findall(s)
    if not parts:
        raise ValueError(f"unparseable x_layout {layout!r}")
    col, mech, e, cue = 0, [], None, None
    for name, w in parts:
        w = int(w)
        blk = (col, col + w)
        col += w
        if w == 0:
            continue
        if name in ("x", "s", "a", "o"):
            mech.append(blk)
        elif name == "e":
            e = blk
        elif name in ("ctx", "cue"):
            cue = blk
        else:
            raise ValueError(f"block {name!r} of {layout!r} is not supported by the VCEN schema parser")
    sc = Schema(in_dim, True, mech, e, [], [], cue, s)
    _check(sc, col)
    return sc


def _check(sc: Schema, total: Optional[int] = None) -> None:
    if total is not None and total != sc.in_dim:
        raise ValueError(f"layout {sc.raw!r} covers {total} columns, input has {sc.in_dim}")
    for b in list(sc.mech) + list(sc.slot_x) + list(sc.slot_cue) + [sc.e, sc.cue]:
        if b is not None and not (0 <= b[0] < b[1] <= sc.in_dim):
            raise ValueError(f"block {b} outside [0, {sc.in_dim})")
