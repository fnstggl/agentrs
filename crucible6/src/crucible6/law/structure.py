"""Structural fingerprints of generated conditions and of the reaction network they gate (contract v2.1 section 7).

Three nested levels of one condition (equal at a finer level implies equal at every coarser level):

* ``exact`` (L2): the AC-canonical tree with every constant, shift amount and species index (plus the species'
  role, so that equal exact strings imply equal shape strings).
* ``shape`` (L1): constants and shift amounts erased; a matter read is labelled by the species' ROLE in the gated
  reaction (R reactant, P product, C catalyst, O other; "m" when no reaction is given), never by its index;
  heat / excite / bond reads keep their family; neighbour sums are marked "N.".
* ``ops`` (L0+): the shape tree with every leaf erased to "x", operators kept (children of commutative operators
  re-sorted).
* ``skeleton`` (L0): the shape tree with every leaf erased to "x" and operators merged into arity classes
  (A = + - * min max, U = >>, T = if-then-else, C = < ==, B = and or, N = not); children sorted.

AC-canonical: chains of the same associative operator (+ * min max and or) are flattened into one n-ary node and
the children of commutative operators (and of every L0 node) are sorted by their canonical strings.
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import lang
from .lang import ASSOCIATIVE, COMMUTATIVE, CONST, READ, SHR

LEVELS = ("skeleton", "ops", "shape", "exact")
_CLASS = {lang.ADD: "A", lang.SUB: "A", lang.MUL: "A", lang.MIN: "A", lang.MAX: "A", lang.SHR: "U",
          lang.ITE: "T", lang.LT: "C", lang.EQ: "C", lang.AND: "B", lang.OR: "B", lang.NOT: "N"}


def roles_of(rx: dict | None, r: int, K: int) -> list[str] | None:
    """Per-species role letters for reaction r of a params-like dict (rx_reactants, rx_products, rx_catalyst)."""
    if rx is None:
        return None
    reac = np.asarray(rx["rx_reactants"])[r]
    prod = np.asarray(rx["rx_products"])[r]
    cat = int(np.asarray(rx["rx_catalyst"])[r])
    out = []
    for k in range(K):
        out.append("R" if reac[k] > 0 else "P" if prod[k] > 0 else "C" if k == cat else "O")
    return out


def _leaf_label(op, arg, K, level, roles):
    if op == CONST:
        return f"c{arg}" if level == "exact" else "c"
    fam, k, nsum = lang.field_info(arg, K)
    if fam == "matter":
        role = roles[k] if roles is not None else ""
        s = f"m{k}{role}" if level == "exact" else "m" + role
    else:
        s = fam
    return ("N." if nsum else "") + s


def _canon(t, K, level, roles):
    """(label, children) normal form for levels exact / shape."""
    op, arg, ch = t
    if not ch:
        return (_leaf_label(op, arg, K, level, roles), ())
    kids = [_canon(c, K, level, roles) for c in ch]
    name = lang.OP_NAMES[op]
    if op == SHR:
        name = f"SHR{arg}" if level == "exact" else "SHR"
    if op in ASSOCIATIVE:
        flat = []
        for k in kids:
            flat.extend(k[1] if k[0] == name else [k])
        kids = flat
    if op in COMMUTATIVE:
        kids = sorted(kids, key=_ser)
    return (name, tuple(kids))


def _skeleton(nf):
    label, kids = nf
    if not kids:
        return ("x", ())
    base = label[:3] if label.startswith("SHR") else label
    op = lang.OP_NAMES.index(base)
    return (_CLASS[op], tuple(sorted((_skeleton(k) for k in kids), key=_ser)))


def _ops(nf):
    label, kids = nf
    if not kids:
        return ("x", ())
    kids = tuple(_ops(k) for k in kids)
    base = label[:3] if label.startswith("SHR") else label
    if lang.OP_NAMES.index(base) in COMMUTATIVE:
        kids = tuple(sorted(kids, key=_ser))
    return (base, kids)


def _ser(nf) -> str:
    label, kids = nf
    if not kids:
        return label
    return label + "(" + ",".join(_ser(k) for k in kids) + ")"


def canonical(program_or_tree, K: int, level: str = "shape", roles: list[str] | None = None) -> str:
    """Canonical string of one condition at the given level ("true" for the empty program)."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    t = program_or_tree
    if not isinstance(t, tuple):
        t = lang.decode(t, K)
    if t is None:
        return "true"
    if level == "skeleton":
        return _ser(_skeleton(_canon(t, K, "shape", None)))
    if level == "ops":
        return _ser(_ops(_canon(t, K, "shape", None)))
    return _ser(_canon(t, K, level, roles))


def fingerprint(bytecode, K: int, level: str = "shape", rx: dict | None = None) -> tuple[str, ...]:
    """Per-reaction canonical strings of int32[R, L] (in reaction order). ``rx`` (rx_reactants, rx_products,
    rx_catalyst) supplies the species roles used at the shape level."""
    b = np.asarray(bytecode)
    return tuple(canonical(b[r], K, level, roles_of(rx, r, K)) for r in range(b.shape[0]))


def _h(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def reads(program, K: int) -> set[tuple[int, bool]]:
    """(species, is_neighbour_sum) of every matter read of a condition."""
    t = lang.decode(program, K)
    out = set()
    if t is None:
        return out
    for op, arg, _ in lang.iter_nodes(t):
        if op == READ:
            fam, k, nsum = lang.field_info(arg, K)
            if fam == "matter":
                out.add((k, nsum))
    return out


def network_fingerprint(bytecode, K: int, rx: dict, rounds: int = 4) -> str:
    """Isomorphism-invariant hash (Weisfeiler-Lehman, ``rounds``) of the species/reaction graph: stoichiometric
    edges (in<c>, out<c>, cat) plus regulatory edges from every species a condition reads (rd / rdN); reaction
    nodes carry their condition's shape string. Species indices and constants never enter."""
    b = np.asarray(bytecode)
    R = b.shape[0]
    reac, prod = np.asarray(rx["rx_reactants"]), np.asarray(rx["rx_products"])
    cat = np.asarray(rx["rx_catalyst"])
    adj: list[list[tuple[str, int]]] = [[] for _ in range(K + R)]
    for r in range(R):
        rn = K + r
        for k in range(K):
            if reac[r, k]:
                adj[rn].append((f"in{int(reac[r, k])}", k)); adj[k].append((f"in{int(reac[r, k])}", rn))
            if prod[r, k]:
                adj[rn].append((f"out{int(prod[r, k])}", k)); adj[k].append((f"out{int(prod[r, k])}", rn))
        if int(cat[r]) != -1:
            adj[rn].append(("cat", int(cat[r]))); adj[int(cat[r])].append(("cat", rn))
        for k, nsum in sorted(reads(b[r], K)):
            e = "rdN" if nsum else "rd"
            adj[rn].append((e, k)); adj[k].append((e, rn))
    labels = ["S"] * K + [canonical(b[r], K, "shape", roles_of(rx, r, K)) for r in range(R)]
    for _ in range(rounds):
        labels = [_h((labels[v], tuple(sorted((e, labels[u]) for e, u in adj[v])))) for v in range(K + R)]
    return _h(tuple(sorted(labels)))


__all__ = ["LEVELS", "canonical", "fingerprint", "network_fingerprint", "roles_of", "reads"]
