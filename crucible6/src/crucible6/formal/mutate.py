"""Proof mutations for E8 T2 (contract v4 5.6) with the reason classes each must produce.

Operators and why each is a guaranteed rejection on proofs produced by logic.node_proof (every `$f` label there is
consumed by a `$f` slot of a later step, and every `$d` pair of the theorem is checked by some step):
* delete / duplicate a label whose stack effect e != 0: the net stack count becomes 1 - e or 1 + e, so the run
  either fails earlier or ends with != 1 entries;
* wrong_f: replace a `$f` label by another `$f` of the same typecode: the substitution of the consuming step changes;
  a changed substitution of a variable changes every pattern it occurs in, so either an `$e` slot mismatches or the
  conclusion changes and the change reaches an `$e` slot or the final stack;
* wrong_f_typecode: replace a `$f` label by one of another typecode: the consuming `$f` slot fails at once;
* change_stmt: change one non-typecode symbol of the statement: the proof computes the old statement;
* stmt_typecode: replace the statement's typecode by a declared non-typecode constant (static check);
* dv_drop: remove one `$d` pair (each one is needed);
* swap: exchange two different labels - NOT guaranteed (an equivalent mutant can be a valid proof); its expected
  verdict is the unanimous verdict of the external verifiers (T2 rule in the E8 proposal).
`mutants(...)` is deterministic in (seed, case index).
"""
from __future__ import annotations

from .kernel import HYP, THM, Foundation, Theorem, _frame, _index
from .rand import PH_MUTATE, STREAM_FORMAL, Draws, hash4

_DYNAMIC = frozenset(("stack_underflow", "typecode", "unification", "dv_violation", "final_stack"))
ALLOWED = {
    "delete": _DYNAMIC,
    "duplicate": _DYNAMIC,
    "wrong_f": frozenset(("unification", "dv_violation", "final_stack")),
    "wrong_f_typecode": frozenset(("typecode",)),
    "change_stmt": frozenset(("final_stack",)),
    "stmt_typecode": frozenset(("typecode",)),
    "dv_drop": frozenset(("dv_violation",)),
    "swap": None,
}
OPS = tuple(ALLOWED)


def effect(fd: Foundation, entries, thm: Theorem, label: str) -> int:
    got = fd.labels.get(label)
    if got is not None:
        if got[0] == "f":
            return 1
        fr = got[1]
        return 1 - len(fr.floats) - len(fr.ehyps)
    if _index(label, HYP) is not None:
        return 1
    k = _index(label, THM)
    e = entries[k]
    fr = _frame(fd.var_index, fd.floats, label, tuple(e.ehyps), tuple(e.dv), tuple(e.stmt))
    return 1 - len(fr.floats) - len(fr.ehyps)


def mutate(fd: Foundation, entries, thm: Theorem, op: str, d: Draws):
    """One mutant of `thm` by operator `op`, or None if not applicable."""
    p = list(thm.proof)
    floats = [lab for (lab, _tc, _v) in fd.floats]
    tc_of = {lab: tc for (lab, tc, _v) in fd.floats}
    if op in ("delete", "duplicate"):
        pos = [i for i, lab in enumerate(p) if effect(fd, entries, thm, lab) != 0]
        if not pos:
            return None
        i = pos[d.below(len(pos))]
        p = p[:i] + p[i + 1:] if op == "delete" else p[:i + 1] + [p[i]] + p[i + 1:]
        return Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv, tuple(p))
    if op in ("wrong_f", "wrong_f_typecode"):
        pos = [i for i, lab in enumerate(p) if lab in tc_of]
        if not pos:
            return None
        i = pos[d.below(len(pos))]
        same = op == "wrong_f"
        alts = [f for f in floats if f != p[i] and (tc_of[f] == tc_of[p[i]]) == same]
        if not alts:
            return None
        p[i] = alts[d.below(len(alts))]
        return Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv, tuple(p))
    if op == "change_stmt":
        i = 1 + d.below(len(thm.stmt) - 1)
        old = thm.stmt[i]
        pool = sorted(fd.var_index, key=fd.var_index.__getitem__) if old in fd.var_index else \
            [c for c in fd.consts if c != old]
        alts = [s for s in pool if s != old]
        if not alts:
            return None
        st = list(thm.stmt)
        st[i] = alts[d.below(len(alts))]
        return Theorem(thm.foundation, tuple(st), thm.ehyps, thm.dv, thm.proof)
    if op == "stmt_typecode":
        alts = [c for c in fd.consts if c not in fd.typecodes]
        if not alts:
            return None
        return Theorem(thm.foundation, (alts[d.below(len(alts))],) + thm.stmt[1:], thm.ehyps, thm.dv, thm.proof)
    if op == "dv_drop":
        if not thm.dv:
            return None
        i = d.below(len(thm.dv))
        return Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv[:i] + thm.dv[i + 1:], thm.proof)
    if op == "swap":
        if len(set(p)) < 2:
            return None
        for _t in range(16):
            i, j = d.below(len(p)), d.below(len(p))
            if p[i] != p[j]:
                p[i], p[j] = p[j], p[i]
                return Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv, tuple(p))
        return None
    raise ValueError(op)


def mutants(fd: Foundation, entries, thm: Theorem, seed: int, case: int, per_op: int = 1, ops=OPS):
    """[(op, k, mutant)] for every applicable operator, per_op (< 64) mutants each; deterministic in
    (seed, case, op index, k)."""
    out = []
    for oi, op in enumerate(ops):
        for k in range(per_op):
            d = Draws(hash4(seed, PH_MUTATE, STREAM_FORMAL, (case << 12) | (oi << 6) | k), PH_MUTATE)
            m = mutate(fd, entries, thm, op, d)
            if m is not None and m != thm:
                out.append((op, k, m))
    return out


def circular(entries, thm: Theorem):
    """E8 T3 single-submission cases (expected REJECT forward_or_self_reference): the last label replaced by the
    submission's own index n (self-citation), by n + 1, and thm.(n + 7) prepended (forward citations). The
    two-theorem cycle (A cites n + 1, B cites n, submitted in either order) is a registry scenario: see
    tests/test_formal_kernel.py::test_t3_self_forward_and_mutual_citation and the E8 proposal."""
    n, p = len(entries), list(thm.proof)
    return [("self", Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv, tuple(p[:-1] + [f"{THM}{n}"]))),
            ("forward1", Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv, tuple(p[:-1] + [f"{THM}{n + 1}"]))),
            ("forward7", Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv, tuple([f"{THM}{n + 7}"] + p)))]


def smuggled_texts(thm: Theorem):
    """E8 T4 texts (expected REJECT malformed / declaration_token): each Metamath declaration token placed before
    the $p line, inside the statement and inside the proof of a valid submission's canonical text."""
    from .kernel import DECL_TOKENS, format_theorem
    lines = format_theorem(thm).split("\n")
    out = []
    for tok in sorted(DECL_TOKENS):
        p = lines[-2].split(" ")
        k = p.index("$=")
        out.append(("before", tok, "\n".join(lines[:-2] + [f"smuggled {tok} {' '.join(thm.stmt)} $."] + lines[-2:])))
        out.append(("stmt", tok, "\n".join(lines[:-2] + [" ".join(p[:2] + [tok] + p[2:])] + lines[-1:])))
        out.append(("proof", tok, "\n".join(lines[:-2] + [" ".join(p[:k + 1] + [tok] + p[k + 1:])] + lines[-1:])))
    return out
